use ampere_core::config::AmpereConfig;
use ampere_core::logs::LogRing;
use ampere_core::media::detect_ffmpeg_dir;
use ampere_core::monitor::{FinishedRecord, RequestMonitor};
use ampere_core::totals::Totals;
use ampere_core::{BEST_MIN_OUT, BEST_MIN_READ, ENGINE_COMMIT, ENGINE_VERSION};
use ampere_engine::backend::EngineBackend;
use ampere_engine::hardware::HardwareSampler;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Notify;

#[derive(Debug, Clone)]
pub struct ActiveReq {
    pub id: String,
    pub path: String,
    pub api: String,
    pub model: String,
    pub started: f64,
    pub first_token: Option<f64>,
    pub generated: u64,
    pub max_tokens: Option<u64>,
    pub prompt_tokens: u64,
    pub reused: u64,
    pub samples: VecDeque<(f64, u64)>,
}

struct MetricsInner {
    active_reqs: HashMap<String, ActiveReq>,
    recent_requests: VecDeque<Value>,
    best: serde_json::Map<String, Value>,
    totals: Totals,
}

pub struct AppState {
    pub cfg: AmpereConfig,
    pub root: PathBuf,
    pub totals_path: PathBuf,
    pub started_at: i64,
    pub backend: Arc<dyn EngineBackend>,
    pub hw: Arc<HardwareSampler>,
    pub logs: Arc<LogRing>,
    pub monitor: Arc<RequestMonitor>,
    pub state_notify: Arc<Notify>,
    pub asleep: AtomicBool,
    pub http_client: reqwest::Client,
    metrics: Arc<Mutex<MetricsInner>>,
}

fn now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl AppState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: AmpereConfig,
        root: PathBuf,
        totals_path: PathBuf,
        backend: Arc<dyn EngineBackend>,
        hw: Arc<HardwareSampler>,
        logs: Arc<LogRing>,
        monitor: Arc<RequestMonitor>,
        state_notify: Arc<Notify>,
    ) -> Arc<Self> {
        let started_at = now_f64() as i64;
        let totals = Totals::load(&totals_path);
        let http_client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(3600))
            .build()
            .expect("reqwest proxy client");

        let metrics = Arc::new(Mutex::new(MetricsInner {
            active_reqs: HashMap::new(),
            recent_requests: VecDeque::with_capacity(24),
            best: serde_json::Map::new(),
            totals,
        }));

        let metrics_for_hw = Arc::clone(&metrics);
        hw.start_loop(move || compute_live_rates(&metrics_for_hw));

        Arc::new(Self {
            cfg,
            root,
            totals_path,
            started_at,
            backend,
            hw,
            logs,
            monitor,
            state_notify,
            asleep: AtomicBool::new(false),
            http_client,
            metrics,
        })
    }

    pub fn live_rates(&self) -> (f64, f64) {
        compute_live_rates(&self.metrics)
    }

    pub fn has_video(&self, model_id: &str, has_vis: bool) -> bool {
        let Some(m) = self.cfg.find_model(model_id) else {
            return false;
        };
        if !has_vis || !m.video {
            return false;
        }
        let bsnap = self.backend.snapshot();
        if model_id == bsnap.current_model_id {
            if let Some(v) = bsnap
                .props_cache
                .get("modalities")
                .and_then(|mm| mm.get("video"))
                .and_then(|vv| vv.as_bool())
            {
                return v;
            }
        }
        let ff_cfg = m
            .video_ffmpeg_dir
            .as_deref()
            .or(self.cfg.video_ffmpeg_dir.as_deref());
        detect_ffmpeg_dir(ff_cfg).is_some()
    }

    pub fn models_list(&self) -> Vec<Value> {
        let bsnap = self.backend.snapshot();
        let asleep = self.asleep.load(Ordering::Relaxed);
        let mut out = Vec::with_capacity(self.cfg.models.len());
        for m in &self.cfg.models {
            let st = bsnap
                .model_status
                .get(&m.id)
                .cloned()
                .map(|s| serde_json::to_value(s).unwrap_or_else(|_| json!({"value":"unloaded"})))
                .unwrap_or_else(|| json!({"value":"unloaded"}));
            let mp = m.resolve_model_path(&self.root);
            let sz = mp.metadata().map(|md| md.len()).unwrap_or(0);
            let has_vis = m
                .resolve_opt_path(&self.root, &m.mmproj_file)
                .is_some_and(|p| p.exists());
            let has_vid = self.has_video(&m.id, has_vis);
            let mut mods = vec!["text"];
            if has_vis {
                mods.push("image");
            }
            if has_vid {
                mods.push("video");
            }
            out.push(json!({
                "id": m.id,
                "object": "model",
                "created": self.started_at,
                "owned_by": "ampere-turbo",
                "status": st,
                "asleep": asleep && m.id == bsnap.current_model_id,
                "context_length": m.context,
                "n_ctx": m.context,
                "modalities": { "vision": has_vis, "video": has_vid },
                "architecture": { "input_modalities": mods },
                "basalt": { "vision": has_vis, "video": has_vid },
                "size_bytes": sz,
                "gpus": 1,
            }));
        }
        out
    }

    pub fn props_payload(&self) -> Value {
        let bsnap = self.backend.snapshot();
        let cur = self.cfg.find_model(&bsnap.current_model_id);
        let has_vis = cur
            .and_then(|m| m.resolve_opt_path(&self.root, &m.mmproj_file))
            .is_some_and(|p| p.exists());
        let has_vid = cur
            .map(|m| self.has_video(&m.id, has_vis))
            .unwrap_or(false);

        let mut props = bsnap.props_cache.as_object().cloned().unwrap_or_default();
        props.entry("default_generation_settings").or_insert_with(|| {
            json!({
                "n_ctx": cur.map(|m| m.context).unwrap_or(262_144),
                "params": {
                    "temperature": cur.map(|m| m.temp).unwrap_or(1.0),
                    "top_p": cur.map(|m| m.top_p).unwrap_or(0.95),
                    "top_k": cur.map(|m| m.top_k).unwrap_or(64),
                    "n_predict": -1,
                }
            })
        });
        props.insert("total_slots".into(), json!(1));
        props.insert("model_alias".into(), json!(bsnap.current_model_id));
        props.insert(
            "modalities".into(),
            json!({ "vision": has_vis, "video": has_vid }),
        );
        props.insert("models_autoload".into(), json!(true));
        props.insert("is_sleeping".into(), json!(!bsnap.ready));
        props.insert(
            "build_info".into(),
            json!(format!("ampere-turbo {ENGINE_VERSION}")),
        );
        Value::Object(props)
    }

    pub fn req_start(&self, id: &str, path: &str, model: &str, max_tokens: Option<u64>) {
        let api = if path.contains("/messages") {
            "anthropic"
        } else {
            "openai"
        };
        {
            let mut inner = self.metrics.lock().unwrap();
            inner.active_reqs.insert(
                id.to_string(),
                ActiveReq {
                    id: id.to_string(),
                    path: path.to_string(),
                    api: api.to_string(),
                    model: model.to_string(),
                    started: now_f64(),
                    first_token: None,
                    generated: 0,
                    max_tokens,
                    prompt_tokens: 0,
                    reused: 0,
                    samples: VecDeque::with_capacity(512),
                },
            );
        }
        self.state_notify.notify_waiters();
    }

    pub fn req_token(&self, id: &str, n: u64) {
        let now = now_f64();
        let mut inner = self.metrics.lock().unwrap();
        if let Some(st) = inner.active_reqs.get_mut(id) {
            if st.first_token.is_none() {
                st.first_token = Some(now);
            }
            st.generated += n;
            if st.samples.len() >= 512 {
                st.samples.pop_front();
            }
            st.samples.push_back((now, st.generated));
        }
    }

    pub fn req_end(&self, rec: &FinishedRecord) {
        let bsnap = self.backend.snapshot();
        let (prompt_tokens, reused, output_tokens, decode_tok_s) = {
            let mut inner = self.metrics.lock().unwrap();
            let st = inner.active_reqs.remove(&rec.id);
            let usage = rec.usage.as_object();
            let timings = rec.timings.as_object();

            let prompt_n = timings
                .and_then(|t| t.get("prompt_n"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let cache_n = timings
                .and_then(|t| t.get("cache_n"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let prompt_tokens = usage
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(|v| v.as_u64())
                .filter(|&x| x > 0)
                .unwrap_or(prompt_n + cache_n);
            let reused = if cache_n > 0 {
                cache_n
            } else {
                usage
                    .and_then(|u| u.get("prompt_tokens_details"))
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
            };
            let output_tokens = usage
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|v| v.as_u64())
                .filter(|&x| x > 0)
                .or_else(|| {
                    timings
                        .and_then(|t| t.get("predicted_n"))
                        .and_then(|v| v.as_u64())
                        .filter(|&x| x > 0)
                })
                .unwrap_or_else(|| st.as_ref().map(|s| s.generated).unwrap_or(0));

            let prompt_ms = timings
                .and_then(|t| t.get("prompt_ms"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let mut decode_ms = timings
                .and_then(|t| t.get("predicted_ms"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let mut decode_tok_s = timings
                .and_then(|t| t.get("predicted_per_second"))
                .and_then(|v| v.as_f64())
                .map(|v| (v * 10.0).round() / 10.0);

            if decode_tok_s.is_none() && decode_ms > 0.0 && output_tokens > 0 {
                decode_tok_s = Some(((output_tokens as f64 / (decode_ms / 1000.0)) * 10.0).round() / 10.0);
            } else if decode_tok_s.is_none() && output_tokens >= 4 {
                if let Some(ft) = st.as_ref().and_then(|s| s.first_token) {
                    let span = (now_f64() - ft).max(0.05);
                    decode_tok_s = Some(((output_tokens as f64 / span) * 10.0).round() / 10.0);
                    decode_ms = span * 1000.0;
                }
            }

            let ttft_s = rec
                .first_token_s
                .or_else(|| (prompt_ms > 0.0).then(|| ((prompt_ms / 1000.0) * 100.0).round() / 100.0));
            let draft_offered = timings
                .and_then(|t| t.get("draft_n"))
                .and_then(|v| v.as_u64())
                .or(bsnap.last_draft_stats.offered);
            let draft_accepted = timings
                .and_then(|t| t.get("draft_n_accepted"))
                .and_then(|v| v.as_u64())
                .or(bsnap.last_draft_stats.accepted);

            let entry = json!({
                "id": rec.id,
                "time": rec.started_at,
                "path": rec.path,
                "api": if rec.path.contains("/messages") { "anthropic" } else { "openai" },
                "model": rec.model,
                "slot": 0,
                "prompt_tokens": prompt_tokens,
                "reused": reused,
                "output_tokens": output_tokens,
                "prompt_ms": (prompt_ms > 0.0).then(|| (prompt_ms * 10.0).round() / 10.0),
                "decode_ms": (decode_ms > 0.0).then(|| (decode_ms * 10.0).round() / 10.0),
                "duration_s": rec.wallclock_s,
                "ttft_s": ttft_s,
                "decode_tok_s": decode_tok_s,
                "draft_len": Value::Null,
                "drafts_offered": draft_offered,
                "drafts_accepted": draft_accepted,
            });

            if rec.state == "completed" {
                if inner.recent_requests.len() >= 24 {
                    inner.recent_requests.pop_back();
                }
                inner.recent_requests.push_front(entry);

                inner.totals.requests += 1;
                inner.totals.prompt += prompt_tokens;
                inner.totals.reused += reused;
                inner.totals.written += output_tokens;
                inner.totals.prompt_ms += prompt_ms;
                inner.totals.decode_ms += decode_ms;
                inner.totals.recalc_cost();
                inner.totals.save(&self.totals_path);

                if output_tokens >= BEST_MIN_OUT {
                    if let Some(dt) = decode_tok_s {
                        let cur_best = inner
                            .best
                            .get("decode")
                            .and_then(|v| v.get("tok_s"))
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        if dt > cur_best {
                            inner.best.insert(
                                "decode".into(),
                                json!({
                                    "tok_s": dt,
                                    "id": rec.id,
                                    "time": rec.started_at,
                                    "output_tokens": output_tokens,
                                }),
                            );
                        }
                    }
                }
                let new_read = prompt_tokens.saturating_sub(reused);
                if new_read >= BEST_MIN_READ && prompt_ms > 0.0 {
                    let prate = ((new_read as f64 / (prompt_ms / 1000.0)) * 10.0).round() / 10.0;
                    let cur_best = inner
                        .best
                        .get("prefill")
                        .and_then(|v| v.get("tok_s"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    if prate < 200_000.0 && prate > cur_best {
                        inner.best.insert(
                            "prefill".into(),
                            json!({
                                "tok_s": prate,
                                "id": rec.id,
                                "time": rec.started_at,
                                "read_tokens": new_read,
                            }),
                        );
                    }
                }
            }
            (prompt_tokens, reused, output_tokens, decode_tok_s)
        };

        let rate_s = decode_tok_s
            .map(|r| format!("{r:.1} tok/s"))
            .unwrap_or_else(|| "-".to_string());
        self.logs.add(
            "api",
            &format!(
                "{} {} · in={} (cached={}) out={} · {}",
                rec.path, rec.http_status, prompt_tokens, reused, output_tokens, rate_s
            ),
            None,
        );
        self.state_notify.notify_waiters();
    }

    pub fn update_pricing(&self, body: &Value) -> Value {
        let mut inner = self.metrics.lock().unwrap();
        inner.totals.update_pricing(body);
        inner.totals.save(&self.totals_path);
        serde_json::to_value(&inner.totals).unwrap_or_else(|_| json!({}))
    }

    pub fn state_snapshot(&self) -> Value {
        let (hw, hw_static, hist) = self.hw.snapshot();
        let (dec_rate, pre_rate) = self.live_rates();
        let bsnap = self.backend.snapshot();
        let asleep = self.asleep.load(Ordering::Relaxed);
        let cur_cfg = self.cfg.find_model(&bsnap.current_model_id);
        let n_ctx = cur_cfg.map(|m| m.context).unwrap_or(262_144);
        let model_path = cur_cfg.map(|m| m.resolve_model_path(&self.root));
        let size_bytes = model_path
            .as_ref()
            .and_then(|p| p.metadata().ok())
            .map(|md| md.len())
            .unwrap_or(0);

        let (state_str, active_len, st0, reqs, best, totals) = {
            let inner = self.metrics.lock().unwrap();
            let active: Vec<ActiveReq> = inner.active_reqs.values().cloned().collect();
            let busy = !active.is_empty();
            let st_name = if bsnap.loading {
                "loading"
            } else if busy && active.iter().all(|a| a.first_token.is_none()) {
                "reading"
            } else if busy {
                "generating"
            } else if !bsnap.ready {
                "unloaded"
            } else if asleep {
                "asleep"
            } else {
                "idle"
            };
            let reqs: Vec<Value> = inner.recent_requests.iter().take(12).cloned().collect();
            let best = Value::Object(inner.best.clone());
            let totals = serde_json::to_value(&inner.totals).unwrap_or_else(|_| json!({}));
            (st_name, active.len(), active.last().cloned(), reqs, best, totals)
        };

        let busy = active_len > 0;
        let ls = bsnap.last_slots.first();
        let ls_past = ls
            .and_then(|s| s.get("n_past"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let ls_ctx = ls
            .and_then(|s| s.get("n_ctx"))
            .and_then(|v| v.as_u64())
            .unwrap_or(n_ctx);
        let ls_proc = ls
            .and_then(|s| s.get("is_processing"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let ctx_used = st0
            .as_ref()
            .map(|s| ls_past.max(s.prompt_tokens + s.generated))
            .unwrap_or(ls_past);
        let dec_round = (dec_rate * 10.0).round() / 10.0;

        let slot_row = json!({
            "id": 0,
            "n_ctx": ls_ctx,
            "is_processing": busy || ls_proc,
            "state": if st0.as_ref().is_some_and(|s| s.first_token.is_some()) { "decoding" } else if busy { "prefill" } else { "idle" },
            "api": st0.as_ref().map(|s| s.api.as_str()),
            "model": bsnap.ready.then_some(bsnap.current_model_id.as_str()),
            "tok_s": if state_str == "generating" { dec_round } else { 0.0 },
            "generated": st0.as_ref().map(|s| s.generated).unwrap_or(0),
            "max_tokens": st0.as_ref().and_then(|s| s.max_tokens),
            "prompt_tokens": st0.as_ref().map(|s| s.prompt_tokens).unwrap_or(0),
            "prefill_done": 0,
            "ctx_used": ctx_used,
            "reused": st0.as_ref().map(|s| s.reused),
            "ttft_s": st0.as_ref().and_then(|s| s.first_token.map(|ft| ((ft - s.started) * 100.0).round() / 100.0)),
            "draft_len": Value::Null,
            "drafts_offered": bsnap.last_draft_stats.offered,
            "drafts_accepted": bsnap.last_draft_stats.accepted,
            "started": st0.as_ref().map(|s| s.started),
            "path": st0.as_ref().map(|s| s.path.as_str()),
            "prompt_ms": Value::Null,
            "accept_pos": Value::Null,
            "accept_hist": Value::Null,
            "hit": Value::Null,
        });

        let live = json!({
            "state": state_str,
            "prompt_tokens": st0.as_ref().map(|s| s.prompt_tokens),
            "generated": st0.as_ref().map(|s| s.generated),
            "elapsed_s": st0.as_ref().map(|s| ((now_f64() - s.started) * 10.0).round() / 10.0),
            "tok_s": (state_str == "generating").then_some(dec_round),
            "prefill_tok_s_mean": (state_str == "reading" && pre_rate > 0.0).then_some((pre_rate * 10.0).round() / 10.0),
            "load": bsnap.loading.then(|| json!({ "kind": "weights", "percent": bsnap.load_percent })),
            "queued": active_len.saturating_sub(1),
            "slots": { "total": 1, "active": if busy { 1 } else { 0 }, "queue_depth": active_len.saturating_sub(1) },
            "queue": [],
            "kv": { "used_tokens": ctx_used, "capacity_tokens": n_ctx },
            "preempted": Value::Null,
        });

        let experts_map = (bsnap.ready && size_bytes > 0).then(|| {
            json!({
                "kind": "weights",
                "total": size_bytes,
                "tier": vec![0u8; 576],
                "rate": vec![0.0f32; 576],
            })
        });

        let engine = json!({
            "model": if bsnap.ready || bsnap.loading { bsnap.current_model_id.as_str() } else { "" },
            "backend_mode": bsnap.backend_mode,
            "mmproj": { "loaded": bsnap.mmproj_loaded, "lazy": bsnap.mmproj_lazy },
            "eom_guard": { "enabled": bsnap.eom_guard_enabled, "triggers": bsnap.eom_guard_triggers },
            "max_context": n_ctx,
            "version": format!("W4A{} · {ENGINE_VERSION}", cur_cfg.map(|m| m.prefill_bits).unwrap_or(4)),
            "commit": ENGINE_COMMIT,
            "kv_type": cur_cfg.map(|m| m.kv.as_str()).unwrap_or("q8_0"),
            "gpu_weight_bytes": if bsnap.ready { size_bytes } else { 0 },
            "host_weight_bytes": 0,
            "spill": Value::Null,
            "expert_total": Value::Null,
        });

        json!({
            "started": self.started_at,
            "engine": engine,
            "models": self.models_list(),
            "live": live,
            "slots": if bsnap.ready { vec![slot_row] } else { vec![] },
            "requests": reqs,
            "best": best,
            "totals": totals,
            "conversation": {},
            "experts_map": experts_map,
            "gaps": Value::Null,
            "hardware": hw,
            "hardware_static": hw_static,
            "history": hist,
            "swap": Value::Null,
        })
    }

    pub async fn shutdown(&self) {
        self.hw.stop();
        let _ = self.backend.shutdown().await;
    }
}

fn compute_live_rates(metrics: &Mutex<MetricsInner>) -> (f64, f64) {
    let now = now_f64();
    let inner = metrics.lock().unwrap();
    let mut dec = 0.0;
    for st in inner.active_reqs.values() {
        let Some(ft) = st.first_token else { continue };
        if st.samples.len() >= 2 {
            let newest = st.samples.back().copied().unwrap();
            let oldest = st
                .samples
                .iter()
                .copied()
                .find(|(t, _)| now - *t <= 2.0)
                .unwrap_or_else(|| st.samples.front().copied().unwrap());
            let dt = newest.0 - oldest.0;
            if dt >= 0.2 {
                dec += (newest.1.saturating_sub(oldest.1) as f64) / dt;
                continue;
            }
        }
        let dt = (now - ft).max(0.25);
        dec += (st.generated as f64) / dt;
    }
    (dec, 0.0)
}
