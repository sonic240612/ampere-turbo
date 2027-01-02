use crate::args::build_llama_args;
use crate::backend::{
    BackendSnapshot, DraftStats, EngineBackend, ForwardBody, ForwardRequest, ForwardResponse,
    ModelStatus,
};
use crate::hardware::HardwareSampler;
use ampere_core::config::AmpereConfig;
use ampere_core::logs::LogRing;
use ampere_ffi::{BridgeLib, EngineResponseBody, InProcessEngine};
use anyhow::{bail, Result};
use async_trait::async_trait;
use futures_util::stream::Stream;
use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::sync::{mpsc, Mutex as AsyncMutex, Notify};

struct InProcInner {
    current_model_id: String,
    model_status: HashMap<String, ModelStatus>,
    ready: bool,
    loading: bool,
    load_percent: Option<u8>,
    props_cache: Value,
    last_slots: Vec<Value>,
    last_draft_stats: DraftStats,
    engine: Option<Arc<InProcessEngine>>,
    mmproj_loaded: bool,
    mmproj_lazy: bool,
    eom_guard_enabled: bool,
    eom_guard_triggers: u64,
    thinking_loop_tokens: u32,
    thinking_max_codeblocks: u32,
    thinking_loop_triggers: u64,
    thinking_codeblock_triggers: u64,
}

pub struct InProcessBackend {
    cfg: AmpereConfig,
    root: PathBuf,
    bridge: BridgeLib,
    hw: Arc<HardwareSampler>,
    logs: Arc<LogRing>,
    state_notify: Arc<Notify>,
    inner: Arc<Mutex<InProcInner>>,
    load_lock: AsyncMutex<()>,
    stop_poll: AtomicBool,
}

struct CancelStream {
    rx: mpsc::Receiver<Result<bytes::Bytes, std::io::Error>>,
    cancel: Arc<AtomicI32>,
}

impl Drop for CancelStream {
    fn drop(&mut self) {
        self.cancel.store(1, Ordering::Relaxed);
    }
}

impl Stream for CancelStream {
    type Item = Result<bytes::Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

impl InProcessBackend {
    pub fn new(
        cfg: AmpereConfig,
        root: PathBuf,
        hw: Arc<HardwareSampler>,
        logs: Arc<LogRing>,
        state_notify: Arc<Notify>,
    ) -> Result<Arc<Self>> {
        let dll_path = cfg.resolve_bridge_dll(&root);
        let bridge = BridgeLib::load(&dll_path)?;

        let mut status = HashMap::new();
        for m in &cfg.models {
            status.insert(m.id.clone(), ModelStatus::unloaded());
        }
        let current_model_id = cfg.initial_model_id();

        let inner = Arc::new(Mutex::new(InProcInner {
            current_model_id,
            model_status: status,
            ready: false,
            loading: false,
            load_percent: None,
            props_cache: Value::Object(Default::default()),
            last_slots: Vec::new(),
            last_draft_stats: DraftStats::default(),
            engine: None,
            mmproj_loaded: false,
            mmproj_lazy: false,
            eom_guard_enabled: false,
            eom_guard_triggers: 0,
            thinking_loop_tokens: 0,
            thinking_max_codeblocks: 0,
            thinking_loop_triggers: 0,
            thinking_codeblock_triggers: 0,
        }));

        let re_acc = Regex::new(r"(?i)drafted\s*=\s*(\d+).*?accepted\s*=\s*(\d+)").unwrap();
        let logs_sink = Arc::clone(&logs);
        let inner_sink = Arc::clone(&inner);
        bridge.set_log_sink(Some(Arc::new(move |level, text| {
            let tag = match level {
                4 => Some("err"),
                3 => Some("warn"),
                _ => None,
            };
            logs_sink.add("eng", text, tag);
            if let Some(c) = re_acc.captures(text) {
                if let (Ok(off), Ok(acc)) = (c[1].parse::<u64>(), c[2].parse::<u64>()) {
                    if let Ok(mut st) = inner_sink.lock() {
                        st.last_draft_stats.offered = Some(off);
                        st.last_draft_stats.accepted = Some(acc);
                    }
                }
            }
        })));

        logs.add(
            "srv",
            &format!(
                "Loaded in-process bridge {} (ABI v{})",
                dll_path.display(),
                bridge.version()
            ),
            None,
        );

        let me = Arc::new(Self {
            cfg,
            root,
            bridge,
            hw,
            logs,
            state_notify,
            inner,
            load_lock: AsyncMutex::new(()),
            stop_poll: AtomicBool::new(false),
        });
        me.start_poller();
        Ok(me)
    }

    fn start_poller(self: &Arc<Self>) {
        let me = Arc::clone(self);
        tokio::spawn(async move {
            while !me.stop_poll.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_secs(1)).await;
                if me.stop_poll.load(Ordering::Relaxed) {
                    break;
                }
                let eng_opt = me.inner.lock().unwrap().engine.clone();
                let Some(eng) = eng_opt else {
                    continue;
                };
                let (mm_loaded, mm_lazy) = eng.mmproj_status();
                let (eom_en, eom_trig) = eng.eom_guard_stats();
                let (tg_loop, tg_cb, tg_loop_trig, tg_cb_trig) = eng.thinking_guard_stats();
                let eng_slots = Arc::clone(&eng);
                let slots_res = tokio::task::spawn_blocking(move || {
                    eng_slots.request_blocking("GET", "/slots", "", &[], &[])
                })
                .await;

                let mut inner = me.inner.lock().unwrap();
                inner.mmproj_loaded = mm_loaded;
                inner.mmproj_lazy = mm_lazy;
                inner.eom_guard_enabled = eom_en;
                inner.eom_guard_triggers = eom_trig;
                inner.thinking_loop_tokens = tg_loop;
                inner.thinking_max_codeblocks = tg_cb;
                inner.thinking_loop_triggers = tg_loop_trig;
                inner.thinking_codeblock_triggers = tg_cb_trig;
                if let Ok(Ok((200, _, body))) = slots_res {
                    if let Ok(Value::Array(slots)) = serde_json::from_slice::<Value>(&body) {
                        inner.last_slots = slots;
                    }
                }
            }
        });
    }
}

#[async_trait]
impl EngineBackend for InProcessBackend {
    async fn load_model(&self, model_id: &str) -> Result<()> {
        let _guard = self.load_lock.lock().await;
        let Some(m) = self.cfg.find_model(model_id).cloned() else {
            bail!("Unknown model: {model_id}");
        };
        let model_path = m.resolve_model_path(&self.root);
        if !model_path.exists() {
            bail!("Model file not found: {}", model_path.display());
        }

        // Fast 0-ms hot-switch when switching prefill/sparse variants of the same physical model.
        let hot_switch = {
            let mut inner = self.inner.lock().unwrap();
            if inner.ready && inner.engine.is_some() {
                if inner.current_model_id == model_id {
                    Some((inner.current_model_id.clone(), true))
                } else if self
                    .cfg
                    .find_model(&inner.current_model_id)
                    .is_some_and(|cur| cur.same_physical_model(&m, &self.root))
                {
                    let old_id = inner.current_model_id.clone();
                    let env_updates = [
                        ("AMPERE_PREFILL_BITS", m.prefill_bits.to_string()),
                        ("AMPERE_IQ3_PREFILL_BITS", m.prefill_bits.to_string()),
                        ("AMPERE_PREFILL_MIN_N", m.prefill_min_n.to_string()),
                        ("AMPERE_IQ3_PREFILL_MIN_N", m.prefill_min_n.to_string()),
                        ("AMPERE_SPARSE_PREFILL", m.sparse_prefill.to_string()),
                    ];
                    for (k, v) in &env_updates {
                        std::env::set_var(k, v);
                        let _ = self.bridge.set_env(k, v);
                    }
                    inner.current_model_id = model_id.to_string();
                    for (k, v) in inner.model_status.iter_mut() {
                        *v = if k == model_id {
                            ModelStatus::loaded()
                        } else {
                            ModelStatus::unloaded()
                        };
                    }
                    Some((old_id, false))
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some((old_id, already)) = hot_switch {
            if !already {
                self.logs.add(
                    "srv",
                    &format!(
                        "Hot-switched {old_id} -> {model_id} in-process (W4A{}, sparse_prefill={}, 0 ms, same physical model)",
                        m.prefill_bits, m.sparse_prefill
                    ),
                    None,
                );
                self.state_notify.notify_waiters();
            }
            return Ok(());
        }

        self.unload_model().await?;

        {
            let mut inner = self.inner.lock().unwrap();
            inner.current_model_id = model_id.to_string();
            for (k, v) in inner.model_status.iter_mut() {
                *v = if k == model_id {
                    ModelStatus::loading()
                } else {
                    ModelStatus::unloaded()
                };
            }
            inner.loading = true;
            inner.load_percent = Some(5);
            inner.ready = false;
            inner.props_cache = Value::Object(Default::default());
            inner.mmproj_loaded = false;
            inner.mmproj_lazy = false;
            inner.eom_guard_enabled = false;
            inner.eom_guard_triggers = 0;
            inner.thinking_loop_tokens = 0;
            inner.thinking_max_codeblocks = 0;
            inner.thinking_loop_triggers = 0;
            inner.thinking_codeblock_triggers = 0;
            inner.eom_guard_triggers = 0;
        }
        self.state_notify.notify_waiters();

        let built = build_llama_args(&self.cfg, &self.root, &m, &model_path, "127.0.0.1", 0, false);
        self.logs.add(
            "srv",
            &format!(
                "Loading {model_id} in-process (W4A{}, sparse_prefill={}, ctx={}, kv={}, video={}, lazy_mmproj={}, eom_guard={}{})",
                m.prefill_bits,
                m.sparse_prefill,
                m.context,
                m.kv,
                built.video_flag,
                m.lazy_mmproj,
                m.eom_guard,
                built.lora_note
            ),
            None,
        );

        let bridge = self.bridge.clone();
        let inner_prog = Arc::clone(&self.inner);
        let notify_prog = Arc::clone(&self.state_notify);
        let res = tokio::task::spawn_blocking(move || {
            for (k, v) in &built.env {
                std::env::set_var(k, v);
                let _ = bridge.set_env(k, v);
            }
            bridge.create_engine(&built.args, move |pct| {
                let mut st = inner_prog.lock().unwrap();
                st.load_percent = Some(pct.clamp(0, 100) as u8);
                drop(st);
                notify_prog.notify_waiters();
            })
        })
        .await?;

        let eng = match res {
            Ok(e) => Arc::new(e),
            Err(e) => {
                let mut inner = self.inner.lock().unwrap();
                inner.loading = false;
                inner.load_percent = None;
                inner
                    .model_status
                    .insert(model_id.to_string(), ModelStatus::failed(e.to_string()));
                drop(inner);
                self.state_notify.notify_waiters();
                return Err(e);
            }
        };

        let eng_props = Arc::clone(&eng);
        let props = tokio::task::spawn_blocking(move || {
            match eng_props.request_blocking("GET", "/props", "", &[], &[]) {
                Ok((200, _, body)) => {
                    serde_json::from_slice::<Value>(&body).unwrap_or_else(|_| Value::Object(Default::default()))
                }
                _ => Value::Object(Default::default()),
            }
        })
        .await
        .unwrap_or_else(|_| Value::Object(Default::default()));

        let (mm_loaded, mm_lazy) = eng.mmproj_status();
        let (eom_en, eom_trig) = eng.eom_guard_stats();
        let (tg_loop, tg_cb, tg_loop_trig, tg_cb_trig) = eng.thinking_guard_stats();

        {
            let mut inner = self.inner.lock().unwrap();
            inner.engine = Some(eng);
            inner.ready = true;
            inner.loading = false;
            inner.load_percent = None;
            inner.props_cache = props;
            inner.mmproj_loaded = mm_loaded;
            inner.mmproj_lazy = mm_lazy;
            inner.eom_guard_enabled = eom_en;
            inner.eom_guard_triggers = eom_trig;
            inner.thinking_loop_tokens = tg_loop;
            inner.thinking_max_codeblocks = tg_cb;
            inner.thinking_loop_triggers = tg_loop_trig;
            inner.thinking_codeblock_triggers = tg_cb_trig;
            inner
                .model_status
                .insert(model_id.to_string(), ModelStatus::loaded());
        }
        self.logs.add(
            "srv",
            &format!(
                "Engine ready (in-process): {model_id} [mmproj loaded={mm_loaded} lazy={mm_lazy}, eom_guard={eom_en}, thinking_guard={tg_loop}/{tg_cb}]"
            ),
            None,
        );
        self.state_notify.notify_waiters();
        Ok(())
    }

    async fn unload_model(&self) -> Result<()> {
        let old = {
            let mut inner = self.inner.lock().unwrap();
            inner.ready = false;
            inner.loading = false;
            inner.load_percent = None;
            inner.mmproj_loaded = false;
            inner.mmproj_lazy = false;
            inner.eom_guard_enabled = false;
            inner.eom_guard_triggers = 0;
            inner.thinking_loop_tokens = 0;
            inner.thinking_max_codeblocks = 0;
            inner.thinking_loop_triggers = 0;
            inner.thinking_codeblock_triggers = 0;
            inner.last_slots.clear();
            for v in inner.model_status.values_mut() {
                *v = ModelStatus::unloaded();
            }
            inner.engine.take()
        };
        if let Some(eng) = old {
            self.logs.add("srv", "Unloading in-process engine...", None);
            let _ = tokio::task::spawn_blocking(move || drop(eng)).await;
        }
        self.state_notify.notify_waiters();
        Ok(())
    }

    fn backend_base_url(&self) -> String {
        "inproc://ampere-bridge".to_string()
    }

    fn backend_mode(&self) -> &str {
        "inproc"
    }

    fn snapshot(&self) -> BackendSnapshot {
        let inner = self.inner.lock().unwrap();
        BackendSnapshot {
            ready: inner.ready,
            loading: inner.loading,
            load_percent: inner.load_percent,
            current_model_id: inner.current_model_id.clone(),
            model_status: inner.model_status.clone(),
            props_cache: inner.props_cache.clone(),
            last_slots: inner.last_slots.clone(),
            last_draft_stats: inner.last_draft_stats.clone(),
            backend_mode: "inproc".to_string(),
            mmproj_loaded: inner.mmproj_loaded,
            mmproj_lazy: inner.mmproj_lazy,
            eom_guard_enabled: inner.eom_guard_enabled,
            eom_guard_triggers: inner.eom_guard_triggers,
            thinking_loop_tokens: inner.thinking_loop_tokens,
            thinking_max_codeblocks: inner.thinking_max_codeblocks,
            thinking_loop_triggers: inner.thinking_loop_triggers,
            thinking_codeblock_triggers: inner.thinking_codeblock_triggers,
        }
    }

    fn is_attached(&self) -> bool {
        false
    }

    fn set_draft_stats(&self, offered: u64, accepted: u64) {
        let mut inner = self.inner.lock().unwrap();
        inner.last_draft_stats.offered = Some(offered);
        inner.last_draft_stats.accepted = Some(accepted);
    }

    async fn forward_request(&self, req: ForwardRequest) -> Result<ForwardResponse> {
        let eng = {
            self.inner
                .lock()
                .unwrap()
                .engine
                .clone()
                .ok_or_else(|| anyhow::anyhow!("Engine is not loaded"))?
        };
        let resp = eng
            .request_async(req.method, req.path, req.query, req.body, req.headers)
            .await?;
        let body = match resp.body {
            EngineResponseBody::Full(b) => ForwardBody::Full(b),
            EngineResponseBody::Stream { rx, cancel } => {
                ForwardBody::Stream(Box::pin(CancelStream { rx, cancel }))
            }
        };
        Ok(ForwardResponse {
            status: resp.head.status,
            content_type: resp.head.content_type,
            body,
        })
    }

    async fn ensure_mmproj(&self) -> Result<()> {
        let eng = {
            self.inner
                .lock()
                .unwrap()
                .engine
                .clone()
                .ok_or_else(|| anyhow::anyhow!("Engine is not loaded"))?
        };
        // Check NVML free VRAM before lazy-loading mmproj to warn early on tight 24 GiB budgets.
        let (now, _, _) = self.hw.snapshot();
        if let Some(g) = now.gpus.first() {
            let free = g.mem_total.saturating_sub(g.mem_used);
            if free < 1_300 * 1024 * 1024 {
                self.logs.add(
                    "srv",
                    &format!(
                        "Warning: low free VRAM ({:.2} GiB) before loading mmproj",
                        free as f64 / (1024.0 * 1024.0 * 1024.0)
                    ),
                    Some("warn"),
                );
            }
        }
        let eng2 = Arc::clone(&eng);
        tokio::task::spawn_blocking(move || eng2.ensure_mmproj()).await??;
        let (mm_loaded, mm_lazy) = eng.mmproj_status();
        {
            let mut inner = self.inner.lock().unwrap();
            inner.mmproj_loaded = mm_loaded;
            inner.mmproj_lazy = mm_lazy;
        }
        self.logs.add("srv", "mmproj loaded on demand", None);
        self.state_notify.notify_waiters();
        Ok(())
    }

    async fn unload_mmproj(&self) -> Result<()> {
        let eng = {
            self.inner
                .lock()
                .unwrap()
                .engine
                .clone()
                .ok_or_else(|| anyhow::anyhow!("Engine is not loaded"))?
        };
        let eng2 = Arc::clone(&eng);
        tokio::task::spawn_blocking(move || eng2.unload_mmproj()).await??;
        let (mm_loaded, mm_lazy) = eng.mmproj_status();
        {
            let mut inner = self.inner.lock().unwrap();
            inner.mmproj_loaded = mm_loaded;
            inner.mmproj_lazy = mm_lazy;
        }
        self.logs.add("srv", "mmproj unloaded (VRAM released)", None);
        self.state_notify.notify_waiters();
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        self.stop_poll.store(true, Ordering::Relaxed);
        self.unload_model().await
    }
}
