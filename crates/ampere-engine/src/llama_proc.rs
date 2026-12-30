use crate::backend::{BackendSnapshot, DraftStats, EngineBackend, ModelStatus};
use crate::job::WindowsJob;
use ampere_core::config::AmpereConfig;
use ampere_core::logs::LogRing;
use ampere_core::media::detect_ffmpeg_dir;
use anyhow::{bail, Result};
use async_trait::async_trait;
use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Notify;

struct ProcInner {
    current_model_id: String,
    model_status: HashMap<String, ModelStatus>,
    ready: bool,
    loading: bool,
    load_percent: Option<u8>,
    props_cache: Value,
    last_slots: Vec<Value>,
    last_draft_stats: DraftStats,
    child: Option<Child>,
    generation: u64,
}

pub struct LlamaServerBackend {
    cfg: AmpereConfig,
    root: PathBuf,
    backend_host: String,
    backend_port: u16,
    attach_url: Option<String>,
    logs: Arc<LogRing>,
    state_notify: Arc<Notify>,
    job: Option<WindowsJob>,
    inner: Arc<Mutex<ProcInner>>,
    stop_poll: AtomicBool,
    poll_client: reqwest::Client,
}

impl LlamaServerBackend {
    pub fn new(
        cfg: AmpereConfig,
        root: PathBuf,
        backend_host: String,
        backend_port: u16,
        attach_url: Option<String>,
        logs: Arc<LogRing>,
        state_notify: Arc<Notify>,
    ) -> Arc<Self> {
        let mut status = HashMap::new();
        for m in &cfg.models {
            status.insert(m.id.clone(), ModelStatus::unloaded());
        }
        let current_model_id = cfg.initial_model_id();
        let attach_clean = attach_url.map(|u| u.trim_end_matches('/').to_string());
        let poll_client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()
            .expect("reqwest client");

        let me = Arc::new(Self {
            cfg,
            root,
            backend_host,
            backend_port,
            attach_url: attach_clean,
            logs,
            state_notify,
            job: WindowsJob::new_kill_on_close(),
            inner: Arc::new(Mutex::new(ProcInner {
                current_model_id,
                model_status: status,
                ready: false,
                loading: false,
                load_percent: None,
                props_cache: Value::Object(Default::default()),
                last_slots: Vec::new(),
                last_draft_stats: DraftStats::default(),
                child: None,
                generation: 0,
            })),
            stop_poll: AtomicBool::new(false),
            poll_client,
        });
        me.start_poller();
        me
    }

    fn start_poller(self: &Arc<Self>) {
        let me = Arc::clone(self);
        tokio::spawn(async move {
            while !me.stop_poll.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_secs(1)).await;
                if me.stop_poll.load(Ordering::Relaxed) {
                    break;
                }
                let base = me.backend_base_url();
                let mut ready = false;
                if let Ok(resp) = me.poll_client.get(format!("{base}/health")).send().await {
                    if resp.status().is_success() {
                        if let Ok(data) = resp.json::<Value>().await {
                            let st = data.get("status").and_then(|v| v.as_str()).unwrap_or("");
                            ready = st == "ok" || st == "no slot available";
                        }
                    }
                }

                let was_ready = me.inner.lock().unwrap().ready;
                if ready && !was_ready {
                    let props = match me.poll_client.get(format!("{base}/props")).send().await {
                        Ok(r) if r.status().is_success() => r
                            .json::<Value>()
                            .await
                            .unwrap_or_else(|_| Value::Object(Default::default())),
                        _ => Value::Object(Default::default()),
                    };
                    let mid = {
                        let mut inner = me.inner.lock().unwrap();
                        inner.ready = true;
                        inner.loading = false;
                        inner.load_percent = None;
                        inner.props_cache = props;
                        let mid = inner.current_model_id.clone();
                        if inner.model_status.contains_key(&mid) {
                            inner.model_status.insert(mid.clone(), ModelStatus::loaded());
                        }
                        mid
                    };
                    me.logs.add("srv", &format!("Engine ready: {mid}"), None);
                    me.state_notify.notify_waiters();
                } else if !ready && was_ready && me.is_attached() {
                    {
                        let mut inner = me.inner.lock().unwrap();
                        inner.ready = false;
                        let mid = inner.current_model_id.clone();
                        if inner.model_status.contains_key(&mid) {
                            inner.model_status.insert(mid, ModelStatus::unloaded());
                        }
                    }
                    me.state_notify.notify_waiters();
                }

                if ready {
                    if let Ok(resp) = me.poll_client.get(format!("{base}/slots")).send().await {
                        if resp.status().is_success() {
                            if let Ok(Value::Array(slots)) = resp.json::<Value>().await {
                                me.inner.lock().unwrap().last_slots = slots;
                            }
                        }
                    }
                }

                // Detect unexpected child exit cleanly.
                let exited = {
                    let mut inner = me.inner.lock().unwrap();
                    if let Some(ref mut ch) = inner.child {
                        match ch.try_wait() {
                            Ok(Some(st)) => {
                                let code = st.code().unwrap_or(-1);
                                let mid = inner.current_model_id.clone();
                                inner.child.take();
                                inner.ready = false;
                                inner.loading = false;
                                inner.load_percent = None;
                                if code != 0 {
                                    inner.model_status.insert(
                                        mid,
                                        ModelStatus::failed(format!(
                                            "llama-server exited with code {code}"
                                        )),
                                    );
                                } else {
                                    inner.model_status.insert(mid, ModelStatus::unloaded());
                                }
                                Some(code)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                };
                if let Some(code) = exited {
                    if code != 0 {
                        me.logs.add(
                            "srv",
                            &format!("llama-server exited unexpectedly (code {code})"),
                            Some("err"),
                        );
                    }
                    me.state_notify.notify_waiters();
                }
            }
        });
    }

    fn spawn_pipe_reader<R: AsyncRead + Unpin + Send + 'static>(
        reader: R,
        inner: Arc<Mutex<ProcInner>>,
        logs: Arc<LogRing>,
        notify: Arc<Notify>,
        generation: u64,
    ) {
        tokio::spawn(async move {
            let re_acc = Regex::new(r"(?i)drafted\s*=\s*(\d+).*?accepted\s*=\s*(\d+)").unwrap();
            let mut lines = BufReader::new(reader).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let s = line.trim_end_matches(&['\r', '\n'][..]);
                if s.is_empty() {
                    continue;
                }
                logs.add("eng", s, None);
                let low = s.to_lowercase();
                let mut changed = false;
                {
                    let mut st = inner.lock().unwrap();
                    if st.generation == generation && st.loading {
                        if low.contains("loading model") {
                            st.load_percent = Some(25);
                            changed = true;
                        } else if low.contains("kv buffer") || low.contains("offloaded") {
                            st.load_percent = Some(65);
                            changed = true;
                        } else if low.contains("server is listening")
                            || low.contains("starting the main loop")
                        {
                            st.load_percent = Some(100);
                            changed = true;
                        }
                    }
                    if let Some(c) = re_acc.captures(s) {
                        if let (Ok(off), Ok(acc)) = (c[1].parse::<u64>(), c[2].parse::<u64>()) {
                            st.last_draft_stats.offered = Some(off);
                            st.last_draft_stats.accepted = Some(acc);
                        }
                    }
                }
                if changed {
                    notify.notify_waiters();
                }
            }
        });
    }
}

#[async_trait]
impl EngineBackend for LlamaServerBackend {
    async fn load_model(&self, model_id: &str) -> Result<()> {
        if let Some(ref url) = self.attach_url {
            self.logs.add(
                "srv",
                &format!("Attached mode ({url}): skipping local spawn"),
                None,
            );
            return Ok(());
        }
        let Some(m) = self.cfg.find_model(model_id).cloned() else {
            bail!("Unknown model: {model_id}");
        };
        let llama_bin = self.cfg.resolve_llama_bin(&self.root);
        if !llama_bin.exists() {
            bail!("llama-server.exe not found: {}", llama_bin.display());
        }
        let model_path = m.resolve_model_path(&self.root);
        if !model_path.exists() {
            bail!("Model file not found: {}", model_path.display());
        }

        self.unload_model().await?;

        let generation = {
            let mut inner = self.inner.lock().unwrap();
            inner.generation += 1;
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
            inner.generation
        };
        self.state_notify.notify_waiters();

        let mut cmd = Command::new(&llama_bin);
        cmd.current_dir(&self.root);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }

        if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
            let mut new_path = String::new();
            for sub in ["bin\\x64", "bin"] {
                let cdir = Path::new(&cuda_path).join(sub);
                if cdir.is_dir() {
                    new_path.push_str(&cdir.to_string_lossy());
                    new_path.push(';');
                }
            }
            if let Ok(cur) = std::env::var("PATH") {
                new_path.push_str(&cur);
            }
            cmd.env("PATH", new_path);
        }
        cmd.env("SPEC_TREE_N", m.spec_tree_n.to_string());
        cmd.env("SPEC_TREE_GROW", &m.spec_tree_grow);
        cmd.env("GGML_CUDA_U4_PREFETCH", m.u4_prefetch.to_string());
        cmd.env("AMPERE_PREFILL_BITS", m.prefill_bits.to_string());
        cmd.env("AMPERE_PREFILL_MIN_N", m.prefill_min_n.to_string());

        let ngl = m.n_gpu_layers.unwrap_or(999);
        let mut args: Vec<String> = vec![
            "-m".into(),
            model_path.to_string_lossy().into_owned(),
            "-ngl".into(),
            ngl.to_string(),
            "-fa".into(),
            "on".into(),
            "-np".into(),
            "1".into(),
            "-c".into(),
            m.context.to_string(),
            "-b".into(),
            m.batch.to_string(),
            "-ub".into(),
            m.ubatch.to_string(),
            "-ctk".into(),
            m.kv.clone(),
            "-ctv".into(),
            m.kv.clone(),
            "-n".into(),
            "-1".into(),
            "--no-context-shift".into(),
            "--ctx-checkpoints".into(),
            "32".into(),
            "--cache-idle-slots".into(),
            "--metrics".into(),
            "--slots".into(),
            "--jinja".into(),
            "--temp".into(),
            m.temp.to_string(),
            "--top-p".into(),
            m.top_p.to_string(),
            "--top-k".into(),
            m.top_k.to_string(),
            "--alias".into(),
            m.id.clone(),
            "--host".into(),
            self.backend_host.clone(),
            "--port".into(),
            self.backend_port.to_string(),
        ];

        if let Some(mp) = m.min_p {
            args.extend(["--min-p".into(), mp.to_string()]);
        }
        if let Some(pp) = m.presence_penalty {
            args.extend(["--presence-penalty".into(), pp.to_string()]);
        }
        if let Some(dp) = m.resolve_opt_path(&self.root, &m.draft_file) {
            if dp.exists() {
                args.extend([
                    "--model-draft".into(),
                    dp.to_string_lossy().into_owned(),
                    "-ngld".into(),
                    "999".into(),
                    "--spec-type".into(),
                    "draft-dflash".into(),
                    "--spec-draft-n-max".into(),
                    "15".into(),
                ]);
            }
        }
        let mut video_flag = "off";
        if let Some(mp) = m.resolve_opt_path(&self.root, &m.mmproj_file) {
            if mp.exists() {
                args.extend([
                    "--mmproj".into(),
                    mp.to_string_lossy().into_owned(),
                    "--image-max-tokens".into(),
                    m.image_max_tokens.to_string(),
                ]);
                if m.video {
                    args.extend(["--video-fps".into(), m.video_fps.to_string()]);
                    if let Some(iv) = m.video_timestamp_interval {
                        args.extend(["--video-timestamp-interval".into(), iv.to_string()]);
                    }
                    let ff_cfg = m
                        .video_ffmpeg_dir
                        .as_deref()
                        .or(self.cfg.video_ffmpeg_dir.as_deref());
                    if let Some(ffdir) = detect_ffmpeg_dir(ff_cfg) {
                        args.extend(["--video-ffmpeg-dir".into(), ffdir]);
                        video_flag = "on";
                    }
                }
                if let Some(media_p) = m
                    .media_path
                    .as_deref()
                    .or(self.cfg.media_path.as_deref())
                {
                    args.extend(["--media-path".into(), media_p.to_string()]);
                }
                if m.media_allow_private_urls
                    .or(self.cfg.media_allow_private_urls)
                    .unwrap_or(false)
                {
                    args.push("--media-allow-private-urls".into());
                }
            }
        }
        let mut lora_note = String::new();
        if let Some(lp) = m.resolve_opt_path(&self.root, &m.lora_file) {
            if lp.exists() {
                args.extend(["--lora".into(), lp.to_string_lossy().into_owned()]);
                if let Some(name) = lp.file_name().and_then(|n| n.to_str()) {
                    lora_note = format!(", lora={name}");
                }
            }
        }
        args.extend([
            "--reasoning-budget".into(),
            m.reasoning_budget_cli().to_string(),
            "--reasoning-budget-message".into(),
            m.reasoning_budget_message_or_default().to_string(),
        ]);
        args.extend(m.extra_args.iter().cloned());
        cmd.args(&args);

        self.logs.add(
            "srv",
            &format!(
                "Starting llama-server for {model_id} (W4A{}, ctx={}, kv={}, video={video_flag}{lora_note})",
                m.prefill_bits, m.context, m.kv
            ),
            None,
        );

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let mut inner = self.inner.lock().unwrap();
                inner.loading = false;
                inner.load_percent = None;
                inner
                    .model_status
                    .insert(model_id.to_string(), ModelStatus::failed(e.to_string()));
                drop(inner);
                self.state_notify.notify_waiters();
                return Err(e.into());
            }
        };

        #[cfg(windows)]
        if let Some(ref job) = self.job {
            if let Some(h) = child.raw_handle() {
                let _ = job.assign_raw_handle(h);
            }
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        {
            let mut inner = self.inner.lock().unwrap();
            inner.child = Some(child);
        }

        if let Some(so) = stdout {
            Self::spawn_pipe_reader(
                so,
                Arc::clone(&self.inner),
                Arc::clone(&self.logs),
                Arc::clone(&self.state_notify),
                generation,
            );
        }
        if let Some(se) = stderr {
            Self::spawn_pipe_reader(
                se,
                Arc::clone(&self.inner),
                Arc::clone(&self.logs),
                Arc::clone(&self.state_notify),
                generation,
            );
        }
        Ok(())
    }

    async fn unload_model(&self) -> Result<()> {
        if self.is_attached() {
            return Ok(());
        }
        let child_opt = {
            let mut inner = self.inner.lock().unwrap();
            inner.generation += 1;
            inner.ready = false;
            inner.loading = false;
            inner.load_percent = None;
            for v in inner.model_status.values_mut() {
                *v = ModelStatus::unloaded();
            }
            inner.child.take()
        };
        if let Some(mut ch) = child_opt {
            self.logs.add("srv", "Stopping llama-server...", None);
            let _ = ch.kill().await;
            let _ = tokio::time::timeout(Duration::from_secs(5), ch.wait()).await;
        }
        self.state_notify.notify_waiters();
        Ok(())
    }

    fn backend_base_url(&self) -> String {
        if let Some(ref u) = self.attach_url {
            u.clone()
        } else {
            format!("http://{}:{}", self.backend_host, self.backend_port)
        }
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
        }
    }

    fn is_attached(&self) -> bool {
        self.attach_url.is_some()
    }

    fn set_draft_stats(&self, offered: u64, accepted: u64) {
        let mut inner = self.inner.lock().unwrap();
        inner.last_draft_stats.offered = Some(offered);
        inner.last_draft_stats.accepted = Some(accepted);
    }

    async fn shutdown(&self) -> Result<()> {
        self.stop_poll.store(true, Ordering::Relaxed);
        self.unload_model().await
    }
}
