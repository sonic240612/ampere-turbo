use ampere_core::config::AmpereConfig;
use ampere_core::gguf::inspect_gguf_header;
use ampere_core::logs::LogRing;
use ampere_core::media::detect_ffmpeg_dir;
use ampere_core::monitor::{fmt_bytes, RequestMonitor};
use ampere_core::MONITOR_CAPACITY;
use ampere_engine::backend::{EngineBackend, ForwardBody, ForwardRequest};
use ampere_engine::hardware::HardwareSampler;
use ampere_engine::inproc::InProcessBackend;
use ampere_engine::llama_proc::LlamaServerBackend;
use ampere_server::routes::build_router;
use ampere_server::state::AppState;
use anyhow::{bail, Result};
use bytes::Bytes;
use chrono::Local;
use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Notify;

fn detect_tailscale_ipv4() -> Result<Ipv4Addr> {
    let out = std::process::Command::new("tailscale")
        .args(["ip", "-4"])
        .output()
        .map_err(|e| anyhow::anyhow!("Failed to run 'tailscale ip -4': {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "'tailscale ip -4' failed (exit {}): {}",
            out.status,
            stderr.trim()
        );
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines() {
        let s = line.trim();
        if let Ok(ip) = s.parse::<Ipv4Addr>() {
            return Ok(ip);
        }
    }
    bail!("'tailscale ip -4' returned no valid IPv4 address")
}

fn push_unique_addr(addrs: &mut Vec<SocketAddr>, addr: SocketAddr) {
    if !addrs.contains(&addr) {
        addrs.push(addr);
    }
}

fn resolve_bind_addrs(
    host_spec: &str,
    port: u16,
    warnings: &mut Vec<String>,
) -> Result<Vec<SocketAddr>> {
    let tokens: Vec<&str> = host_spec
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        bail!("Empty host specification");
    }

    let only_tailscale = tokens.len() == 1 && tokens[0].eq_ignore_ascii_case("tailscale");
    let mut addrs: Vec<SocketAddr> = Vec::new();

    for tok in tokens {
        if tok.eq_ignore_ascii_case("localhost") {
            push_unique_addr(&mut addrs, SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port));
            push_unique_addr(&mut addrs, SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port));
        } else if tok.eq_ignore_ascii_case("tailscale") {
            match detect_tailscale_ipv4() {
                Ok(ip) => push_unique_addr(&mut addrs, SocketAddr::new(IpAddr::V4(ip), port)),
                Err(e) => {
                    if only_tailscale {
                        return Err(e);
                    }
                    warnings.push(format!(
                        "Skipping 'tailscale' bind address ({e}); serving remaining interfaces"
                    ));
                }
            }
        } else {
            let cleaned = tok
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(tok);
            let ip: IpAddr = cleaned
                .parse()
                .map_err(|e| anyhow::anyhow!("Invalid bind host '{tok}': {e}"))?;
            push_unique_addr(&mut addrs, SocketAddr::new(ip, port));
        }
    }

    if addrs.is_empty() {
        bail!("No bind addresses resolved from host specification '{host_spec}'");
    }
    Ok(addrs)
}

#[derive(Parser)]
#[command(name = "ampere-turbo", version, about = "Ampere Turbo v2 Rust server and CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the dashboard and OpenAI/Anthropic server
    Serve {
        #[arg(long, default_value = "ampere_config.json")]
        config: PathBuf,
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        backend_port: Option<u16>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        lazy: bool,
        #[arg(long)]
        attach: Option<String>,
        /// Execution backend: auto (prefer inproc), inproc (FFI DLL), or proc (llama-server subprocess)
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long)]
        totals_file: Option<PathBuf>,
    },
    /// Verify GPU/NVML, bridge DLL, llama-server binary, FFmpeg, sm86 kernels, and model GGUF headers
    Doctor {
        #[arg(long, default_value = "ampere_config.json")]
        config: PathBuf,
    },
    /// Print configured models, GGUF family detection, and feature flags
    Models {
        #[arg(long, default_value = "ampere_config.json")]
        config: PathBuf,
    },
    /// Run a deterministic prefill + decode benchmark against a configured model
    Bench {
        #[arg(long, default_value = "ampere_config.json")]
        config: PathBuf,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        gen_tokens: usize,
        #[arg(long, default_value_t = 1)]
        runs: usize,
        /// Execution backend: auto, inproc, or proc
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long)]
        json: bool,
    },
}

fn config_root(cfg_path: &Path) -> PathBuf {
    let abs = if cfg_path.is_absolute() {
        cfg_path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(cfg_path)
    };
    abs.parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
}

fn select_backend(
    mode: &str,
    cfg: &AmpereConfig,
    root: &Path,
    backend_port: u16,
    attach: Option<String>,
    hw: Arc<HardwareSampler>,
    logs: Arc<LogRing>,
    state_notify: Arc<Notify>,
) -> Result<Arc<dyn EngineBackend>> {
    if attach.is_some() {
        return Ok(LlamaServerBackend::new(
            cfg.clone(),
            root.to_path_buf(),
            "127.0.0.1".to_string(),
            backend_port,
            attach,
            logs,
            state_notify,
        ));
    }

    let eff = if mode == "auto" {
        cfg.backend.as_deref().unwrap_or("auto")
    } else {
        mode
    }
    .to_ascii_lowercase();

    match eff.as_str() {
        "proc" | "subprocess" => Ok(LlamaServerBackend::new(
            cfg.clone(),
            root.to_path_buf(),
            "127.0.0.1".to_string(),
            backend_port,
            None,
            logs,
            state_notify,
        )),
        "inproc" | "ffi" => {
            let b = InProcessBackend::new(cfg.clone(), root.to_path_buf(), hw, logs, state_notify)?;
            Ok(b)
        }
        "auto" => {
            let dll = cfg.resolve_bridge_dll(root);
            if dll.exists() {
                match InProcessBackend::new(
                    cfg.clone(),
                    root.to_path_buf(),
                    Arc::clone(&hw),
                    Arc::clone(&logs),
                    Arc::clone(&state_notify),
                ) {
                    Ok(b) => return Ok(b),
                    Err(e) => {
                        logs.add(
                            "srv",
                            &format!(
                                "In-process bridge load failed ({e}); falling back to llama-server subprocess"
                            ),
                            Some("warn"),
                        );
                    }
                }
            }
            Ok(LlamaServerBackend::new(
                cfg.clone(),
                root.to_path_buf(),
                "127.0.0.1".to_string(),
                backend_port,
                None,
                logs,
                state_notify,
            ))
        }
        other => bail!("Unknown --backend mode '{other}' (expected auto, inproc, or proc)"),
    }
}

fn synthetic_prompt(approx_tokens: usize) -> String {
    let unit = "The quick brown fox jumps over the lazy dog while Ampere Tensor Cores compute quantized matrix multiplications on RTX 3090. ";
    let mut s = String::with_capacity(approx_tokens * 6 + 128);
    s.push_str("Read the following technical passage and then write a concise summary in plain English:\n\n");
    // Rough heuristic: ~20 tokens per repeat of unit
    let reps = (approx_tokens / 20).max(1);
    for _ in 0..reps {
        s.push_str(unit);
    }
    s
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Serve {
            config,
            host,
            port,
            backend_port,
            model,
            lazy,
            attach,
            backend,
            totals_file,
        } => {
            let root = config_root(&config);
            let mut cfg = AmpereConfig::load(&config)?;
            if let Some(m) = model {
                cfg.default_model = Some(m);
            }
            let bind_host = host.unwrap_or_else(|| cfg.host.clone());
            let bind_port = port.unwrap_or(cfg.port);
            let be_port = backend_port.unwrap_or_else(|| cfg.effective_backend_port(bind_port));
            let totals_path = totals_file.unwrap_or_else(|| root.join("ampere_totals.json"));
            let log_path = root.join("ampere_dashboard.log");

            let logs = LogRing::new(Some(&log_path));
            let monitor = Arc::new(RequestMonitor::new(MONITOR_CAPACITY));
            let state_notify = Arc::new(Notify::new());
            let hw = HardwareSampler::new();
            let be = select_backend(
                &backend,
                &cfg,
                &root,
                be_port,
                attach.clone(),
                Arc::clone(&hw),
                Arc::clone(&logs),
                Arc::clone(&state_notify),
            )?;
            let state = AppState::new(
                cfg.clone(),
                root,
                totals_path,
                Arc::clone(&be),
                hw,
                Arc::clone(&logs),
                monitor,
                state_notify,
            );

            let mut bind_warnings = Vec::new();
            let addrs = resolve_bind_addrs(&bind_host, bind_port, &mut bind_warnings)?;
            let mut listeners: Vec<(SocketAddr, tokio::net::TcpListener)> = Vec::new();
            let has_v4_loopback = addrs
                .iter()
                .any(|a| matches!(a.ip(), IpAddr::V4(ip) if ip.is_loopback()));
            for addr in addrs {
                match tokio::net::TcpListener::bind(addr).await {
                    Ok(l) => listeners.push((addr, l)),
                    Err(e)
                        if addr.ip() == IpAddr::V6(Ipv6Addr::LOCALHOST)
                            && has_v4_loopback
                            && e.kind() == std::io::ErrorKind::AddrNotAvailable =>
                    {
                        bind_warnings.push(format!(
                            "Skipping unavailable IPv6 loopback {addr} ({e})"
                        ));
                    }
                    Err(e) => bail!("Failed to bind {addr}: {e}"),
                }
            }
            if listeners.is_empty() {
                bail!("No listeners bound for host '{bind_host}' and port {bind_port}");
            }
            let app = build_router(Arc::clone(&state));

            logs.write_raw(&format!(
                "=== Ampere Turbo v2 Dashboard started {} (pid={}, backend={}) ===",
                Local::now().format("%Y-%m-%d %H:%M:%S"),
                std::process::id(),
                be.backend_mode()
            ));
            for w in &bind_warnings {
                logs.add("srv", w, Some("warn"));
            }
            let urls: Vec<String> = listeners.iter().map(|(a, _)| format!("http://{a}")).collect();
            logs.add(
                "srv",
                &format!(
                    "Ampere Turbo v2 listening on {} (backend={})",
                    urls.join(", "),
                    be.backend_mode()
                ),
                None,
            );

            let init_model = cfg.initial_model_id();
            if !lazy && attach.is_none() && !init_model.is_empty() {
                let b = Arc::clone(&be);
                let l = Arc::clone(&logs);
                tokio::spawn(async move {
                    if let Err(e) = b.load_model(&init_model).await {
                        l.add(
                            "srv",
                            &format!("Initial load_model({init_model}) failed: {e}"),
                            Some("err"),
                        );
                    }
                });
            }

            let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
            let state_sig = Arc::clone(&state);
            let logs_sig = Arc::clone(&logs);
            let sig_task = tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                logs_sig.add("srv", "Received Ctrl+C, shutting down...", None);
                state_sig.shutdown().await;
                let _ = shutdown_tx.send(true);
            });

            let mut serve_tasks = Vec::with_capacity(listeners.len());
            for (addr, listener) in listeners {
                let app_clone = app.clone();
                let mut rx = shutdown_rx.clone();
                let logs_task = Arc::clone(&logs);
                serve_tasks.push(tokio::spawn(async move {
                    let res = axum::serve(
                        listener,
                        app_clone.into_make_service_with_connect_info::<SocketAddr>(),
                    )
                    .with_graceful_shutdown(async move {
                        while !*rx.borrow() {
                            if rx.changed().await.is_err() {
                                break;
                            }
                        }
                    })
                    .await;
                    if let Err(e) = res {
                        logs_task.add("srv", &format!("Listener error on {addr}: {e}"), Some("err"));
                    }
                }));
            }
            for task in serve_tasks {
                let _ = task.await;
            }
            sig_task.abort();

            state.shutdown().await;
            logs.write_raw(&format!(
                "=== Ampere Turbo v2 Dashboard stopped {} ===",
                Local::now().format("%Y-%m-%d %H:%M:%S")
            ));
            Ok(())
        }
        Commands::Doctor { config } => {
            let root = config_root(&config);
            let cfg = AmpereConfig::load(&config)?;
            let mut errors = 0usize;

            let hw = HardwareSampler::new();
            let (now, st, _) = hw.snapshot();
            println!(
                "telemetry: source={} driver={} cuda={}",
                st.source,
                if st.driver.is_empty() { "-" } else { &st.driver },
                if st.cuda.is_empty() { "-" } else { &st.cuda }
            );
            if st.gpus.is_empty() {
                println!("ERROR: no NVIDIA GPU detected");
                errors += 1;
            } else {
                for (gs, gn) in st.gpus.iter().zip(now.gpus.iter()) {
                    let cc = gs.compute_cap.as_deref().unwrap_or("?");
                    println!(
                        "gpu {}: {} (sm={}) vram={} / {} power_limit={}W",
                        gs.index,
                        gs.name,
                        cc,
                        fmt_bytes(gn.mem_used),
                        fmt_bytes(gn.mem_total),
                        gn.power_limit.map(|p| format!("{p:.0}")).unwrap_or_else(|| "?".into())
                    );
                }
            }
            println!(
                "host: cpu={} ram={} / {}",
                st.cpu_name,
                fmt_bytes(now.ram_used),
                fmt_bytes(now.ram_total)
            );

            let llama_bin = cfg.resolve_llama_bin(&root);
            if llama_bin.exists() {
                println!("llama-server: OK ({})", llama_bin.display());
            } else {
                println!("ERROR: llama-server not found ({})", llama_bin.display());
                errors += 1;
            }

            let bridge_dll = cfg.resolve_bridge_dll(&root);
            if bridge_dll.exists() {
                match ampere_ffi::BridgeLib::load(&bridge_dll) {
                    Ok(lib) => println!(
                        "ampere-bridge: OK (ABI v{}, {})",
                        lib.version(),
                        bridge_dll.display()
                    ),
                    Err(e) => {
                        println!("ERROR: ampere-bridge failed to load: {e}");
                        errors += 1;
                    }
                }
            } else {
                println!("warn: ampere-bridge.dll not found ({})", bridge_dll.display());
            }

            let kdir = root.join("kernels").join("sm86");
            let kcount = std::fs::read_dir(&kdir)
                .map(|rd| rd.filter_map(|e| e.ok()).count())
                .unwrap_or(0);
            println!("kernels/sm86: {} file(s) ({})", kcount, kdir.display());

            match detect_ffmpeg_dir(cfg.video_ffmpeg_dir.as_deref()) {
                Some(d) => println!("ffmpeg (video): OK ({d})"),
                None => println!("warn: ffmpeg/ffprobe not found (video input disabled)"),
            }

            for m in &cfg.models {
                let mp = m.resolve_model_path(&root);
                if !mp.exists() {
                    println!("ERROR: model '{}' missing ({})", m.id, mp.display());
                    errors += 1;
                    continue;
                }
                match inspect_gguf_header(&mp) {
                    Ok(meta) => {
                        println!(
                            "model '{}': OK family={} arch={} ctx={} layers={} experts={} size={} lazy_mmproj={} eom_guard={}",
                            m.id,
                            meta.family().as_str(),
                            meta.architecture.as_deref().unwrap_or("?"),
                            meta.context_length.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
                            meta.block_count.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
                            meta.expert_count.map(|v| v.to_string()).unwrap_or_else(|| "dense".into()),
                            fmt_bytes(meta.file_bytes),
                            m.lazy_mmproj,
                            m.eom_guard
                        );
                    }
                    Err(e) => {
                        println!("ERROR: model '{}' invalid GGUF: {e}", m.id);
                        errors += 1;
                    }
                }
                for (label, raw) in [
                    ("draft", &m.draft_file),
                    ("mmproj", &m.mmproj_file),
                    ("lora", &m.lora_file),
                ] {
                    if let Some(p) = m.resolve_opt_path(&root, raw) {
                        if !p.exists() {
                            println!("warn: model '{}' {label} missing ({})", m.id, p.display());
                        }
                    }
                }
            }

            let mut bind_warns = Vec::new();
            match resolve_bind_addrs(&cfg.host, cfg.port, &mut bind_warns) {
                Ok(addrs) => {
                    for w in bind_warns {
                        println!("warn: {w}");
                    }
                    for addr in addrs {
                        match TcpListener::bind(addr) {
                            Ok(_) => println!("port: {addr} is free"),
                            Err(e) => println!("warn: port {addr} busy or unavailable ({e})"),
                        }
                    }
                }
                Err(e) => {
                    println!("ERROR: invalid host '{}': {e}", cfg.host);
                    errors += 1;
                }
            }

            if errors == 0 {
                println!("doctor: no problems found");
                Ok(())
            } else {
                println!("doctor: {errors} error(s) found");
                std::process::exit(1);
            }
        }
        Commands::Models { config } => {
            let root = config_root(&config);
            let cfg = AmpereConfig::load(&config)?;
            println!(
                "{:<38} {:<13} {:<12} {:>9} {:>8} {:<6} {:<10} {:<5} {:<5} {:<7}",
                "ID", "FAMILY", "ARCH", "SIZE", "CTX", "KV", "PREF", "LAZY", "EOM", "GUARD"
            );
            for m in &cfg.models {
                let mp = m.resolve_model_path(&root);
                let (family, arch, size) = if mp.exists() {
                    let meta = inspect_gguf_header(&mp).ok();
                    let sz = mp.metadata().map(|md| fmt_bytes(md.len())).unwrap_or_else(|_| "-".into());
                    let fam = meta
                        .as_ref()
                        .map(|x| x.family().as_str().to_string())
                        .unwrap_or_else(|| "?".into());
                    (
                        fam,
                        meta.and_then(|x| x.architecture).unwrap_or_else(|| "?".into()),
                        sz,
                    )
                } else {
                    ("missing".into(), "missing".into(), "-".into())
                };
                let pref = if m.sparse_prefill > 0 {
                    format!("W4A{}+sp{}", m.prefill_bits, m.sparse_prefill)
                } else {
                    format!("W4A{}", m.prefill_bits)
                };
                println!(
                    "{:<38} {:<13} {:<12} {:>9} {:>8} {:<6} {:<10} {:<5} {:<5} {}/{}",
                    m.id,
                    family,
                    arch,
                    size,
                    m.context,
                    m.kv,
                    pref,
                    if m.lazy_mmproj { "yes" } else { "no" },
                    if m.eom_guard { "yes" } else { "no" },
                    m.thinking_loop_tokens,
                    m.thinking_max_codeblocks
                );
            }
            Ok(())
        }
        Commands::Bench {
            config,
            model,
            prompt_tokens,
            gen_tokens,
            runs,
            backend,
            json: as_json,
        } => {
            let root = config_root(&config);
            let cfg = AmpereConfig::load(&config)?;
            let model_id = model.unwrap_or_else(|| cfg.initial_model_id());
            if model_id.is_empty() {
                bail!("No model specified and config has no models");
            }
            let logs = LogRing::new(None);
            let state_notify = Arc::new(Notify::new());
            let hw = HardwareSampler::new();
            let be = select_backend(
                &backend,
                &cfg,
                &root,
                18091,
                None,
                Arc::clone(&hw),
                Arc::clone(&logs),
                Arc::clone(&state_notify),
            )?;

            let t_load = Instant::now();
            be.load_model(&model_id).await?;
            // Wait until backend reports ready (proc mode polls /health asynchronously)
            for _ in 0..180 {
                if be.snapshot().ready {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            if !be.snapshot().ready {
                let _ = be.shutdown().await;
                bail!("Timed out waiting for model '{model_id}' to become ready");
            }
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let bsnap = be.snapshot();
            let prompt = synthetic_prompt(prompt_tokens);
            let mut results: Vec<Value> = Vec::new();
            for run in 0..runs.max(1) {
                let body = json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": gen_tokens,
                    "temperature": 0.0,
                    "stream": false,
                    "chat_template_kwargs": {"enable_thinking": false}
                });
                let body_bytes = Bytes::from(serde_json::to_vec(&body)?);
                let t0 = Instant::now();
                let resp = be
                    .forward_request(ForwardRequest {
                        method: "POST".to_string(),
                        path: "/v1/chat/completions".to_string(),
                        query: String::new(),
                        headers: vec![("content-type".to_string(), "application/json".to_string())],
                        body: body_bytes,
                    })
                    .await?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let data = match resp.body {
                    ForwardBody::Full(b) => b,
                    ForwardBody::Stream(_) => bail!("Unexpected streaming response in bench"),
                };
                if resp.status != 200 {
                    let _ = be.shutdown().await;
                    bail!(
                        "Bench request failed (HTTP {}): {}",
                        resp.status,
                        String::from_utf8_lossy(&data)
                    );
                }
                let parsed: Value = serde_json::from_slice(&data)?;
                let tm = parsed.get("timings").cloned().unwrap_or_else(|| json!({}));
                let row = json!({
                    "run": run + 1,
                    "wall_ms": (wall_ms * 10.0).round() / 10.0,
                    "prompt_n": tm.get("prompt_n").cloned().unwrap_or(Value::Null),
                    "prompt_per_second": tm.get("prompt_per_second").cloned().unwrap_or(Value::Null),
                    "predicted_n": tm.get("predicted_n").cloned().unwrap_or(Value::Null),
                    "predicted_per_second": tm.get("predicted_per_second").cloned().unwrap_or(Value::Null),
                    "draft_n": tm.get("draft_n").cloned().unwrap_or(Value::Null),
                    "draft_n_accepted": tm.get("draft_n_accepted").cloned().unwrap_or(Value::Null),
                });
                results.push(row);
            }

            let _ = be.shutdown().await;

            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "model": model_id,
                        "backend_mode": bsnap.backend_mode,
                        "load_ms": (load_ms * 10.0).round() / 10.0,
                        "mmproj": { "loaded": bsnap.mmproj_loaded, "lazy": bsnap.mmproj_lazy },
                        "eom_guard": { "enabled": bsnap.eom_guard_enabled },
                        "runs": results,
                    }))?
                );
            } else {
                println!(
                    "model={} backend={} load={:.1}ms mmproj_loaded={} mmproj_lazy={} eom_guard={}",
                    model_id,
                    bsnap.backend_mode,
                    load_ms,
                    bsnap.mmproj_loaded,
                    bsnap.mmproj_lazy,
                    bsnap.eom_guard_enabled
                );
                println!(
                    "{:<4} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}",
                    "RUN", "PP_TOK", "PP_T/S", "TG_TOK", "TG_T/S", "DRAFT_ACC", "WALL_MS"
                );
                for r in &results {
                    let pp_n = r["prompt_n"].as_u64().map(|v| v.to_string()).unwrap_or("-".into());
                    let pp_s = r["prompt_per_second"].as_f64().map(|v| format!("{v:.1}")).unwrap_or("-".into());
                    let tg_n = r["predicted_n"].as_u64().map(|v| v.to_string()).unwrap_or("-".into());
                    let tg_s = r["predicted_per_second"].as_f64().map(|v| format!("{v:.1}")).unwrap_or("-".into());
                    let da = match (r["draft_n_accepted"].as_u64(), r["draft_n"].as_u64()) {
                        (Some(a), Some(d)) if d > 0 => format!("{a}/{d}"),
                        _ => "-".into(),
                    };
                    let wm = r["wall_ms"].as_f64().map(|v| format!("{v:.1}")).unwrap_or("-".into());
                    println!(
                        "{:<4} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}",
                        r["run"], pp_n, pp_s, tg_n, tg_s, da, wm
                    );
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_multi_host_and_dedup() {
        let mut w = Vec::new();
        let addrs = resolve_bind_addrs("[::1], 127.0.0.1, 127.0.0.1", 8080, &mut w).unwrap();
        assert_eq!(
            addrs,
            vec![
                "[::1]:8080".parse::<SocketAddr>().unwrap(),
                "127.0.0.1:8080".parse::<SocketAddr>().unwrap(),
            ]
        );
        assert!(w.is_empty());

        let lh = resolve_bind_addrs("localhost", 8080, &mut w).unwrap();
        assert_eq!(
            lh,
            vec![
                "127.0.0.1:8080".parse::<SocketAddr>().unwrap(),
                "[::1]:8080".parse::<SocketAddr>().unwrap(),
            ]
        );

        assert!(resolve_bind_addrs("127.0.0.1,not-an-ip", 8080, &mut w).is_err());
        assert!(resolve_bind_addrs("  ,  ", 8080, &mut w).is_err());
    }
}
