use ampere_core::config::AmpereConfig;
use ampere_core::gguf::inspect_gguf_header;
use ampere_core::logs::LogRing;
use ampere_core::media::detect_ffmpeg_dir;
use ampere_core::monitor::{fmt_bytes, RequestMonitor};
use ampere_core::MONITOR_CAPACITY;
use ampere_engine::backend::EngineBackend;
use ampere_engine::hardware::HardwareSampler;
use ampere_engine::llama_proc::LlamaServerBackend;
use ampere_server::routes::build_router;
use ampere_server::state::AppState;
use anyhow::Result;
use chrono::Local;
use clap::{Parser, Subcommand};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Notify;

#[derive(Parser)]
#[command(name = "ampere-turbo", version, about = "Ampere Turbo v2 Rust server and CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the dashboard and OpenAI/Anthropic reverse-proxy server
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
        #[arg(long)]
        totals_file: Option<PathBuf>,
    },
    /// Verify GPU/NVML, llama-server binary, FFmpeg, model GGUF headers, and port availability
    Doctor {
        #[arg(long, default_value = "ampere_config.json")]
        config: PathBuf,
    },
    /// Print configured models and their parsed GGUF header metadata
    Models {
        #[arg(long, default_value = "ampere_config.json")]
        config: PathBuf,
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
            let backend = LlamaServerBackend::new(
                cfg.clone(),
                root.clone(),
                "127.0.0.1".to_string(),
                be_port,
                attach.clone(),
                Arc::clone(&logs),
                Arc::clone(&state_notify),
            );
            let state = AppState::new(
                cfg.clone(),
                root,
                totals_path,
                backend.clone(),
                hw,
                Arc::clone(&logs),
                monitor,
                state_notify,
            );

            let addr: SocketAddr = format!("{bind_host}:{bind_port}").parse()?;
            let listener = tokio::net::TcpListener::bind(addr).await?;
            let app = build_router(Arc::clone(&state));

            logs.write_raw(&format!(
                "=== Ampere Turbo v2 Dashboard started {} (pid={}) ===",
                Local::now().format("%Y-%m-%d %H:%M:%S"),
                std::process::id()
            ));
            logs.add(
                "srv",
                &format!("Ampere Turbo v2 listening on http://{addr}"),
                None,
            );

            let init_model = cfg.initial_model_id();
            if !lazy && attach.is_none() && !init_model.is_empty() {
                let b = Arc::clone(&backend);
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

            let state_sig = Arc::clone(&state);
            let logs_sig = Arc::clone(&logs);
            let shutdown = async move {
                let _ = tokio::signal::ctrl_c().await;
                logs_sig.add("srv", "Received Ctrl+C, shutting down...", None);
                state_sig.shutdown().await;
            };

            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .with_graceful_shutdown(shutdown)
            .await?;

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
                            "model '{}': OK arch={} ctx={} layers={} experts={} size={}",
                            m.id,
                            meta.architecture.as_deref().unwrap_or("?"),
                            meta.context_length.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
                            meta.block_count.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
                            meta.expert_count.map(|v| v.to_string()).unwrap_or_else(|| "dense".into()),
                            fmt_bytes(meta.file_bytes)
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

            let addr_s = format!("{}:{}", cfg.host, cfg.port);
            match TcpListener::bind(&addr_s) {
                Ok(_) => println!("port: {addr_s} is free"),
                Err(e) => println!("warn: port {addr_s} busy or unavailable ({e})"),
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
                "{:<38} {:<13} {:>9} {:>8} {:<6} {:<5} {:<5}",
                "ID", "ARCH", "SIZE", "CTX", "KV", "PREF", "LORA"
            );
            for m in &cfg.models {
                let mp = m.resolve_model_path(&root);
                let (arch, size) = if mp.exists() {
                    let meta = inspect_gguf_header(&mp).ok();
                    let sz = mp.metadata().map(|md| fmt_bytes(md.len())).unwrap_or_else(|_| "-".into());
                    (
                        meta.and_then(|x| x.architecture).unwrap_or_else(|| "?".into()),
                        sz,
                    )
                } else {
                    ("missing".into(), "-".into())
                };
                let lora = if m.resolve_opt_path(&root, &m.lora_file).is_some_and(|p| p.exists()) {
                    "yes"
                } else {
                    "no"
                };
                println!(
                    "{:<38} {:<13} {:>9} {:>8} {:<6} W4A{:<2} {:<5}",
                    m.id, arch, size, m.context, m.kv, m.prefill_bits, lora
                );
            }
            Ok(())
        }
    }
}
