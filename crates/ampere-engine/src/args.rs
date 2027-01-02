use ampere_core::config::{AmpereConfig, ModelConfig};
use ampere_core::media::detect_ffmpeg_dir;
use std::path::Path;

pub struct BuiltArgs {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub video_flag: &'static str,
    pub lora_note: String,
}

pub fn build_llama_args(
    cfg: &AmpereConfig,
    root: &Path,
    m: &ModelConfig,
    model_path: &Path,
    host: &str,
    port: u16,
    include_server_bind: bool,
) -> BuiltArgs {
    let env = vec![
        ("SPEC_TREE_N".to_string(), m.spec_tree_n.to_string()),
        ("SPEC_TREE_GROW".to_string(), m.spec_tree_grow.clone()),
        ("GGML_CUDA_U4_PREFETCH".to_string(), m.u4_prefetch.to_string()),
        ("AMPERE_PREFILL_BITS".to_string(), m.prefill_bits.to_string()),
        ("AMPERE_PREFILL_MIN_N".to_string(), m.prefill_min_n.to_string()),
        ("AMPERE_IQ3_PREFILL_BITS".to_string(), m.prefill_bits.to_string()),
        ("AMPERE_IQ3_PREFILL_MIN_N".to_string(), m.prefill_min_n.to_string()),
        ("AMPERE_SPARSE_PREFILL".to_string(), m.sparse_prefill.to_string()),
        (
            "AMPERE_LAZY_MMPROJ".to_string(),
            if m.lazy_mmproj { "1" } else { "0" }.to_string(),
        ),
        (
            "AMPERE_GLIMMER_EOM_GUARD".to_string(),
            if m.eom_guard { "1" } else { "0" }.to_string(),
        ),
        (
            "AMPERE_THINKING_LOOP_TOKENS".to_string(),
            m.thinking_loop_tokens.to_string(),
        ),
        (
            "AMPERE_THINKING_MAX_CODEBLOCKS".to_string(),
            m.thinking_max_codeblocks.to_string(),
        ),
    ];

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
    ];

    if include_server_bind {
        args.extend([
            "--host".into(),
            host.to_string(),
            "--port".into(),
            port.to_string(),
        ]);
    }

    if let Some(mp) = m.min_p {
        args.extend(["--min-p".into(), mp.to_string()]);
    }
    if let Some(pp) = m.presence_penalty {
        args.extend(["--presence-penalty".into(), pp.to_string()]);
    }
    if let Some(dp) = m.resolve_opt_path(root, &m.draft_file) {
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
    if let Some(mp) = m.resolve_opt_path(root, &m.mmproj_file) {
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
                    .or(cfg.video_ffmpeg_dir.as_deref());
                if let Some(ffdir) = detect_ffmpeg_dir(ff_cfg) {
                    args.extend(["--video-ffmpeg-dir".into(), ffdir]);
                    video_flag = "on";
                }
            }
            if let Some(media_p) = m.media_path.as_deref().or(cfg.media_path.as_deref()) {
                args.extend(["--media-path".into(), media_p.to_string()]);
            }
            if m.media_allow_private_urls
                .or(cfg.media_allow_private_urls)
                .unwrap_or(false)
            {
                args.push("--media-allow-private-urls".into());
            }
        }
    }

    let mut lora_note = String::new();
    if let Some(lp) = m.resolve_opt_path(root, &m.lora_file) {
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

    BuiltArgs {
        args,
        env,
        video_flag,
        lora_note,
    }
}
