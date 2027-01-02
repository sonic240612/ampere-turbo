use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmpereConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default)]
    pub backend_port: Option<u16>,
    #[serde(default)]
    pub llama_bin: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub video_ffmpeg_dir: Option<String>,
    #[serde(default)]
    pub media_path: Option<String>,
    #[serde(default)]
    pub media_allow_private_urls: Option<bool>,
    #[serde(default)]
    pub models: Vec<ModelConfig>,
}

impl Default for AmpereConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            backend_port: None,
            llama_bin: None,
            backend: None,
            default_model: None,
            video_ffmpeg_dir: None,
            media_path: None,
            media_allow_private_urls: None,
            models: Vec::new(),
        }
    }
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    8080
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub id: String,
    pub model_file: String,
    #[serde(default)]
    pub draft_file: Option<String>,
    #[serde(default)]
    pub mmproj_file: Option<String>,
    #[serde(default)]
    pub lora_file: Option<String>,
    #[serde(default = "default_context")]
    pub context: u64,
    #[serde(default = "default_kv")]
    pub kv: String,
    #[serde(default = "default_batch")]
    pub batch: u32,
    #[serde(default = "default_ubatch")]
    pub ubatch: u32,
    #[serde(default = "default_auto")]
    pub reasoning_budget: Value,
    #[serde(default)]
    pub reasoning_budget_message: Option<String>,
    #[serde(default = "default_auto")]
    pub answer_room: Value,
    #[serde(default = "default_true")]
    pub fit_max_tokens: bool,
    #[serde(default = "default_image_max_tokens")]
    pub image_max_tokens: u64,
    #[serde(default = "default_true")]
    pub video: bool,
    #[serde(default = "default_video_fps")]
    pub video_fps: f64,
    #[serde(default = "default_video_max_tokens")]
    pub video_max_tokens: u64,
    #[serde(default)]
    pub video_timestamp_interval: Option<f64>,
    #[serde(default)]
    pub video_ffmpeg_dir: Option<String>,
    #[serde(default)]
    pub media_path: Option<String>,
    #[serde(default)]
    pub media_allow_private_urls: Option<bool>,
    #[serde(default = "default_prefill_bits")]
    pub prefill_bits: u32,
    #[serde(default = "default_prefill_min_n")]
    pub prefill_min_n: u32,
    #[serde(default)]
    pub sparse_prefill: u32,
    #[serde(default)]
    pub prefill_variants: bool,
    #[serde(default = "default_sparse_prefill_variant")]
    pub sparse_prefill_variant: u32,
    #[serde(skip)]
    pub variant_of: Option<String>,
    #[serde(default = "default_spec_tree_n")]
    pub spec_tree_n: u32,
    #[serde(default = "default_spec_tree_grow")]
    pub spec_tree_grow: String,
    #[serde(default = "default_u4_prefetch")]
    pub u4_prefetch: u32,
    #[serde(default = "default_temp")]
    pub temp: f64,
    #[serde(default = "default_top_p")]
    pub top_p: f64,
    #[serde(default = "default_top_k")]
    pub top_k: i32,
    #[serde(default)]
    pub min_p: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    // Forward-compatible fields for Phase 2 / Qwen4
    #[serde(default = "default_true")]
    pub lazy_mmproj: bool,
    #[serde(default = "default_true")]
    pub eom_guard: bool,
    #[serde(default = "default_thinking_loop_tokens")]
    pub thinking_loop_tokens: u32,
    #[serde(default = "default_thinking_max_codeblocks")]
    pub thinking_max_codeblocks: u32,
    #[serde(default)]
    pub n_gpu_layers: Option<i32>,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

fn default_context() -> u64 {
    262_144
}
fn default_kv() -> String {
    "q8_0".to_string()
}
fn default_batch() -> u32 {
    2048
}
fn default_ubatch() -> u32 {
    1024
}
fn default_auto() -> Value {
    Value::String("auto".to_string())
}
fn default_true() -> bool {
    true
}
fn default_image_max_tokens() -> u64 {
    4096
}
fn default_video_fps() -> f64 {
    2.0
}
fn default_video_max_tokens() -> u64 {
    8192
}
fn default_prefill_bits() -> u32 {
    4
}
fn default_prefill_min_n() -> u32 {
    64
}
fn default_sparse_prefill_variant() -> u32 {
    64
}
fn default_spec_tree_n() -> u32 {
    32
}
fn default_spec_tree_grow() -> String {
    "0.01,0.25,0.5".to_string()
}
fn default_u4_prefetch() -> u32 {
    2048
}
fn default_temp() -> f64 {
    1.0
}
fn default_top_p() -> f64 {
    0.95
}
fn default_top_k() -> i32 {
    64
}
fn default_thinking_loop_tokens() -> u32 {
    256
}
fn default_thinking_max_codeblocks() -> u32 {
    8
}

impl AmpereConfig {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file: {}", path.display()))?;
        let mut cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse config JSON: {}", path.display()))?;
        cfg.expand_prefill_variants();
        Ok(cfg)
    }

    pub fn expand_prefill_variants(&mut self) {
        let mut existing_ids: std::collections::HashSet<String> =
            self.models.iter().map(|m| m.id.clone()).collect();
        let orig = std::mem::take(&mut self.models);
        let mut expanded = Vec::with_capacity(orig.len() * 2);
        for base in orig {
            let expand = base.prefill_variants;
            let base_id = base.id.clone();
            let alt_bits = if base.prefill_bits == 4 { 8 } else { 4 };
            let alt_tag = format!("w4a{alt_bits}");
            let sp = if base.sparse_prefill_variant > 0 {
                base.sparse_prefill_variant
            } else {
                64
            };
            let sp_tag = format!("sp{sp}");
            let base_clone = base.clone();
            expanded.push(base);
            if expand {
                let specs = [
                    (format!("{base_id}-{alt_tag}"), alt_bits, 0u32),
                    (format!("{base_id}-{sp_tag}"), base_clone.prefill_bits, sp),
                    (format!("{base_id}-{alt_tag}-{sp_tag}"), alt_bits, sp),
                ];
                for (vid, bits, sparse_pf) in specs {
                    if existing_ids.insert(vid.clone()) {
                        let mut v = base_clone.clone();
                        v.id = vid;
                        v.prefill_bits = bits;
                        v.sparse_prefill = sparse_pf;
                        v.prefill_variants = false;
                        v.variant_of = Some(base_id.clone());
                        expanded.push(v);
                    }
                }
            }
        }
        self.models = expanded;
    }

    pub fn effective_backend_port(&self, frontend_port: u16) -> u16 {
        self.backend_port.unwrap_or(frontend_port.saturating_add(1))
    }

    pub fn initial_model_id(&self) -> String {
        if let Some(ref d) = self.default_model {
            if !d.is_empty() {
                return d.clone();
            }
        }
        self.models
            .first()
            .map(|m| m.id.clone())
            .unwrap_or_default()
    }

    pub fn find_model(&self, id: &str) -> Option<&ModelConfig> {
        self.models.iter().find(|m| m.id == id)
    }

    pub fn resolve_path(root: &Path, raw: &str) -> PathBuf {
        let p = PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            root.join(p)
        }
    }

    pub fn resolve_llama_bin(&self, root: &Path) -> PathBuf {
        let raw = self
            .llama_bin
            .as_deref()
            .unwrap_or("llama.cpp/build-z7/bin/llama-server.exe");
        let p = Self::resolve_path(root, raw);
        if p.exists() {
            return p;
        }
        for cand in [
            "llama.cpp/build-z7/bin/llama-server.exe",
            "llama.cpp/build/bin/Release/llama-server.exe",
            "llama.cpp/build/bin/llama-server.exe",
        ] {
            let c = root.join(cand);
            if c.exists() {
                return c;
            }
        }
        p
    }

    pub fn resolve_bridge_dll(&self, root: &Path) -> PathBuf {
        let llama_bin = self.resolve_llama_bin(root);
        if let Some(dir) = llama_bin.parent() {
            let sibling = dir.join("ampere-bridge.dll");
            if sibling.exists() {
                return sibling;
            }
        }
        for cand in [
            "llama.cpp/build-z7/bin/ampere-bridge.dll",
            "llama.cpp/build/bin/Release/ampere-bridge.dll",
            "llama.cpp/build/bin/ampere-bridge.dll",
        ] {
            let c = root.join(cand);
            if c.exists() {
                return c;
            }
        }
        root.join("llama.cpp/build-z7/bin/ampere-bridge.dll")
    }
}

impl ModelConfig {
    pub fn resolve_model_path(&self, root: &Path) -> PathBuf {
        AmpereConfig::resolve_path(root, &self.model_file)
    }

    pub fn resolve_opt_path(&self, root: &Path, raw: &Option<String>) -> Option<PathBuf> {
        raw.as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| AmpereConfig::resolve_path(root, s))
    }

    pub fn reasoning_budget_cli(&self) -> i64 {
        match &self.reasoning_budget {
            Value::Null => -1,
            Value::String(s) if s.is_empty() || s.eq_ignore_ascii_case("auto") => -1,
            Value::String(s) => s.trim().parse::<i64>().unwrap_or(-1),
            Value::Number(n) => n.as_i64().unwrap_or(-1),
            _ => -1,
        }
    }

    pub fn reasoning_budget_message_or_default(&self) -> &str {
        self.reasoning_budget_message
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("I have enough information; answer now.")
    }

    pub fn same_physical_model(&self, other: &ModelConfig, root: &Path) -> bool {
        self.resolve_model_path(root) == other.resolve_model_path(root)
            && self.resolve_opt_path(root, &self.draft_file)
                == other.resolve_opt_path(root, &other.draft_file)
            && self.resolve_opt_path(root, &self.mmproj_file)
                == other.resolve_opt_path(root, &other.mmproj_file)
            && self.resolve_opt_path(root, &self.lora_file)
                == other.resolve_opt_path(root, &other.lora_file)
            && self.context == other.context
            && self.kv == other.kv
            && self.batch == other.batch
            && self.ubatch == other.ubatch
            && self.image_max_tokens == other.image_max_tokens
            && self.video == other.video
            && self.lazy_mmproj == other.lazy_mmproj
            && self.spec_tree_n == other.spec_tree_n
            && self.spec_tree_grow == other.spec_tree_grow
            && self.u4_prefetch == other.u4_prefetch
            && self.eom_guard == other.eom_guard
            && self.thinking_loop_tokens == other.thinking_loop_tokens
            && self.thinking_max_codeblocks == other.thinking_max_codeblocks
            && self.n_gpu_layers == other.n_gpu_layers
            && self.extra_args == other.extra_args
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_config_defaults_thinking_guards() {
        let m: ModelConfig = serde_json::from_value(serde_json::json!({
            "id": "test",
            "model_file": "test.gguf"
        }))
        .unwrap();
        assert_eq!(m.thinking_loop_tokens, 256);
        assert_eq!(m.thinking_max_codeblocks, 8);
        assert_eq!(m.sparse_prefill, 0);
        assert!(!m.prefill_variants);
        assert_eq!(m.sparse_prefill_variant, 64);
    }

    #[test]
    fn expand_prefill_variants_and_same_physical_model() {
        let mut cfg: AmpereConfig = serde_json::from_value(serde_json::json!({
            "models": [
                {
                    "id": "muse-glimmer-1.5-int4",
                    "model_file": "models/int4.gguf",
                    "prefill_bits": 8,
                    "prefill_variants": true
                },
                {
                    "id": "other-q8",
                    "model_file": "models/other.gguf",
                    "prefill_bits": 8
                }
            ]
        }))
        .unwrap();
        cfg.expand_prefill_variants();
        let ids: Vec<(&str, u32, u32, Option<&str>)> = cfg
            .models
            .iter()
            .map(|m| (m.id.as_str(), m.prefill_bits, m.sparse_prefill, m.variant_of.as_deref()))
            .collect();
        assert_eq!(
            ids,
            vec![
                ("muse-glimmer-1.5-int4", 8, 0, None),
                ("muse-glimmer-1.5-int4-w4a4", 4, 0, Some("muse-glimmer-1.5-int4")),
                ("muse-glimmer-1.5-int4-sp64", 8, 64, Some("muse-glimmer-1.5-int4")),
                ("muse-glimmer-1.5-int4-w4a4-sp64", 4, 64, Some("muse-glimmer-1.5-int4")),
                ("other-q8", 8, 0, None),
            ]
        );
        let root = Path::new(".");
        for i in 1..4 {
            assert!(cfg.models[0].same_physical_model(&cfg.models[i], root));
        }
        assert!(!cfg.models[0].same_physical_model(&cfg.models[4], root));
    }
}
