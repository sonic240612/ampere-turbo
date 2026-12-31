use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Totals {
    #[serde(default = "now_unix")]
    pub since: i64,
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub prompt: u64,
    #[serde(default)]
    pub reused: u64,
    #[serde(default)]
    pub written: u64,
    #[serde(default)]
    pub prompt_ms: f64,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default)]
    pub cost_usd: f64,
    #[serde(default)]
    pub cost_input_per_million: f64,
    #[serde(default)]
    pub cost_output_per_million: f64,
    #[serde(default)]
    pub cost_cache_write_per_million: f64,
    #[serde(default)]
    pub cost_cache_hit_per_million: f64,
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

impl Default for Totals {
    fn default() -> Self {
        Self {
            since: now_unix(),
            requests: 0,
            prompt: 0,
            reused: 0,
            written: 0,
            prompt_ms: 0.0,
            decode_ms: 0.0,
            cost_usd: 0.0,
            cost_input_per_million: 0.0,
            cost_output_per_million: 0.0,
            cost_cache_write_per_million: 0.0,
            cost_cache_hit_per_million: 0.0,
        }
    }
}

impl Totals {
    pub fn load(path: &Path) -> Self {
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(t) = serde_json::from_str::<Self>(&raw) {
                return t;
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) {
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, json);
        }
    }

    pub fn recalc_cost(&mut self) {
        let ci = self.cost_input_per_million;
        let co = self.cost_output_per_million;
        let ch = if self.cost_cache_hit_per_million != 0.0 {
            self.cost_cache_hit_per_million
        } else {
            ci
        };
        let new_p = self.prompt.saturating_sub(self.reused) as f64;
        let reused = self.reused as f64;
        let written = self.written as f64;
        let raw = (new_p * ci + reused * ch + written * co) / 1_000_000.0;
        self.cost_usd = (raw * 1_000_000.0).round() / 1_000_000.0;
    }

    pub fn update_pricing(&mut self, body: &Value) {
        if let Some(m) = body.as_object() {
            if let Some(v) = m.get("cost_input_per_million").and_then(|x| x.as_f64()) {
                self.cost_input_per_million = v;
            }
            if let Some(v) = m.get("cost_output_per_million").and_then(|x| x.as_f64()) {
                self.cost_output_per_million = v;
            }
            if let Some(v) = m.get("cost_cache_write_per_million").and_then(|x| x.as_f64()) {
                self.cost_cache_write_per_million = v;
            }
            if let Some(v) = m.get("cost_cache_hit_per_million").and_then(|x| x.as_f64()) {
                self.cost_cache_hit_per_million = v;
            }
            if m.get("reset").and_then(|x| x.as_bool()).unwrap_or(false) {
                self.since = now_unix();
                self.requests = 0;
                self.prompt = 0;
                self.reused = 0;
                self.written = 0;
                self.prompt_ms = 0.0;
                self.decode_ms = 0.0;
            }
        }
        self.recalc_cost();
    }
}
