use anyhow::Result;
use async_trait::async_trait;
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub value: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl ModelStatus {
    pub fn unloaded() -> Self {
        Self {
            value: "unloaded".to_string(),
            error: None,
        }
    }
    pub fn loading() -> Self {
        Self {
            value: "loading".to_string(),
            error: None,
        }
    }
    pub fn loaded() -> Self {
        Self {
            value: "loaded".to_string(),
            error: None,
        }
    }
    pub fn failed(err: impl Into<String>) -> Self {
        Self {
            value: "failed".to_string(),
            error: Some(err.into()),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct DraftStats {
    pub accepted: Option<u64>,
    pub offered: Option<u64>,
    pub draft_len: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct BackendSnapshot {
    pub ready: bool,
    pub loading: bool,
    pub load_percent: Option<u8>,
    pub current_model_id: String,
    pub model_status: HashMap<String, ModelStatus>,
    pub props_cache: Value,
    pub last_slots: Vec<Value>,
    pub last_draft_stats: DraftStats,
}

#[async_trait]
pub trait EngineBackend: Send + Sync {
    async fn load_model(&self, model_id: &str) -> Result<()>;
    async fn unload_model(&self) -> Result<()>;
    fn backend_base_url(&self) -> String;
    fn snapshot(&self) -> BackendSnapshot;
    fn is_attached(&self) -> bool;
    fn set_draft_stats(&self, offered: u64, accepted: u64);
    async fn shutdown(&self) -> Result<()>;
}
