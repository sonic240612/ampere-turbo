use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use futures_util::stream::Stream;
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::pin::Pin;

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
    pub backend_mode: String,
    pub mmproj_loaded: bool,
    pub mmproj_lazy: bool,
    pub eom_guard_enabled: bool,
    pub eom_guard_triggers: u64,
    pub thinking_loop_tokens: u32,
    pub thinking_max_codeblocks: u32,
    pub thinking_loop_triggers: u64,
    pub thinking_codeblock_triggers: u64,
}

pub struct ForwardRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
}

pub enum ForwardBody {
    Full(Bytes),
    Stream(Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>>),
}

pub struct ForwardResponse {
    pub status: u16,
    pub content_type: String,
    pub body: ForwardBody,
}

#[async_trait]
pub trait EngineBackend: Send + Sync {
    async fn load_model(&self, model_id: &str) -> Result<()>;
    async fn unload_model(&self) -> Result<()>;
    fn backend_base_url(&self) -> String;
    fn backend_mode(&self) -> &str;
    fn snapshot(&self) -> BackendSnapshot;
    fn is_attached(&self) -> bool;
    fn set_draft_stats(&self, offered: u64, accepted: u64);
    async fn forward_request(&self, req: ForwardRequest) -> Result<ForwardResponse>;
    async fn ensure_mmproj(&self) -> Result<()> {
        Ok(())
    }
    async fn unload_mmproj(&self) -> Result<()> {
        Ok(())
    }
    async fn shutdown(&self) -> Result<()>;
}
