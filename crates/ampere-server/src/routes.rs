use crate::assets::serve_asset;
use crate::state::AppState;
use ampere_core::media::normalize_video_requests;
use ampere_core::reasoning::apply_dynamic_reasoning_budget;
use ampere_engine::backend::{ForwardBody, ForwardRequest};
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tower_http::cors::{Any, CorsLayer};

/// Maximum HTTP request body accepted by the server (256 MiB).
/// Allows large 256K-token prompts, tool histories, and base64 image/video payloads
/// without tripping axum's default 2 MiB body buffer limit (HTTP 413).
pub const MAX_REQUEST_BODY_BYTES: usize = 256 * 1024 * 1024;

pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS, Method::DELETE])
        .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE]);

    Router::new()
        .route("/", get(index_handler))
        .route("/index.html", get(index_handler))
        .route("/api-monitor", get(index_handler))
        .route("/api-monitor/", get(index_handler))
        .route("/web/*path", get(web_asset_handler))
        .route("/fonts/*path", get(fonts_asset_handler))
        .route("/health", get(health_handler))
        .route("/api/health", get(health_handler))
        .route("/api/state/stream", get(state_stream_handler))
        .route("/api/logs/stream", get(logs_stream_handler))
        .route("/api/logs", get(logs_handler))
        .route("/api/monitor", get(monitor_handler))
        .route("/api/monitor/clear", post(monitor_clear_handler))
        .route("/api/pricing", post(pricing_handler))
        .route("/api/mmproj/status", get(mmproj_status_handler))
        .route("/api/mmproj/load", post(mmproj_load_handler))
        .route("/api/mmproj/unload", post(mmproj_unload_handler))
        .route("/v1/models", get(models_list_handler))
        .route("/models", get(models_list_handler))
        .route("/v1/models/*id", get(model_get_handler))
        .route("/models/*id", get(model_get_handler))
        .route("/metrics", get(metrics_handler))
        .route("/slots", get(slots_handler))
        .route("/props", get(props_handler))
        .route("/v1/status", get(status_handler))
        .route("/v1/load", post(load_handler))
        .route("/v1/unload", post(unload_handler))
        .route("/sleep", post(sleep_handler))
        .route("/wake", post(wake_handler))
        .fallback(proxy_fallback_handler)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .layer(cors)
        .with_state(state)
}

async fn index_handler() -> Response {
    serve_asset("index.html")
}

async fn web_asset_handler(Path(path): Path<String>) -> Response {
    serve_asset(&path)
}

async fn fonts_asset_handler(Path(path): Path<String>) -> Response {
    serve_asset(&format!("fonts/{path}"))
}

async fn health_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let bsnap = st.backend.snapshot();
    let status = if bsnap.ready {
        "ok"
    } else if bsnap.loading {
        "loading"
    } else {
        "idle"
    };
    Json(json!({
        "status": status,
        "service": "ampere-turbo",
        "model": bsnap.current_model_id,
        "loaded": bsnap.ready,
        "loading": bsnap.loading,
        "percent": bsnap.load_percent,
        "api_key": false,
    }))
}

async fn models_list_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let models = st.models_list();
    Json(json!({
        "object": "list",
        "data": models,
        "models": models,
    }))
}

async fn model_get_handler(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let mid = id.trim_matches('/');
    let found = st
        .models_list()
        .into_iter()
        .find(|m| m.get("id").and_then(|v| v.as_str()) == Some(mid));
    match found {
        Some(row) => (StatusCode::OK, Json(row)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": { "message": format!("Model '{mid}' not found") } })),
        )
            .into_response(),
    }
}

async fn metrics_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(st.state_snapshot())
}

async fn slots_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let snap = st.state_snapshot();
    Json(snap.get("slots").cloned().unwrap_or_else(|| json!([])))
}

async fn props_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(st.props_payload())
}

async fn status_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let bsnap = st.backend.snapshot();
    let snap = st.state_snapshot();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let cur_cfg = st.cfg.find_model(&bsnap.current_model_id);
    Json(json!({
        "service": "ampere-turbo",
        "backend_mode": bsnap.backend_mode,
        "model": bsnap.current_model_id,
        "loaded": bsnap.ready,
        "loading": bsnap.loading,
        "prefill_bits": cur_cfg.map(|m| m.prefill_bits),
        "sparse_prefill": cur_cfg.map(|m| m.sparse_prefill),
        "mmproj": { "loaded": bsnap.mmproj_loaded, "lazy": bsnap.mmproj_lazy },
        "eom_guard": { "enabled": bsnap.eom_guard_enabled, "triggers": bsnap.eom_guard_triggers },
        "thinking_guard": {
            "loop_tokens": bsnap.thinking_loop_tokens,
            "max_codeblocks": bsnap.thinking_max_codeblocks,
            "loop_triggers": bsnap.thinking_loop_triggers,
            "codeblock_triggers": bsnap.thinking_codeblock_triggers,
        },
        "started": st.started_at,
        "uptime_s": now.saturating_sub(st.started_at),
        "live": snap.get("live").cloned().unwrap_or_else(|| json!({})),
    }))
}

async fn mmproj_status_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let bsnap = st.backend.snapshot();
    Json(json!({
        "loaded": bsnap.mmproj_loaded,
        "lazy": bsnap.mmproj_lazy,
        "backend_mode": bsnap.backend_mode,
    }))
}

async fn mmproj_load_handler(State(st): State<Arc<AppState>>) -> Response {
    match st.backend.ensure_mmproj().await {
        Ok(()) => {
            let bsnap = st.backend.snapshot();
            (
                StatusCode::OK,
                Json(json!({ "loaded": bsnap.mmproj_loaded, "lazy": bsnap.mmproj_lazy })),
            )
                .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "message": e.to_string() } })),
        )
            .into_response(),
    }
}

async fn mmproj_unload_handler(State(st): State<Arc<AppState>>) -> Response {
    match st.backend.unload_mmproj().await {
        Ok(()) => {
            let bsnap = st.backend.snapshot();
            (
                StatusCode::OK,
                Json(json!({ "loaded": bsnap.mmproj_loaded, "lazy": bsnap.mmproj_lazy })),
            )
                .into_response()
        }
        Err(e) => (
            StatusCode::CONFLICT,
            Json(json!({ "error": { "message": e.to_string() } })),
        )
            .into_response(),
    }
}

async fn logs_handler(
    State(st): State<Arc<AppState>>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let after = q.get("after").and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    let limit = q
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(300)
        .clamp(1, 500);
    let (lines, last) = st.logs.since(after, limit);
    Json(json!({ "lines": lines, "last": last }))
}

async fn monitor_handler(
    State(st): State<Arc<AppState>>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Some(id) = q.get("id") {
        return match st.monitor.get_record(id) {
            Some(rec) => (StatusCode::OK, Json(rec)).into_response(),
            None => (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": { "message": "Request not found" } })),
            )
                .into_response(),
        };
    }
    (StatusCode::OK, Json(st.monitor.list_payload())).into_response()
}

async fn monitor_clear_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let rem = st.monitor.clear();
    Json(json!({ "remaining": rem }))
}

async fn pricing_handler(State(st): State<Arc<AppState>>, body: Bytes) -> Json<Value> {
    let obj: Value = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body).unwrap_or_else(|_| json!({}))
    };
    Json(st.update_pricing(&obj))
}

async fn load_handler(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let obj: Value = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body).unwrap_or_else(|_| json!({}))
    };
    let mid = obj
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| st.backend.snapshot().current_model_id);
    st.asleep.store(false, Ordering::Relaxed);
    let backend = Arc::clone(&st.backend);
    let logs = Arc::clone(&st.logs);
    let mid_clone = mid.clone();
    tokio::spawn(async move {
        if let Err(e) = backend.load_model(&mid_clone).await {
            logs.add("srv", &format!("load_model({mid_clone}) failed: {e}"), Some("err"));
        }
    });
    (StatusCode::OK, Json(json!({ "status": "loading", "model": mid }))).into_response()
}

async fn unload_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let backend = Arc::clone(&st.backend);
    tokio::spawn(async move {
        let _ = backend.unload_model().await;
    });
    Json(json!({ "status": "unloaded" }))
}

async fn sleep_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    st.asleep.store(true, Ordering::Relaxed);
    let backend = Arc::clone(&st.backend);
    tokio::spawn(async move {
        let _ = backend.unload_model().await;
    });
    Json(json!({ "status": "asleep" }))
}

async fn wake_handler(State(st): State<Arc<AppState>>, body: Bytes) -> Json<Value> {
    let obj: Value = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body).unwrap_or_else(|_| json!({}))
    };
    let mid = obj
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| st.backend.snapshot().current_model_id);
    st.asleep.store(false, Ordering::Relaxed);
    let backend = Arc::clone(&st.backend);
    let logs = Arc::clone(&st.logs);
    let mid_clone = mid.clone();
    tokio::spawn(async move {
        if let Err(e) = backend.load_model(&mid_clone).await {
            logs.add("srv", &format!("wake({mid_clone}) failed: {e}"), Some("err"));
        }
    });
    Json(json!({ "status": "waking", "model": mid }))
}

async fn state_stream_handler(State(st): State<Arc<AppState>>) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(16);
    tokio::spawn(async move {
        loop {
            let snap = st.state_snapshot();
            let data = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
            if tx.send(Ok(Event::default().data(data))).await.is_err() {
                break;
            }
            tokio::select! {
                _ = st.state_notify.notified() => {}
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            }
        }
    });
    let mut resp = Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut().insert(
        header::HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}

async fn logs_stream_handler(
    State(st): State<Arc<AppState>>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let Ok(permit) = Arc::clone(&st.logs.clients).try_acquire_owned() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "Too many log streams" } })),
        )
            .into_response();
    };
    let mut after = q.get("after").and_then(|s| s.parse::<u64>().ok());
    let limit = q
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| if after.is_none() { 300 } else { 500 })
        .clamp(1, 500);
    let mut instance = q.get("instance").cloned();

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
    tokio::spawn(async move {
        let _permit = permit;
        let mut initial = true;
        let mut last_hb = Instant::now();
        loop {
            let snap = st.logs.snapshot(after, limit, instance.as_deref());
            if initial || !snap.lines.is_empty() || snap.reset {
                let data = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
                if tx
                    .send(Ok(Event::default().event("logs").data(data)))
                    .await
                    .is_err()
                {
                    break;
                }
                after = Some(snap.next);
                instance = Some(snap.instance_id);
                initial = false;
                last_hb = Instant::now();
            } else if last_hb.elapsed() >= Duration::from_secs(10) {
                if tx.send(Ok(Event::default().comment("heartbeat"))).await.is_err() {
                    break;
                }
                last_hb = Instant::now();
            }
            tokio::select! {
                _ = st.logs.notify.notified() => {}
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
            }
        }
    });

    let mut resp = Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx)).into_response();
    resp.headers_mut().insert(
        header::HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}

struct SseProxyStream<S> {
    inner: S,
    state: Arc<AppState>,
    rec_id: Option<String>,
    http_status: u16,
    buf: String,
    finished: bool,
}

impl<S> SseProxyStream<S> {
    fn finalize(&mut self, err: Option<&str>) {
        if self.finished {
            return;
        }
        self.finished = true;
        if let Some(ref rid) = self.rec_id {
            if let Some(fin) = self.state.monitor.finish(rid, self.http_status, err) {
                self.state.req_end(&fin);
            }
        }
    }
}

impl<S> Drop for SseProxyStream<S> {
    fn drop(&mut self) {
        self.finalize(None);
    }
}

impl<S> Stream for SseProxyStream<S>
where
    S: Stream<Item = Result<Bytes, std::io::Error>> + Unpin,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if let Some(ref rid) = self.rec_id.clone() {
                    self.buf.push_str(&String::from_utf8_lossy(&chunk));
                    while let Some(pos) = self.buf.find('\n') {
                        let line = self.buf[..pos].trim().to_string();
                        self.buf.drain(..=pos);
                        if let Some(d) = line.strip_prefix("data:") {
                            let d = d.trim();
                            if !d.is_empty() && d != "[DONE]" {
                                if let Ok(obj) = serde_json::from_str::<Value>(d) {
                                    let (ntok, _) = self.state.monitor.append_delta(rid, &obj);
                                    if ntok > 0 {
                                        self.state.req_token(rid, ntok);
                                    }
                                }
                            }
                        }
                    }
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(e))) => {
                self.finalize(Some(&e.to_string()));
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                self.finalize(None);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

async fn proxy_fallback_handler(
    State(st): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut bsnap = st.backend.snapshot();
    if !bsnap.ready {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "Ampere Turbo engine is not loaded yet" } })),
        )
            .into_response();
    }

    let path = uri.path();
    let is_inference = method == Method::POST
        && matches!(
            path,
            "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/chat/completions"
                | "/completion"
                | "/v1/messages"
        );

    let mut out_body = body.to_vec();
    let mut rec_id: Option<String> = None;

    if is_inference && !out_body.is_empty() {
        if let Ok(mut req_obj) = serde_json::from_slice::<Value>(&out_body) {
            if req_obj.is_object() {
                if let Some(req_model) = req_obj
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    if let (Some(cur_cfg), Some(req_cfg)) = (
                        st.cfg.find_model(&bsnap.current_model_id),
                        st.cfg.find_model(req_model),
                    ) {
                        if cur_cfg.same_physical_model(req_cfg, &st.root)
                            && req_cfg.variant_of.is_some()
                            && req_cfg.id != bsnap.current_model_id
                        {
                            if let Err(e) = st.backend.load_model(&req_cfg.id).await {
                                return (
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    Json(json!({ "error": { "message": format!("Variant switch failed: {e}") } })),
                                )
                                    .into_response();
                            }
                            bsnap = st.backend.snapshot();
                        }
                    }
                }
                let mut mutated = false;
                let is_loopback = addr.ip().is_loopback();
                match normalize_video_requests(&mut req_obj, is_loopback) {
                    Ok(changed) => {
                        if changed {
                            mutated = true;
                        }
                    }
                    Err(msg) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({ "error": { "message": msg } })),
                        )
                            .into_response();
                    }
                }
                let is_stream = req_obj
                    .get("stream")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if is_stream
                    && path.contains("chat/completions")
                    && req_obj.get("stream_options").is_none()
                {
                    if let Some(m) = req_obj.as_object_mut() {
                        m.insert("stream_options".into(), json!({ "include_usage": true }));
                        mutated = true;
                    }
                }
                if path.contains("chat/completions") {
                    if let Some(mcfg) = st.cfg.find_model(&bsnap.current_model_id) {
                        let (changed, log_msg) = apply_dynamic_reasoning_budget(mcfg, &mut req_obj);
                        if changed {
                            mutated = true;
                        }
                        if let Some(msg) = log_msg {
                            st.logs.add("srv", &msg, None);
                        }
                    }
                }
                if mutated {
                    if let Ok(buf) = serde_json::to_vec(&req_obj) {
                        out_body = buf;
                    }
                }
                let rid = st.monitor.begin(path, &req_obj, &bsnap.current_model_id);
                let max_toks = req_obj
                    .get("max_tokens")
                    .or_else(|| req_obj.get("max_completion_tokens"))
                    .and_then(|v| v.as_u64());
                let model_name = req_obj
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&bsnap.current_model_id);
                st.req_start(&rid, path, model_name, max_toks);
                rec_id = Some(rid);
            }
        }
    }

    let mut fwd_headers: Vec<(String, String)> = Vec::new();
    for (k, v) in &headers {
        let lk = k.as_str().to_lowercase();
        if matches!(
            lk.as_str(),
            "host" | "connection" | "content-length" | "transfer-encoding" | "accept-encoding"
        ) {
            continue;
        }
        if let Ok(vs) = v.to_str() {
            fwd_headers.push((k.as_str().to_string(), vs.to_string()));
        }
    }
    if !out_body.is_empty() && !headers.contains_key(header::CONTENT_TYPE) {
        fwd_headers.push(("content-type".to_string(), "application/json".to_string()));
    }

    let fwd_req = ForwardRequest {
        method: method.as_str().to_string(),
        path: path.to_string(),
        query: uri.query().unwrap_or("").to_string(),
        headers: fwd_headers,
        body: Bytes::from(out_body),
    };

    let resp = match st.backend.forward_request(fwd_req).await {
        Ok(r) => r,
        Err(e) => {
            if let Some(ref rid) = rec_id {
                if let Some(fin) = st.monitor.finish(rid, 502, Some(&e.to_string())) {
                    st.req_end(&fin);
                }
            }
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": format!("Backend error: {e}") } })),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(resp.status).unwrap_or(StatusCode::OK);
    let ctype = resp.content_type;

    match resp.body {
        ForwardBody::Stream(stream) => {
            let s = SseProxyStream {
                inner: stream,
                state: Arc::clone(&st),
                rec_id,
                http_status: status.as_u16(),
                buf: String::new(),
                finished: false,
            };
            let mut r = Response::new(Body::from_stream(s));
            *r.status_mut() = status;
            if let Ok(hv) = HeaderValue::from_str(&ctype) {
                r.headers_mut().insert(header::CONTENT_TYPE, hv);
            }
            r.headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            r.headers_mut().insert(
                header::HeaderName::from_static("x-accel-buffering"),
                HeaderValue::from_static("no"),
            );
            r
        }
        ForwardBody::Full(data) => {
            if let Some(ref rid) = rec_id {
                st.monitor.set_json_response(rid, status.as_u16(), &data);
                if let Some(fin) = st.monitor.finish(rid, status.as_u16(), None) {
                    st.req_end(&fin);
                }
            }
            let mut r = Response::new(Body::from(data));
            *r.status_mut() = status;
            if let Ok(hv) = HeaderValue::from_str(&ctype) {
                r.headers_mut().insert(header::CONTENT_TYPE, hv);
            }
            r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ampere_core::config::AmpereConfig;
    use ampere_core::logs::LogRing;
    use ampere_core::monitor::RequestMonitor;
    use ampere_engine::hardware::HardwareSampler;
    use ampere_engine::llama_proc::LlamaServerBackend;
    use tokio::sync::Notify;

    #[tokio::test]
    async fn accepts_large_4mib_request_body_without_413() {
        let cfg = AmpereConfig::default();
        let root = std::env::temp_dir();
        let totals_path = root.join(format!(
            "ampere_routes_test_totals_{}.json",
            std::process::id()
        ));
        let logs = LogRing::new(None);
        let state_notify = Arc::new(Notify::new());
        let backend = LlamaServerBackend::new(
            cfg.clone(),
            root.clone(),
            "127.0.0.1".to_string(),
            0,
            None,
            Arc::clone(&logs),
            Arc::clone(&state_notify),
        );
        let hw = HardwareSampler::new();
        let monitor = Arc::new(RequestMonitor::new(8));
        let state = AppState::new(
            cfg,
            root,
            totals_path.clone(),
            backend,
            hw,
            logs,
            monitor,
            state_notify,
        );

        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local_addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        let health = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .expect("health request");
        assert_eq!(health.status(), StatusCode::OK);

        let big_text = "x".repeat(4 * 1024 * 1024);
        let payload = serde_json::to_vec(&json!({
            "model": "test",
            "messages": [{ "role": "user", "content": big_text }],
        }))
        .unwrap();
        assert!(payload.len() > 4 * 1024 * 1024);

        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header("content-type", "application/json")
            .body(payload)
            .send()
            .await
            .expect("large chat request");
        assert_ne!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "axum rejected 4 MiB request with HTTP 413"
        );
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

        server.abort();
        let _ = std::fs::remove_file(totals_path);
    }
}
