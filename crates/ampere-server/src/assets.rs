use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use rust_embed::RustEmbed;
use serde_json::json;
use std::path::Path;

#[derive(RustEmbed)]
#[folder = "../../serve/web"]
pub struct WebAssets;

fn guess_content_type(path: &str) -> &'static str {
    let low = path.to_lowercase();
    if low.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if low.ends_with(".js") || low.ends_with(".mjs") {
        "application/javascript; charset=utf-8"
    } else if low.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if low.ends_with(".svg") {
        "image/svg+xml"
    } else if low.ends_with(".png") {
        "image/png"
    } else if low.ends_with(".webp") {
        "image/webp"
    } else if low.ends_with(".woff2") {
        "font/woff2"
    } else if low.ends_with(".txt") {
        "text/plain; charset=utf-8"
    } else if low.ends_with(".json") {
        "application/json; charset=utf-8"
    } else {
        mime_guess::from_path(path)
            .first_raw()
            .unwrap_or("application/octet-stream")
    }
}

fn cache_control_for(path: &str) -> &'static str {
    let low = path.to_lowercase();
    if low.ends_with(".html") || low.ends_with(".js") || low.ends_with(".css") {
        "no-cache"
    } else {
        "public, max-age=3600"
    }
}

pub fn serve_asset(rel_path: &str) -> Response {
    let clean = rel_path.trim_start_matches('/').replace('\\', "/");
    if clean.contains("..") {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": { "message": "Forbidden" } })),
        )
            .into_response();
    }

    if let Ok(dev_dir) = std::env::var("AMPERE_WEB_DEV_DIR") {
        let full = Path::new(&dev_dir).join(&clean);
        if full.is_file() {
            if let Ok(bytes) = std::fs::read(&full) {
                return build_response(&clean, bytes);
            }
        }
    }

    match WebAssets::get(&clean) {
        Some(file) => build_response(&clean, file.data.into_owned()),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": { "message": "Not found" } })),
        )
            .into_response(),
    }
}

fn build_response(path: &str, data: Vec<u8>) -> Response {
    let mut resp = Response::new(axum::body::Body::from(data));
    *resp.status_mut() = StatusCode::OK;
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(guess_content_type(path)),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(cache_control_for(path)),
    );
    resp
}
