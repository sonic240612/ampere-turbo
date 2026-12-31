use crate::monitor::fmt_bytes;
use crate::VIDEO_MAX_LOCAL_BYTES;
use base64::Engine as _;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const VIDEO_EXTS: &[&str] = &[
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".flv", ".wmv", ".ogv", ".mpg", ".mpeg",
];

pub fn detect_ffmpeg_dir(configured: Option<&str>) -> Option<String> {
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let mut candidates: Vec<PathBuf> = Vec::new();
    for raw in [
        configured.map(|s| s.to_string()),
        std::env::var("LLAMA_ARG_VIDEO_FFMPEG_DIR").ok(),
        std::env::var("VIDEO_FFMPEG_DIR").ok(),
    ]
    .into_iter()
    .flatten()
    {
        if !raw.is_empty() {
            candidates.push(PathBuf::from(raw));
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            candidates.push(dir);
        }
    }
    for cand in candidates {
        let d = if cand.is_dir() {
            cand
        } else if let Some(p) = cand.parent() {
            p.to_path_buf()
        } else {
            continue;
        };
        if d.join(format!("ffmpeg{ext}")).is_file() && d.join(format!("ffprobe{ext}")).is_file() {
            return Some(d.to_string_lossy().into_owned());
        }
    }
    None
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

fn inline_local_video_url(url: &str, is_loopback: bool) -> Result<String, String> {
    if url.is_empty()
        || url.starts_with("http://")
        || url.starts_with("https://")
        || url.starts_with("data:")
        || url.starts_with("file://")
    {
        return Ok(url.to_string());
    }
    let low = url.to_lowercase();
    let looks_like_path = Path::new(url).is_absolute()
        || url.contains('/')
        || url.contains('\\')
        || (url.len() >= 2 && url.as_bytes()[1] == b':')
        || VIDEO_EXTS.iter().any(|ext| low.ends_with(ext));
    if !looks_like_path {
        return Ok(url.to_string());
    }
    if !is_loopback {
        return Err(
            "Local video file paths are only allowed from loopback clients; use a data: or http(s): URL."
                .to_string(),
        );
    }
    let p = expand_tilde(url);
    if !p.exists() || !p.is_file() {
        return Err(format!("Video file not found: {url}"));
    }
    let size = p.metadata().map_err(|e| e.to_string())?.len();
    if size > VIDEO_MAX_LOCAL_BYTES {
        return Err(format!(
            "Video file exceeds {} limit: {}",
            fmt_bytes(VIDEO_MAX_LOCAL_BYTES),
            fmt_bytes(size)
        ));
    }
    let mime = mime_guess::from_path(&p)
        .first()
        .map(|m| m.to_string())
        .filter(|m| m.starts_with("video/"))
        .unwrap_or_else(|| "video/mp4".to_string());
    let data = std::fs::read(&p).map_err(|e| e.to_string())?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(data);
    Ok(format!("data:{mime};base64,{b64}"))
}

fn normalize_content_list(content: &mut [Value], is_loopback: bool) -> Result<bool, String> {
    let mut mutated = false;
    for part in content.iter_mut() {
        let Some(po) = part.as_object() else { continue };
        let ptype = po.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ptype {
            "video_url" => {
                if let Some(vu) = po.get("video_url").and_then(|v| v.as_str()) {
                    let url = inline_local_video_url(vu, is_loopback)?;
                    *part = json!({ "type": "video_url", "video_url": { "url": url } });
                    mutated = true;
                } else if let Some(u) = po
                    .get("video_url")
                    .and_then(|v| v.as_object())
                    .and_then(|m| m.get("url"))
                    .and_then(|v| v.as_str())
                {
                    let orig = u.to_string();
                    let url = inline_local_video_url(&orig, is_loopback)?;
                    if url != orig {
                        if let Some(vu) = part
                            .as_object_mut()
                            .and_then(|m| m.get_mut("video_url"))
                            .and_then(|v| v.as_object_mut())
                        {
                            vu.insert("url".to_string(), Value::String(url));
                            mutated = true;
                        }
                    }
                }
            }
            "input_video" => {
                let iv = po.get("input_video").and_then(|v| v.as_object());
                if iv.is_none() {
                    if let Some(vu) = po.get("video_url").and_then(|v| v.as_str()) {
                        let url = inline_local_video_url(vu, is_loopback)?;
                        *part = json!({ "type": "video_url", "video_url": { "url": url } });
                        mutated = true;
                    }
                } else if let Some(iv) = iv {
                    if let Some(raw_url) = iv
                        .get("url")
                        .or_else(|| iv.get("data"))
                        .and_then(|v| v.as_str())
                    {
                        let url = inline_local_video_url(raw_url, is_loopback)?;
                        *part = json!({ "type": "video_url", "video_url": { "url": url } });
                        mutated = true;
                    }
                }
            }
            "video" => {
                if let Some(src) = po.get("source").and_then(|v| v.as_object()) {
                    match src.get("type").and_then(|v| v.as_str()) {
                        Some("base64") => {
                            if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
                                let media_type = src
                                    .get("media_type")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("video/mp4");
                                *part = json!({
                                    "type": "video_url",
                                    "video_url": { "url": format!("data:{media_type};base64,{data}") }
                                });
                                mutated = true;
                            }
                        }
                        Some("url") => {
                            if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
                                let url = inline_local_video_url(u, is_loopback)?;
                                *part = json!({ "type": "video_url", "video_url": { "url": url } });
                                mutated = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(mutated)
}

pub fn normalize_video_requests(req_obj: &mut Value, is_loopback: bool) -> Result<bool, String> {
    let mut mutated = false;
    for key in ["messages", "input"] {
        if let Some(items) = req_obj.get_mut(key).and_then(|v| v.as_array_mut()) {
            for item in items.iter_mut() {
                if let Some(content) = item.get_mut("content").and_then(|v| v.as_array_mut()) {
                    if normalize_content_list(content, is_loopback)? {
                        mutated = true;
                    }
                }
            }
        }
    }
    Ok(mutated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_local_video_for_non_loopback() {
        let mut req = json!({
            "messages": [{
                "role": "user",
                "content": [{ "type": "video_url", "video_url": "C:\\videos\\clip.mp4" }]
            }]
        });
        assert!(normalize_video_requests(&mut req, false).is_err());
    }

    #[test]
    fn normalizes_anthropic_base64_video() {
        let mut req = json!({
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "video",
                    "source": { "type": "base64", "media_type": "video/webm", "data": "AAAA" }
                }]
            }]
        });
        let changed = normalize_video_requests(&mut req, false).unwrap();
        assert!(changed);
        assert_eq!(
            req["messages"][0]["content"][0]["video_url"]["url"],
            "data:video/webm;base64,AAAA"
        );
    }
}
