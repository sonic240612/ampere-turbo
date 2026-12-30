use crate::CHARS_LIMIT;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use uuid::Uuid;

fn data_uri_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)^data:((?:image|video|audio)/[a-z0-9.+-]+);base64,(.+)$").unwrap()
    })
}

pub fn fmt_bytes(n: u64) -> String {
    if n >= 1024 * 1024 {
        format!("{:.2} MiB", n as f64 / (1024.0 * 1024.0))
    } else if n >= 1024 {
        format!("{:.1} KiB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

pub fn sanitize_for_monitor(obj: &Value, key: Option<&str>) -> Value {
    match obj {
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), sanitize_for_monitor(v, Some(k.as_str())));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(|v| sanitize_for_monitor(v, key)).collect()),
        Value::String(s) => {
            if let Some(caps) = data_uri_re().captures(s) {
                let mime = caps.get(1).map(|m| m.as_str()).unwrap_or("application/octet-stream");
                let payload_len = caps.get(2).map(|m| m.as_str().len()).unwrap_or(0) as u64;
                let est = (payload_len * 3) / 4;
                return Value::String(format!("<data:{mime};base64, ... {}>", fmt_bytes(est)));
            }
            if matches!(key, Some("url") | Some("data"))
                && s.len() > 4096
                && !s.starts_with("http://")
                && !s.starts_with("https://")
                && !s.starts_with("file://")
            {
                let est = (s.len() as u64 * 3) / 4;
                return Value::String(format!("<base64 payload ... {}>", fmt_bytes(est)));
            }
            Value::String(s.clone())
        }
        other => other.clone(),
    }
}

pub fn truncate_chars(text: &str) -> (String, bool) {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(CHARS_LIMIT).collect();
    let truncated = chars.next().is_some();
    (head, truncated)
}

fn append_capped(dst: &mut String, truncated: &mut bool, addition: &str) {
    let cur = dst.chars().count();
    if cur >= CHARS_LIMIT {
        *truncated = true;
        return;
    }
    let rem = CHARS_LIMIT - cur;
    let mut chars = addition.chars();
    let take: String = chars.by_ref().take(rem).collect();
    dst.push_str(&take);
    if chars.next().is_some() {
        *truncated = true;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolParam {
    pub name: String,
    #[serde(rename = "type")]
    pub param_type: String,
    pub required: bool,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfferedTool {
    pub name: String,
    pub description: String,
    pub params: Vec<ToolParam>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRec {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

fn offered_tools(tools: Option<&Value>) -> Vec<OfferedTool> {
    let mut out = Vec::new();
    let Some(arr) = tools.and_then(|v| v.as_array()) else {
        return out;
    };
    for t in arr.iter().take(128) {
        let Some(t_obj) = t.as_object() else {
            continue;
        };
        let fn_obj = t_obj
            .get("function")
            .and_then(|v| v.as_object())
            .unwrap_or(t_obj);
        let name = fn_obj
            .get("name")
            .and_then(|v| v.as_str())
            .or_else(|| t_obj.get("type").and_then(|v| v.as_str()));
        let Some(name) = name else {
            continue;
        };
        let schema = fn_obj
            .get("parameters")
            .or_else(|| fn_obj.get("input_schema"))
            .and_then(|v| v.as_object());
        let props = schema
            .and_then(|s| s.get("properties"))
            .and_then(|v| v.as_object());
        let req: Vec<&str> = schema
            .and_then(|s| s.get("required"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default();
        let mut params = Vec::new();
        if let Some(props) = props {
            for (k, spec) in props.iter().take(64) {
                let so = spec.as_object();
                let desc = so
                    .and_then(|m| m.get("description"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let desc_short: String = desc.chars().take(240).collect();
                params.push(ToolParam {
                    name: k.clone(),
                    param_type: so
                        .and_then(|m| m.get("type"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    required: req.contains(&k.as_str()),
                    description: desc_short,
                });
            }
        }
        let fdesc = fn_obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let fdesc_short: String = fdesc.chars().take(240).collect();
        out.push(OfferedTool {
            name: name.to_string(),
            description: fdesc_short,
            params,
        });
    }
    out
}

#[derive(Debug, Clone)]
struct MonitorEntry {
    id: String,
    path: String,
    model: String,
    started_at: f64,
    finished_at: Option<f64>,
    state: String,
    stream: bool,
    response_format: Option<String>,
    input: String,
    input_truncated: bool,
    output: String,
    output_truncated: bool,
    reasoning: String,
    reasoning_truncated: bool,
    response: String,
    response_truncated: bool,
    tools: Vec<OfferedTool>,
    tool_calls: Vec<ToolCallRec>,
    tool_calls_truncated: bool,
    error: Option<Value>,
    http_status: Option<u16>,
    usage: Value,
    timings: Value,
    wallclock_s: Option<f64>,
    first_token_s: Option<f64>,
    clock: Instant,
    tc_map: HashMap<usize, usize>,
}

impl MonitorEntry {
    fn to_json(&self, summary: bool) -> Value {
        let mut m = serde_json::Map::new();
        m.insert("id".into(), json!(self.id));
        m.insert("path".into(), json!(self.path));
        m.insert("model".into(), json!(self.model));
        m.insert("started_at".into(), json!(self.started_at));
        m.insert("finished_at".into(), json!(self.finished_at));
        m.insert("state".into(), json!(self.state));
        m.insert("stream".into(), json!(self.stream));
        m.insert("response_format".into(), json!(self.response_format));
        m.insert("input_truncated".into(), json!(self.input_truncated));
        m.insert("output_truncated".into(), json!(self.output_truncated));
        m.insert("reasoning_truncated".into(), json!(self.reasoning_truncated));
        m.insert("response_truncated".into(), json!(self.response_truncated));
        m.insert("tool_calls_truncated".into(), json!(self.tool_calls_truncated));
        m.insert("error".into(), json!(self.error));
        m.insert("http_status".into(), json!(self.http_status));
        m.insert("usage".into(), self.usage.clone());
        m.insert("timings".into(), self.timings.clone());
        m.insert("wallclock_s".into(), json!(self.wallclock_s));
        m.insert("first_token_s".into(), json!(self.first_token_s));
        if !summary {
            m.insert("input".into(), json!(self.input));
            m.insert("output".into(), json!(self.output));
            m.insert("reasoning".into(), json!(self.reasoning));
            m.insert("response".into(), json!(self.response));
            m.insert("tools".into(), json!(self.tools));
            m.insert("tool_calls".into(), json!(self.tool_calls));
        }
        Value::Object(m)
    }
}

#[derive(Debug, Clone)]
pub struct FinishedRecord {
    pub id: String,
    pub path: String,
    pub model: String,
    pub started_at: f64,
    pub state: String,
    pub http_status: u16,
    pub usage: Value,
    pub timings: Value,
    pub wallclock_s: Option<f64>,
    pub first_token_s: Option<f64>,
}

pub struct RequestMonitor {
    capacity: usize,
    records: Mutex<VecDeque<MonitorEntry>>,
}

impl RequestMonitor {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            records: Mutex::new(VecDeque::with_capacity(capacity)),
        }
    }

    pub fn begin(&self, path: &str, req_obj: &Value, default_model: &str) -> String {
        let sanitized = sanitize_for_monitor(req_obj, None);
        let raw = serde_json::to_string_pretty(&sanitized).unwrap_or_else(|_| req_obj.to_string());
        let (input, input_truncated) = truncate_chars(&raw);
        let id = Uuid::new_v4().simple().to_string()[..12].to_string();
        let model = req_obj
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(default_model)
            .to_string();
        let stream = req_obj
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let response_format = req_obj
            .get("response_format")
            .and_then(|v| v.as_object())
            .and_then(|m| m.get("type"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);

        let entry = MonitorEntry {
            id: id.clone(),
            path: path.to_string(),
            model,
            started_at,
            finished_at: None,
            state: "generating".to_string(),
            stream,
            response_format,
            input,
            input_truncated,
            output: String::new(),
            output_truncated: false,
            reasoning: String::new(),
            reasoning_truncated: false,
            response: String::new(),
            response_truncated: false,
            tools: offered_tools(req_obj.get("tools")),
            tool_calls: Vec::new(),
            tool_calls_truncated: false,
            error: None,
            http_status: None,
            usage: json!({}),
            timings: json!({}),
            wallclock_s: None,
            first_token_s: None,
            clock: Instant::now(),
            tc_map: HashMap::new(),
        };

        let mut records = self.records.lock().unwrap();
        if records.len() >= self.capacity {
            records.pop_front();
        }
        records.push_back(entry);
        id
    }

    pub fn append_delta(&self, id: &str, chunk: &Value) -> (u64, bool) {
        let mut records = self.records.lock().unwrap();
        let Some(rec) = records.iter_mut().find(|r| r.id == id) else {
            return (0, false);
        };
        let mut got_first = false;
        let mut new_tok = 0u64;

        let mark_first = |rec: &mut MonitorEntry, got_first: &mut bool| {
            if rec.first_token_s.is_none() {
                let s = (rec.clock.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
                rec.first_token_s = Some(s);
                *got_first = true;
            }
        };

        if let Some(choice0) = chunk
            .get("choices")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_object())
        {
            if let Some(delta) = choice0.get("delta").and_then(|v| v.as_object()) {
                if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                    if !c.is_empty() {
                        mark_first(rec, &mut got_first);
                        append_capped(&mut rec.output, &mut rec.output_truncated, c);
                        new_tok = 1;
                    }
                }
                let r_str = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(|v| v.as_str());
                if let Some(r) = r_str {
                    if !r.is_empty() {
                        mark_first(rec, &mut got_first);
                        append_capped(&mut rec.reasoning, &mut rec.reasoning_truncated, r);
                        new_tok = 1;
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for part in tcs {
                        let Some(po) = part.as_object() else { continue };
                        let idx = po.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let pos = *rec.tc_map.entry(idx).or_insert_with(|| {
                            let i = rec.tool_calls.len();
                            rec.tool_calls.push(ToolCallRec {
                                id: String::new(),
                                name: String::new(),
                                arguments: String::new(),
                            });
                            i
                        });
                        if let Some(tid) = po.get("id").and_then(|v| v.as_str()) {
                            if !tid.is_empty() {
                                rec.tool_calls[pos].id = tid.to_string();
                            }
                        }
                        if let Some(fn_obj) = po.get("function").and_then(|v| v.as_object()) {
                            if let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) {
                                if !name.is_empty() {
                                    rec.tool_calls[pos].name = name.to_string();
                                }
                            }
                            if let Some(arg) = fn_obj.get("arguments").and_then(|v| v.as_str()) {
                                if !arg.is_empty() {
                                    mark_first(rec, &mut got_first);
                                    append_capped(
                                        &mut rec.tool_calls[pos].arguments,
                                        &mut rec.tool_calls_truncated,
                                        arg,
                                    );
                                    new_tok = 1;
                                }
                            }
                        }
                    }
                }
            }
        } else if let Some(c) = chunk.get("content").and_then(|v| v.as_str()) {
            if !c.is_empty() {
                mark_first(rec, &mut got_first);
                append_capped(&mut rec.output, &mut rec.output_truncated, c);
                new_tok = 1;
            }
        }

        if let Some(u) = chunk.get("usage") {
            if u.is_object() {
                rec.usage = u.clone();
            }
        }
        if let Some(t) = chunk.get("timings") {
            if t.is_object() {
                rec.timings = t.clone();
            }
        }
        (new_tok, got_first)
    }

    pub fn set_json_response(&self, id: &str, status: u16, body: &[u8]) {
        let mut records = self.records.lock().unwrap();
        let Some(rec) = records.iter_mut().find(|r| r.id == id) else {
            return;
        };
        rec.http_status = Some(status);
        let raw = String::from_utf8_lossy(body);
        let (resp, cut) = truncate_chars(&raw);
        rec.response = resp;
        rec.response_truncated = cut;

        if let Ok(obj) = serde_json::from_str::<Value>(&raw) {
            if status >= 400 {
                rec.state = "error".to_string();
                let err = obj.get("error").cloned().unwrap_or_else(|| {
                    let s: String = raw.chars().take(300).collect();
                    json!({ "message": s })
                });
                rec.error = Some(if err.is_object() {
                    err
                } else {
                    json!({ "message": err.to_string() })
                });
            } else {
                if let Some(u) = obj.get("usage") {
                    if u.is_object() {
                        rec.usage = u.clone();
                    }
                }
                if let Some(t) = obj.get("timings") {
                    if t.is_object() {
                        rec.timings = t.clone();
                    }
                }
                if let Some(msg) = obj
                    .get("choices")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("message"))
                    .and_then(|m| m.as_object())
                {
                    if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
                        if !c.is_empty() {
                            let (t, cut) = truncate_chars(c);
                            rec.output = t;
                            rec.output_truncated = cut;
                        }
                    }
                    if let Some(r) = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(|v| v.as_str())
                    {
                        if !r.is_empty() {
                            let (t, cut) = truncate_chars(r);
                            rec.reasoning = t;
                            rec.reasoning_truncated = cut;
                        }
                    }
                    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                        for tc in tcs {
                            let fn_obj = tc.get("function").and_then(|v| v.as_object());
                            rec.tool_calls.push(ToolCallRec {
                                id: tc
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                name: fn_obj
                                    .and_then(|f| f.get("name"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                arguments: fn_obj
                                    .and_then(|f| f.get("arguments"))
                                    .map(|v| match v {
                                        Value::String(s) => s.clone(),
                                        other => other.to_string(),
                                    })
                                    .unwrap_or_default(),
                            });
                        }
                    }
                } else if let Some(c) = obj.get("content").and_then(|v| v.as_str()) {
                    let (t, cut) = truncate_chars(c);
                    rec.output = t;
                    rec.output_truncated = cut;
                }
            }
        }
    }

    pub fn finish(&self, id: &str, status: u16, error: Option<&str>) -> Option<FinishedRecord> {
        let mut records = self.records.lock().unwrap();
        let rec = records.iter_mut().find(|r| r.id == id)?;
        if rec.finished_at.is_some() {
            return None;
        }
        rec.finished_at = Some(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0),
        );
        let wall = (rec.clock.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
        rec.wallclock_s = Some(wall);
        if let Some(err) = error {
            rec.state = "error".to_string();
            rec.error = Some(json!({ "message": err }));
            rec.http_status = Some(if status >= 400 { status } else { 502 });
        } else if rec.state != "error" {
            rec.state = "completed".to_string();
            if rec.http_status.is_none() {
                rec.http_status = Some(status);
            }
        }
        Some(FinishedRecord {
            id: rec.id.clone(),
            path: rec.path.clone(),
            model: rec.model.clone(),
            started_at: rec.started_at,
            state: rec.state.clone(),
            http_status: rec.http_status.unwrap_or(status),
            usage: rec.usage.clone(),
            timings: rec.timings.clone(),
            wallclock_s: rec.wallclock_s,
            first_token_s: rec.first_token_s,
        })
    }

    pub fn list_payload(&self) -> Value {
        let records = self.records.lock().unwrap();
        let reqs: Vec<Value> = records.iter().rev().map(|r| r.to_json(true)).collect();
        let in_flight = records.iter().filter(|r| r.finished_at.is_none()).count();
        json!({
            "requests": reqs,
            "capacity": self.capacity,
            "in_flight": in_flight,
        })
    }

    pub fn get_record(&self, id: &str) -> Option<Value> {
        let records = self.records.lock().unwrap();
        records.iter().find(|r| r.id == id).map(|r| r.to_json(false))
    }

    pub fn clear(&self) -> usize {
        let mut records = self.records.lock().unwrap();
        records.retain(|r| r.finished_at.is_none());
        records.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_base64_data_uri() {
        let payload = "A".repeat(12000);
        let input = json!({
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{payload}") } }]
            }]
        });
        let out = sanitize_for_monitor(&input, None);
        let url = out["messages"][0]["content"][0]["image_url"]["url"]
            .as_str()
            .unwrap();
        assert!(url.starts_with("<data:image/png;base64, ..."));
    }
}
