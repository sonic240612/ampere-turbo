use crate::config::ModelConfig;
use serde_json::{json, Value};

pub fn estimate_prompt_tokens(req_obj: &Value, image_max_tokens: u64, video_max_tokens: u64) -> u64 {
    let mut chars: u64 = 0;
    let mut images: u64 = 0;
    let mut videos: u64 = 0;

    if let Some(msgs) = req_obj.get("messages").and_then(|v| v.as_array()) {
        for msg in msgs {
            let Some(mo) = msg.as_object() else { continue };
            match mo.get("content") {
                Some(Value::String(s)) => chars += s.chars().count() as u64,
                Some(Value::Array(parts)) => {
                    for part in parts {
                        let Some(po) = part.as_object() else { continue };
                        match po.get("type").and_then(|v| v.as_str()) {
                            Some("image_url") | Some("input_image") | Some("image") => images += 1,
                            Some("video_url") | Some("input_video") | Some("video") => videos += 1,
                            _ => {
                                if let Some(txt) = po.get("text").and_then(|v| v.as_str()) {
                                    chars += txt.chars().count() as u64;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            if let Some(tcs) = mo.get("tool_calls") {
                if let Ok(s) = serde_json::to_string(tcs) {
                    chars += s.chars().count() as u64;
                }
            }
        }
    }
    if let Some(tools) = req_obj.get("tools") {
        if let Ok(s) = serde_json::to_string(tools) {
            chars += s.chars().count() as u64;
        }
    }
    16u64.max((chars / 3) + images * image_max_tokens + videos * video_max_tokens + 64)
}

pub fn apply_dynamic_reasoning_budget(model: &ModelConfig, req_obj: &mut Value) -> (bool, Option<String>) {
    let ctx_limit = model.context;
    let prompt_est = estimate_prompt_tokens(req_obj, model.image_max_tokens, model.video_max_tokens);
    let remaining = 64u64.max(ctx_limit.saturating_sub(prompt_est));
    let mut mutated = false;

    let mut max_key: Option<&'static str> = None;
    let mut req_max: Option<u64> = None;
    for k in ["max_completion_tokens", "max_tokens"] {
        if let Some(v) = req_obj.get(k).and_then(|v| {
            if v.is_boolean() {
                None
            } else {
                v.as_u64()
            }
        }) {
            if v > 0 {
                max_key = Some(k);
                req_max = Some(v);
                break;
            }
        }
    }

    if model.fit_max_tokens {
        if let (Some(k), Some(rm)) = (max_key, req_max) {
            if rm > remaining {
                if let Some(m) = req_obj.as_object_mut() {
                    m.insert(k.to_string(), json!(remaining));
                }
                req_max = Some(remaining);
                mutated = true;
            }
        }
    }

    let max_new = req_max.map(|rm| rm.min(remaining)).unwrap_or(remaining);

    let explicit = [
        "reasoning_budget_tokens",
        "thinking_budget_tokens",
        "reasoning_budget",
    ]
    .iter()
    .any(|k| req_obj.get(*k).is_some_and(|v| !v.is_null()))
        || req_obj
            .get("thinking")
            .and_then(|v| v.as_object())
            .and_then(|m| m.get("budget_tokens"))
            .is_some_and(|v| !v.is_null())
        || req_obj
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("none"));

    if explicit {
        return (mutated, None);
    }

    let reserve = match &model.answer_room {
        Value::String(s) if s == "auto" => {
            if max_new < 32 {
                0
            } else {
                (512u64.max(max_new / 4)).min(max_new / 2)
            }
        }
        Value::Number(n) => n
            .as_u64()
            .map(|v| v.min(max_new.saturating_sub(1)))
            .unwrap_or(0),
        _ => 0,
    };

    let wrap_cost = 16u64;
    let mut budget = if reserve > 0 {
        let mut room = max_new.saturating_sub(reserve);
        if room > wrap_cost {
            room -= wrap_cost;
        }
        1u64.max(room)
    } else {
        max_new
    };

    if let Some(cfg_rb) = model.reasoning_budget.as_u64() {
        if cfg_rb > 0 {
            budget = budget.min(cfg_rb);
        }
    }

    if let Some(m) = req_obj.as_object_mut() {
        m.insert("reasoning_budget_tokens".to_string(), json!(budget));
        if !m.contains_key("reasoning_budget_message") {
            m.insert(
                "reasoning_budget_message".to_string(),
                json!(model.reasoning_budget_message_or_default()),
            );
        }
    }

    let log_msg = format!(
        "Dynamic reasoning budget: {budget} tok (cap={max_new}, prompt~={prompt_est}, answer_room={})",
        model.answer_room
    );
    (true, Some(log_msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_model() -> ModelConfig {
        serde_json::from_value(json!({
            "id": "test",
            "model_file": "test.gguf",
            "context": 4096
        }))
        .unwrap()
    }

    #[test]
    fn fits_max_tokens_and_reserves_answer_room() {
        let m = test_model();
        let mut req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1000
        });
        let (mutated, msg) = apply_dynamic_reasoning_budget(&m, &mut req);
        assert!(mutated);
        assert!(msg.is_some());
        // reserve = min(max(512, 250), 500) = 500; room = 500 - 16 = 484
        assert_eq!(req["reasoning_budget_tokens"], 484);
    }

    #[test]
    fn respects_explicit_reasoning_none() {
        let m = test_model();
        let mut req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 500,
            "reasoning_effort": "none"
        });
        let (mutated, msg) = apply_dynamic_reasoning_budget(&m, &mut req);
        assert!(!mutated);
        assert!(msg.is_none());
        assert!(req.get("reasoning_budget_tokens").is_none());
    }
}
