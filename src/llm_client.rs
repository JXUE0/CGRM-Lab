//! OpenAI-compatible HTTP client supporting SSE streaming, `stream_options` fallback, and socket cancel.

use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndpointConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub temperature: f32,
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:1337/v1".into(),
            api_key: String::new(),
            model: "qwen3.5-9b-generic-gpu".into(),
            temperature: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub estimated: bool,
}

impl TokenUsage {
    pub fn add(&mut self, other: &TokenUsage) {
        self.prompt_tokens += other.prompt_tokens;
        self.completion_tokens += other.completion_tokens;
        self.total_tokens += other.total_tokens;
        self.estimated = self.estimated || other.estimated;
    }
}

#[derive(Debug, Clone)]
pub struct CompletionResult {
    pub content: String,
    pub usage: TokenUsage,
    pub latency_ms: f64,
}

fn build_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(120))
        .build()
}

pub fn endpoint_url(base_url: &str, path: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    let rel = if base.ends_with("/v1") && path.starts_with("/v1/") {
        &path[3..]
    } else {
        path
    };
    format!("{base}{rel}")
}

fn estimate_tokens(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    ((text.len() as u64) + 3) / 4
}

fn estimate_usage(messages: &[ChatMsg], reply: &str) -> TokenUsage {
    let prompt_chars: usize = messages.iter().map(|m| m.content.len() + m.role.len() + 4).sum();
    let p = ((prompt_chars as u64) + 3) / 4;
    let c = estimate_tokens(reply).max(1);
    TokenUsage {
        prompt_tokens: p,
        completion_tokens: c,
        total_tokens: p + c,
        estimated: true,
    }
}

fn parse_usage_obj(v: &Value) -> Option<TokenUsage> {
    let u = v.get("usage")?.as_object()?;
    let comp = u.get("completion_tokens").and_then(|x| x.as_u64())?;
    let prompt = u.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let total = u.get("total_tokens").and_then(|x| x.as_u64()).unwrap_or(prompt + comp);
    Some(TokenUsage {
        prompt_tokens: prompt,
        completion_tokens: comp,
        total_tokens: total,
        estimated: false,
    })
}

pub fn probe_endpoint(cfg: &EndpointConfig) -> Result<(Vec<String>, f64), String> {
    let t0 = Instant::now();
    let models = fetch_models(cfg)?;
    Ok((models, t0.elapsed().as_secs_f64() * 1000.0))
}

pub fn fetch_models(cfg: &EndpointConfig) -> Result<Vec<String>, String> {
    let agent = build_agent();
    let url = endpoint_url(&cfg.base_url, "/v1/models");
    let mut req = agent.get(&url);
    if !cfg.api_key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", cfg.api_key.trim()));
    }
    let resp = req.call().map_err(|e| format!("Failed to fetch models from {url}: {e}"))?;
    let val: Value = resp.into_json().map_err(|e| format!("Invalid /models JSON: {e}"))?;
    let mut models = Vec::new();
    if let Some(arr) = val.get("data").and_then(|d| d.as_array()) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(|s| s.as_str()) {
                models.push(id.to_string());
            }
        }
    }
    Ok(models)
}

pub fn chat_completion(
    cfg: &EndpointConfig,
    messages: &[ChatMsg],
    max_tokens: u32,
    cancel: &Arc<AtomicBool>,
) -> Result<CompletionResult, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled by user.".into());
    }
    let t0 = Instant::now();
    let agent = build_agent();
    let url = endpoint_url(&cfg.base_url, "/v1/chat/completions");
    let payload = json!({
        "model": cfg.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": cfg.temperature,
        "stream": false
    });
    let mut req = agent.post(&url).set("Content-Type", "application/json");
    if !cfg.api_key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", cfg.api_key.trim()));
    }
    let resp = match req.send_json(payload) {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let txt = r.into_string().unwrap_or_default();
            return Err(format!("HTTP {code} from {url}: {txt}"));
        }
        Err(e) => return Err(format!("Network error calling {url}: {e}")),
    };
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled by user.".into());
    }
    let val: Value = resp.into_json().map_err(|e| format!("Invalid completion JSON: {e}"))?;
    let content = val
        .pointer("/choices/0/message/content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let usage = parse_usage_obj(&val).unwrap_or_else(|| estimate_usage(messages, &content));
    Ok(CompletionResult {
        content,
        usage,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn post_stream_request(
    agent: &ureq::Agent,
    cfg: &EndpointConfig,
    url: &str,
    messages: &[ChatMsg],
    max_tokens: u32,
    include_stream_options: bool,
) -> Result<ureq::Response, ureq::Error> {
    let mut payload = json!({
        "model": cfg.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": cfg.temperature,
        "stream": true
    });
    if include_stream_options {
        payload["stream_options"] = json!({"include_usage": true});
    }
    let mut req = agent.post(url).set("Content-Type", "application/json");
    if !cfg.api_key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", cfg.api_key.trim()));
    }
    req.send_json(payload)
}

pub fn chat_completion_stream<F: FnMut(&str)>(
    cfg: &EndpointConfig,
    messages: &[ChatMsg],
    max_tokens: u32,
    cancel: &Arc<AtomicBool>,
    mut on_delta: F,
) -> Result<CompletionResult, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled by user.".into());
    }
    let t0 = Instant::now();
    let agent = build_agent();
    let url = endpoint_url(&cfg.base_url, "/v1/chat/completions");

    let resp = match post_stream_request(&agent, cfg, &url, messages, max_tokens, true) {
        Ok(r) => r,
        Err(ureq::Error::Status(400 | 422, _)) => {
            // Automatic fallback for local servers that reject `stream_options`
            match post_stream_request(&agent, cfg, &url, messages, max_tokens, false) {
                Ok(r) => r,
                Err(ureq::Error::Status(code, r)) => {
                    let txt = r.into_string().unwrap_or_default();
                    return Err(format!("HTTP {code} from {url}: {txt}"));
                }
                Err(e) => return Err(format!("Network error calling {url}: {e}")),
            }
        }
        Err(ureq::Error::Status(code, r)) => {
            let txt = r.into_string().unwrap_or_default();
            return Err(format!("HTTP {code} from {url}: {txt}"));
        }
        Err(e) => return Err(format!("Network error calling {url}: {e}")),
    };

    let content_type = resp.content_type().to_ascii_lowercase();
    if content_type.contains("application/json") {
        let val: Value = resp.into_json().map_err(|e| format!("Invalid JSON response: {e}"))?;
        let content = val
            .pointer("/choices/0/message/content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        if !content.is_empty() {
            on_delta(&content);
        }
        let usage = parse_usage_obj(&val).unwrap_or_else(|| estimate_usage(messages, &content));
        return Ok(CompletionResult {
            content,
            usage,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let mut reader = BufReader::new(resp.into_reader());
    let mut full = String::new();
    let mut usage: Option<TokenUsage> = None;
    let mut line = String::new();

    loop {
        if cancel.load(Ordering::Relaxed) {
            drop(reader);
            return Err("Cancelled by user.".into());
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled by user.".into());
                }
                return Err(format!("Stream read error: {e}"));
            }
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            continue;
        }
        let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        if let Ok(val) = serde_json::from_str::<Value>(data) {
            if let Some(u) = parse_usage_obj(&val) {
                usage = Some(u);
            }
            if let Some(delta) = val.pointer("/choices/0/delta/content").and_then(|c| c.as_str()) {
                if !delta.is_empty() {
                    full.push_str(delta);
                    on_delta(delta);
                    if cancel.load(Ordering::Relaxed) {
                        drop(reader);
                        return Err("Cancelled by user.".into());
                    }
                }
            }
        }
    }

    let final_usage = usage.unwrap_or_else(|| estimate_usage(messages, &full));
    Ok(CompletionResult {
        content: full,
        usage: final_usage,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn spawn_mock_server<H: Fn(String) -> String + Send + 'static>(handler: H) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut s = stream;
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = s.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected_total.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw[..pos]);
                            let cl = hdr
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            expected_total = Some(pos + 4 + cl);
                        }
                    }
                    if let Some(tot) = expected_total {
                        if raw.len() >= tot {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&raw).to_string();
                let resp = handler(req);
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
                let _ = s.shutdown(std::net::Shutdown::Write);
            }
        });
        format!("http://{addr}/v1")
    }

    #[test]
    fn test_sse_streaming_and_usage() {
        let base = spawn_mock_server(|_| {
            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"exact \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"science\"}}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\"total_tokens\":15}}\n\n",
                "data: [DONE]\n\n"
            );
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let cancel = Arc::new(AtomicBool::new(false));
        let mut chunks = Vec::new();
        let res = chat_completion_stream(
            &cfg,
            &[ChatMsg { role: "user".into(), content: "hi".into() }],
            128,
            &cancel,
            |d| chunks.push(d.to_string()),
        )
        .expect("stream");
        assert_eq!(chunks, vec!["Hello ", "exact ", "science"]);
        assert_eq!(res.content, "Hello exact science");
        assert_eq!(res.usage.prompt_tokens, 12);
        assert_eq!(res.usage.completion_tokens, 3);
        assert_eq!(res.usage.total_tokens, 15);
        assert!(!res.usage.estimated);
    }

    #[test]
    fn test_stream_options_400_fallback() {
        let base = spawn_mock_server(|req| {
            if req.contains("stream_options") {
                let err = "{\"error\":\"unknown field stream_options\"}";
                return format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err.len(),
                    err
                );
            }
            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Fallback ok\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let cancel = Arc::new(AtomicBool::new(false));
        let res = chat_completion_stream(
            &cfg,
            &[ChatMsg { role: "user".into(), content: "test prompt".into() }],
            128,
            &cancel,
            |_| {},
        )
        .expect("fallback");
        assert_eq!(res.content, "Fallback ok");
        assert!(res.usage.estimated);
        assert!(res.usage.completion_tokens >= 1);
    }

    #[test]
    fn test_cancel_aborts_mid_stream() {
        let base = spawn_mock_server(|_| {
            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"second\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_clone = Arc::clone(&cancel);
        let res = chat_completion_stream(
            &cfg,
            &[ChatMsg { role: "user".into(), content: "hi".into() }],
            128,
            &cancel,
            move |_| {
                cancel_clone.store(true, Ordering::Relaxed);
            },
        );
        assert!(res.is_err());
        assert!(res.unwrap_err().to_ascii_lowercase().contains("cancel"));
    }

    #[test]
    fn test_fetch_models_parses_openai_list() {
        let base = spawn_mock_server(|_| {
            let body = r#"{"data":[{"id":"qwen3.5-9b"},{"id":"llama-3.1-8b"}]}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let models = fetch_models(&cfg).expect("models");
        assert_eq!(models, vec!["qwen3.5-9b", "llama-3.1-8b"]);
    }
}
