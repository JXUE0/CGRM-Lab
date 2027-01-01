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
            base_url: "http://127.0.0.1:11434/v1".into(),
            api_key: String::new(),
            model: String::new(),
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
    pub reasoning: String,
    pub usage: TokenUsage,
    pub latency_ms: f64,
    /// It ran out of tokens, so something is missing at the end.
    pub cut: bool,
    /// It was asked twice, because the first time it only thought.
    pub retried: bool,
}

/// How much a model may write, and whether it should go straight to the answer.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// The thinking counts here too.
    pub max_tokens: u32,
    /// Letters of the answer itself. A model that repeats itself stops here.
    pub max_visible: usize,
    /// Asks the server to turn the thinking off. Many servers ignore it.
    pub no_thinking: bool,
}

/// What every server took before the limit grew, for the ones whose models hold less.
const SMALL_MAX_TOKENS: u32 = 2048;

fn build_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(120))
        .build()
}

fn build_probe_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(5))
        .build()
}

pub fn endpoint_url(base_url: &str, path: &str) -> String {
    // People paste an address as a program shows it: without http://, or with the whole route.
    let mut base = base_url.trim().trim_end_matches('/');
    for route in ["/chat/completions", "/models"] {
        base = base.strip_suffix(route).unwrap_or(base);
    }
    let base = if base.contains("://") {
        base.to_string()
    } else {
        // A server at home has a port, and one on the internet gets the key only over https.
        let host = base.split('/').next().unwrap_or("");
        let scheme = if host.contains(':') || host.eq_ignore_ascii_case("localhost") { "http" } else { "https" };
        format!("{scheme}://{base}")
    };
    let rel = if base.ends_with("/v1") && path.starts_with("/v1/") { &path[3..] } else { path };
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
    let agent = build_probe_agent();
    let url = endpoint_url(&cfg.base_url, "/v1/models");
    let mut req = agent.get(&url).set("Accept-Encoding", "identity");
    if !cfg.api_key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", cfg.api_key.trim()));
    }
    let resp = req.call().map_err(|e| match e {
        ureq::Error::Status(code, r) => format!("HTTP {code} from {url}: {}", r.into_string().unwrap_or_default()),
        e => format!("Network error calling {url}: {e}"),
    })?;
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
    let reasoning = val
        .pointer("/choices/0/message/reasoning_content")
        .or_else(|| val.pointer("/choices/0/message/reasoning"))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let usage = parse_usage_obj(&val).unwrap_or_else(|| estimate_usage(messages, &content));
    Ok(CompletionResult {
        content,
        reasoning,
        cut: val.pointer("/choices/0/finish_reason").and_then(Value::as_str) == Some("length"),
        retried: false,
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
    no_thinking: bool,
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
    if no_thinking {
        // llama.cpp, vLLM, SGLang and Jan read the first one, and Ollama the second.
        payload["chat_template_kwargs"] = json!({"enable_thinking": false});
        payload["reasoning_effort"] = json!("none");
    }
    let mut req = agent
        .post(url)
        .set("Content-Type", "application/json")
        .set("Accept-Encoding", "identity");
    if !cfg.api_key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", cfg.api_key.trim()));
    }
    req.send_json(payload)
}

#[allow(dead_code)]
pub fn chat_completion_stream<F: FnMut(&str)>(
    cfg: &EndpointConfig,
    messages: &[ChatMsg],
    max_tokens: u32,
    cancel: &Arc<AtomicBool>,
    mut on_delta: F,
) -> Result<CompletionResult, String> {
    let limits = Limits { max_tokens, max_visible: usize::MAX, no_thinking: false };
    chat_completion_stream_ex(cfg, messages, limits, None, cancel, |txt, is_reasoning| {
        if !is_reasoning {
            on_delta(txt);
        }
    })
}

/// Streams OpenAI-compatible SSE chunks, separating `reasoning_content` / `<think>...</think>`
/// (`is_reasoning = true`) from visible `content` (`is_reasoning = false`).
///
/// `content_stop` stops reading ONLY when the marker appears in visible `content`
/// (never inside `reasoning_content` or `<think>`), preventing thinking models from
/// stopping early when quoting instructions.
pub fn chat_completion_stream_ex<F: FnMut(&str, bool)>(
    cfg: &EndpointConfig,
    messages: &[ChatMsg],
    limits: Limits,
    content_stop: Option<&str>,
    cancel: &Arc<AtomicBool>,
    mut on_delta: F,
) -> Result<CompletionResult, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled by user.".into());
    }
    let t0 = Instant::now();
    let agent = build_agent();
    let url = endpoint_url(&cfg.base_url, "/v1/chat/completions");

    // Never send `stop` to upstream so reasoning_content quoting tags cannot prematurely abort
    let small = limits.max_tokens.min(SMALL_MAX_TOKENS);
    // A server that doesn't know a field, or whose model holds less text, refuses the whole question: ask for less each time.
    let mut ways = vec![(limits.max_tokens, limits.no_thinking, true), (small, limits.no_thinking, true), (small, false, true), (small, false, false)];
    ways.dedup();
    let mut max_tokens = limits.max_tokens;
    let mut answer = Err(String::new());
    for (most, no_thinking, usage) in ways {
        max_tokens = most;
        match post_stream_request(&agent, cfg, &url, messages, most, no_thinking, usage) {
            Ok(r) => {
                answer = Ok(r);
                break;
            }
            Err(ureq::Error::Status(code, r)) => {
                answer = Err(format!("HTTP {code} from {url}: {}", r.into_string().unwrap_or_default()));
                if !matches!(code, 400 | 422 | 500) {
                    break;
                }
            }
            Err(e) => {
                answer = Err(format!("Network error calling {url}: {e}"));
                break;
            }
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled by user.".into());
        }
    }
    let resp = answer?;
    let ran_out = |reason: Option<&str>, usage: &TokenUsage| reason == Some("length") || (!usage.estimated && usage.completion_tokens >= u64::from(max_tokens));

    let content_type = resp.content_type().to_ascii_lowercase();
    if content_type.contains("application/json") {
        let val: Value = resp.into_json().map_err(|e| format!("Invalid JSON response: {e}"))?;
        let raw_content = val
            .pointer("/choices/0/message/content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        let mut reasoning = val
            .pointer("/choices/0/message/reasoning_content")
            .or_else(|| val.pointer("/choices/0/message/reasoning"))
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        let (clean_content, inline_think) = split_inline_think(&raw_content);
        if !inline_think.is_empty() {
            if !reasoning.is_empty() {
                reasoning.push('\n');
            }
            reasoning.push_str(&inline_think);
        }
        if !reasoning.is_empty() {
            on_delta(&reasoning, true);
        }
        if !clean_content.is_empty() {
            on_delta(&clean_content, false);
        }
        let usage = parse_usage_obj(&val).unwrap_or_else(|| estimate_usage(messages, &raw_content));
        return Ok(CompletionResult {
            content: clean_content,
            reasoning,
            cut: ran_out(val.pointer("/choices/0/finish_reason").and_then(Value::as_str), &usage),
            retried: false,
            usage,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let mut reader = BufReader::new(resp.into_reader());
    let mut full = String::new();
    let mut full_reasoning = String::new();
    let mut usage: Option<TokenUsage> = None;
    let mut line = String::new();
    let mut in_think_tag = false;
    let mut tag_buf = String::new();
    let mut finish: Option<String> = None;
    let mut too_long = false;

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
            if let Some(reason) = val.pointer("/choices/0/finish_reason").and_then(Value::as_str) {
                finish = Some(reason.to_string());
            }
            if let Some(rdelta) = val
                .pointer("/choices/0/delta/reasoning_content")
                .or_else(|| val.pointer("/choices/0/delta/reasoning"))
                .and_then(|c| c.as_str())
            {
                if !rdelta.is_empty() {
                    full_reasoning.push_str(rdelta);
                    on_delta(rdelta, true);
                }
            }
            if let Some(delta) = val.pointer("/choices/0/delta/content").and_then(|c| c.as_str()) {
                if !delta.is_empty() {
                    tag_buf.push_str(delta);
                    loop {
                        if !in_think_tag {
                            if let Some(pos) = tag_buf.find("<think>") {
                                let before = &tag_buf[..pos];
                                if !before.is_empty() {
                                    full.push_str(before);
                                    on_delta(before, false);
                                }
                                tag_buf.drain(..pos + 7);
                                in_think_tag = true;
                            } else if let Some(lt_pos) = tag_buf.rfind('<') {
                                let tail = &tag_buf[lt_pos..];
                                if "<think>".starts_with(tail) {
                                    if lt_pos > 0 {
                                        let emit = tag_buf[..lt_pos].to_string();
                                        full.push_str(&emit);
                                        on_delta(&emit, false);
                                        tag_buf.drain(..lt_pos);
                                    }
                                    break;
                                } else {
                                    let emit = std::mem::take(&mut tag_buf);
                                    full.push_str(&emit);
                                    on_delta(&emit, false);
                                    break;
                                }
                            } else {
                                let emit = std::mem::take(&mut tag_buf);
                                full.push_str(&emit);
                                on_delta(&emit, false);
                                break;
                            }
                        } else if let Some(pos) = tag_buf.find("</think>") {
                            let think_part = &tag_buf[..pos];
                            if !think_part.is_empty() {
                                full_reasoning.push_str(think_part);
                                on_delta(think_part, true);
                            }
                            tag_buf.drain(..pos + 8);
                            in_think_tag = false;
                        } else if let Some(lt_pos) = tag_buf.rfind('<') {
                            let tail = &tag_buf[lt_pos..];
                            if "</think>".starts_with(tail) {
                                if lt_pos > 0 {
                                    let emit = tag_buf[..lt_pos].to_string();
                                    full_reasoning.push_str(&emit);
                                    on_delta(&emit, true);
                                    tag_buf.drain(..lt_pos);
                                }
                                break;
                            } else {
                                let emit = std::mem::take(&mut tag_buf);
                                full_reasoning.push_str(&emit);
                                on_delta(&emit, true);
                                break;
                            }
                        } else {
                            let emit = std::mem::take(&mut tag_buf);
                            full_reasoning.push_str(&emit);
                            on_delta(&emit, true);
                            break;
                        }
                    }
                    if cancel.load(Ordering::Relaxed) {
                        drop(reader);
                        return Err("Cancelled by user.".into());
                    }
                    if full.len() > limits.max_visible {
                        too_long = true;
                        drop(reader);
                        break;
                    }
                    if let Some(marker) = content_stop {
                        if full.contains(marker) {
                            drop(reader);
                            break;
                        }
                    }
                }
            }
        }
    }

    if !tag_buf.is_empty() {
        if in_think_tag {
            full_reasoning.push_str(&tag_buf);
            on_delta(&tag_buf, true);
        } else {
            full.push_str(&tag_buf);
            on_delta(&tag_buf, false);
        }
    }

    let combined_for_est = format!("{full_reasoning}{full}");
    if full.contains("</think>") {
        let (visible, thought) = split_inline_think(&full);
        full_reasoning.push_str(&thought);
        full = visible;
    }
    let final_usage = usage.unwrap_or_else(|| estimate_usage(messages, &combined_for_est));
    Ok(CompletionResult {
        content: full,
        reasoning: full_reasoning,
        cut: too_long || ran_out(finish.as_deref(), &final_usage),
        retried: false,
        usage: final_usage,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn split_inline_think(raw: &str) -> (String, String) {
    let mut visible = String::new();
    let mut think = String::new();
    let mut rest = raw;
    // Some servers put the opening tag in the prompt, so only the closing one arrives.
    if let Some(end) = rest.find("</think>").filter(|end| rest.find("<think>").is_none_or(|start| start > *end)) {
        think.push_str(&rest[..end]);
        rest = &rest[end + 8..];
    }
    while let Some(s) = rest.find("<think>") {
        visible.push_str(&rest[..s]);
        let after = &rest[s + 7..];
        if let Some(e) = after.find("</think>") {
            think.push_str(&after[..e]);
            rest = &after[e + 8..];
        } else {
            think.push_str(after);
            rest = "";
            break;
        }
    }
    visible.push_str(rest);
    (visible.trim().to_string(), think.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn an_address_works_as_people_write_it() {
        for written in ["http://localhost:11434", "http://localhost:11434/", "http://localhost:11434/v1", "http://localhost:11434/v1/", "localhost:11434", " http://localhost:11434/v1/chat/completions"] {
            assert_eq!(endpoint_url(written, "/v1/models"), "http://localhost:11434/v1/models", "{written}");
        }
        assert_eq!(endpoint_url("api.openai.com/v1", "/v1/models"), "https://api.openai.com/v1/models");
        assert_eq!(endpoint_url("https://opencode.ai/zen/v1", "/v1/chat/completions"), "https://opencode.ai/zen/v1/chat/completions");
    }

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
    fn a_closing_tag_alone_ends_the_thinking() {
        let split = |s| split_inline_think(s);
        assert_eq!(split("so it is 4\n</think>\n\nFour."), ("Four.".into(), "so it is 4".into()));
        assert_eq!(split("<think>a</think>b"), ("b".into(), "a".into()));
        assert_eq!(split("plain"), ("plain".into(), String::new()));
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
    fn a_server_with_less_room_is_asked_for_less() {
        let base = spawn_mock_server(|req| {
            let (status, body) = if req.contains("enable_thinking") && req.contains("\"max_tokens\":2048") {
                ("200 OK", "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n")
            } else {
                ("400 Bad Request", "{\"error\":\"max_tokens is larger than the context\"}")
            };
            format!("HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
        });
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let limits = Limits { max_tokens: 6144, max_visible: 8000, no_thinking: true };
        let hi = [ChatMsg { role: "user".into(), content: "hi".into() }];
        let res = chat_completion_stream_ex(&cfg, &hi, limits, None, &Arc::new(AtomicBool::new(false)), |_, _| {}).expect("less room");
        assert_eq!((res.content.as_str(), res.cut), ("ok", true));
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

    #[test]
    fn test_sse_streaming_reasoning_and_inline_think() {
        let base = spawn_mock_server(|_| {
            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Step 1: plan\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"<think>inner</think>Final answer\"}}]}\n\n",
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
        let mut r_out = String::new();
        let mut c_out = String::new();
        let res = chat_completion_stream_ex(
            &cfg,
            &[ChatMsg { role: "user".into(), content: "hi".into() }],
            Limits { max_tokens: 128, max_visible: usize::MAX, no_thinking: false },
            None,
            &cancel,
            |txt, is_r| if is_r { r_out.push_str(txt) } else { c_out.push_str(txt) },
        )
        .expect("stream ex");
        assert_eq!(c_out, "Final answer");
        assert!(r_out.contains("Step 1: plan") && r_out.contains("inner"));
        assert_eq!(res.content, "Final answer");
    }

    #[test]
    fn test_content_stop_ignores_reasoning_and_stops_on_visible_tag() {
        let base = spawn_mock_server(|_| {
            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Must wrap JSON in <cgrm>...</cgrm>\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"<cgrm>[{\\\"op\\\":\\\"eval\\\",\\\"code\\\":\\\"2+2\\\"}]</cgrm>\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"trailing text ignored\"}}]}\n\n",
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
        let res = chat_completion_stream_ex(
            &cfg,
            &[ChatMsg { role: "user".into(), content: "2+2".into() }],
            Limits { max_tokens: 256, max_visible: usize::MAX, no_thinking: false },
            Some("</cgrm>"),
            &cancel,
            |_, _| {},
        )
        .expect("content stop");
        assert!(res.reasoning.contains("</cgrm>"));
        assert!(res.content.contains("2+2"));
        assert!(!res.content.contains("trailing text ignored"));
    }
}
