#![allow(dead_code)]

use crate::api::tokenizer::LuminaTokenizer;
use crate::config::AuthConfig;
use crate::error::ApiError;
use crate::metrics::EngineMetrics;
use crate::scheduler::continuous_batching::{Request, Scheduler};
use axum::{
    extract::{Request as HttpRequest, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Extension, Json, Router,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{convert::Infallible, sync::Arc, time::Duration};
use tokio::sync::{Mutex, Notify};
use tracing::Instrument;

/// Authenticated caller identity. With built-in auth enabled this is the
/// matching SHA-256 key hash; otherwise it is `anonymous`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Principal(pub String);

pub struct AppState {
    pub scheduler: Arc<Mutex<Scheduler>>,
    pub notify: Arc<Notify>,
    pub tokenizer: Option<Arc<LuminaTokenizer>>,
    pub model_name: String,
    pub metrics: Option<Arc<EngineMetrics>>,
    pub registry: Option<Arc<prometheus::Registry>>,
    pub max_tokens_cap: usize,
    pub max_prompt_bytes: usize,
    pub max_messages: usize,
    pub ready: Arc<std::sync::atomic::AtomicBool>,
    pub request_timeout: Duration,
    pub token_channel_capacity: usize,
    pub auth: Arc<AuthConfig>,
}

impl AppState {
    pub fn new(
        scheduler: Arc<Mutex<Scheduler>>,
        notify: Arc<Notify>,
        tokenizer: Option<Arc<LuminaTokenizer>>,
        model_name: String,
    ) -> Self {
        Self {
            scheduler,
            notify,
            tokenizer,
            model_name,
            metrics: None,
            registry: None,
            max_tokens_cap: 4096,
            max_prompt_bytes: 64 * 1024,
            max_messages: 256,
            ready: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            request_timeout: Duration::from_secs(600),
            token_channel_capacity: 256,
            auth: Arc::new(AuthConfig::default()),
        }
    }

    pub fn with_readiness(mut self, ready: Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.ready = ready;
        self
    }

    pub fn with_auth(mut self, auth: AuthConfig) -> Self {
        self.auth = Arc::new(auth);
        self
    }

    pub fn with_timeout(mut self, request_timeout: Duration) -> Self {
        self.request_timeout = request_timeout;
        self
    }

    pub fn with_token_channel_capacity(mut self, capacity: usize) -> Self {
        self.token_channel_capacity = capacity.max(1);
        self
    }

    pub fn with_metrics(
        mut self,
        metrics: Arc<EngineMetrics>,
        registry: Arc<prometheus::Registry>,
    ) -> Self {
        self.metrics = Some(metrics);
        self.registry = Some(registry);
        self
    }

    pub fn with_limits(
        mut self,
        max_tokens_cap: usize,
        max_prompt_bytes: usize,
        max_messages: usize,
    ) -> Self {
        self.max_tokens_cap = max_tokens_cap;
        self.max_prompt_bytes = max_prompt_bytes;
        self.max_messages = max_messages;
        self
    }
}

/// Bearer-token authentication middleware for inference, cancellation,
/// model listing, and metrics. `/health` and `/ready` stay unauthenticated.
async fn require_auth(
    State(state): State<Arc<AppState>>,
    mut request: HttpRequest,
    next: Next,
) -> Result<Response, ApiError> {
    let principal = if state.auth.enabled() {
        let token = request
            .headers()
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| {
                value
                    .strip_prefix("Bearer ")
                    .or_else(|| value.strip_prefix("bearer "))
            })
            .ok_or_else(|| ApiError::unauthorized("missing bearer token"))?;
        let digest = Sha256::digest(token.as_bytes());
        let hash = hex_encode(&digest);
        let matched = state
            .auth
            .api_key_hashes
            .iter()
            .find(|configured| constant_time_eq(configured.as_bytes(), hash.as_bytes()))
            .cloned()
            .ok_or_else(|| ApiError::unauthorized("invalid API key"))?;
        Principal(matched)
    } else {
        Principal("anonymous".to_string())
    };

    request.extensions_mut().insert(principal);
    Ok(next.run(request).await)
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{:02x}", byte));
    }
    out
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub stream: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub messages: Option<Vec<Message>>,
    pub prompt: Option<String>,
    pub max_tokens: Option<usize>,
    pub response_format: Option<ResponseFormat>,
    pub priority: Option<u32>,
    pub tools: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Deserialize)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub format_type: String,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Message {
    pub role: String,
    pub content: MessageContent,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    MultiModal(Vec<ContentItem>),
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ContentItem {
    #[serde(rename = "type")]
    pub item_type: String,
    pub text: Option<String>,
    pub image_url: Option<ImageUrl>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ImageUrl {
    pub url: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
}

#[derive(Debug, Deserialize)]
pub struct CancelRequest {
    pub request_id: u64,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: usize,
    pub message: Message,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionStreamResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<StreamChoice>,
}

#[derive(Debug, Serialize)]
pub struct StreamChoice {
    pub index: usize,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Delta {
    pub content: Option<String>,
}

/// Render OpenAI-style chat messages into a single prompt string.
pub fn messages_to_prompt(messages: &[Message]) -> String {
    let mut out = String::new();
    for msg in messages {
        let text = match &msg.content {
            MessageContent::Text(t) => t.clone(),
            MessageContent::MultiModal(items) => items
                .iter()
                .filter_map(|item| item.text.clone())
                .collect::<Vec<_>>()
                .join("\n"),
        };
        out.push_str(&format!("{}: {}\n", msg.role, text));
    }
    out
}

/// Render tool definitions as a prompt suffix describing each
/// function's name, description, and JSON schema.
pub fn render_tools(tools: &[serde_json::Value]) -> String {
    tools
        .iter()
        .filter_map(|tool| {
            let func = tool.get("function")?;
            let name = func.get("name")?.as_str()?;
            let description = func
                .get("description")
                .and_then(|d| d.as_str())
                .unwrap_or("");
            let parameters = func
                .get("parameters")
                .map(|p| p.to_string())
                .unwrap_or_default();
            Some(format!(
                "- {}: {}\n  Schema: {}",
                name, description, parameters
            ))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Extension(principal): Extension<Principal>,
    Json(payload): Json<ChatCompletionRequest>,
) -> impl IntoResponse {
    let span = tracing::info_span!(
        "chat_completions",
        model = %payload.model,
        stream = payload.stream.unwrap_or(false),
    );
    chat_completions_inner(State(state), principal, Json(payload))
        .instrument(span)
        .await
}

async fn chat_completions_inner(
    State(state): State<Arc<AppState>>,
    principal: Principal,
    Json(payload): Json<ChatCompletionRequest>,
) -> Response {
    if !state.ready.load(std::sync::atomic::Ordering::SeqCst) {
        return ApiError::unavailable("Engine is not ready").into_response();
    }
    tracing::info!(
        model = %payload.model,
        stream = payload.stream.unwrap_or(false),
        "chat_completions request received"
    );

    if payload.model != state.model_name {
        return ApiError::bad_request(format!("Unsupported model: {}", payload.model))
            .into_response();
    }

    if let Some(m) = &payload.messages {
        for msg in m {
            if let MessageContent::MultiModal(items) = &msg.content {
                if items.iter().any(|item| item.image_url.is_some()) {
                    return ApiError::unsupported(
                        "image_url content is not supported on the text-only path",
                    )
                    .into_response();
                }
            }
        }
        if m.len() > state.max_messages {
            return ApiError::bad_request(format!(
                "Too many messages (max {})",
                state.max_messages
            ))
            .into_response();
        }
    }
    if let Some(mt) = payload.max_tokens {
        if mt == 0 || mt > state.max_tokens_cap {
            return ApiError::bad_request(format!(
                "max_tokens must be in 1..={}",
                state.max_tokens_cap
            ))
            .into_response();
        }
    }
    if let Some(t) = payload.temperature {
        if !(0.0..=2.0).contains(&t) {
            return ApiError::bad_request("temperature must be in [0, 2]").into_response();
        }
    }
    if let Some(p) = payload.top_p {
        if !(0.0..=1.0).contains(&p) || p == 0.0 {
            return ApiError::bad_request("top_p must be in (0, 1]").into_response();
        }
    }
    if let Some(pr) = payload.priority {
        if pr > 100 {
            return ApiError::bad_request("priority must be in 0..=100").into_response();
        }
    }
    if let Some(tools) = &payload.tools {
        if tools.len() > 64 {
            return ApiError::bad_request("Too many tools (max 64)").into_response();
        }
    }
    if let Some(rf) = &payload.response_format {
        if rf.format_type != "text" {
            return ApiError::unsupported(format!(
                "response_format {:?} is not supported; constrained decoding is not implemented yet",
                rf.format_type
            ))
            .into_response();
        }
    }
    if let Some(metrics) = &state.metrics {
        metrics
            .requests_by_model
            .with_label_values(&[&state.model_name])
            .inc();
    }

    let prompt_text = match (&payload.prompt, &payload.messages) {
        (Some(p), _) => p.clone(),
        (None, Some(msgs)) => messages_to_prompt(msgs),
        (None, None) => {
            return ApiError::bad_request("Request must include either 'messages' or 'prompt'")
                .into_response();
        }
    };

    if prompt_text.len() > state.max_prompt_bytes {
        return ApiError::bad_request(format!("Prompt exceeds {} bytes", state.max_prompt_bytes))
            .into_response();
    }

    // Fold tool/function definitions into the prompt so the model can
    // emit tool calls. OpenAI-style tools: [{"type": "function",
    // "function": {"name", "description", "parameters"}}].
    let prompt_text = match &payload.tools {
        Some(tools) if !tools.is_empty() => {
            format!(
                "{}\n\nAvailable tools:\n{}",
                prompt_text,
                render_tools(tools)
            )
        }
        _ => prompt_text,
    };

    let prompt_tokens = match &state.tokenizer {
        Some(tok) => match tok.encode(&prompt_text) {
            Ok(ids) if !ids.is_empty() => ids,
            Ok(_) => {
                return ApiError::bad_request("Prompt produced no tokens").into_response();
            }
            Err(e) => {
                return ApiError::bad_request(format!("Failed to encode prompt: {}", e))
                    .into_response();
            }
        },
        None => {
            // No tokenizer configured (e.g. raw development mode): treat each
            // whitespace-separated word as a single token id derived from its hash.
            prompt_text
                .split_whitespace()
                .map(|w| (w.len() as u32) % 50 + 1)
                .collect()
        }
    };

    let (tx, mut rx) = tokio::sync::mpsc::channel::<u32>(state.token_channel_capacity);
    let request_id = rand::random::<u64>();
    let request_max_tokens = payload.max_tokens.unwrap_or(50);

    let request = Request {
        id: request_id,
        prompt_tokens,
        generated_tokens: Vec::new(),
        max_tokens: request_max_tokens,
        is_prefill: true,
        cached_prefix_len: 0,
        prefill_cursor: 0,
        temperature: payload.temperature.unwrap_or(1.0),
        top_p: payload.top_p.unwrap_or(1.0),
        priority: payload.priority.unwrap_or(0),
        token_sender: Some(tx),
        grammar_processor: None,
        owner: principal.0,
        enqueued_at: std::time::Instant::now(),
    };

    // Add request to scheduler
    {
        let mut sched = state.scheduler.lock().await;
        if sched.add_request(request).is_err() {
            if let Some(metrics) = &state.metrics {
                metrics.admission_rejected_total.inc();
            }
            return ApiError::too_many_requests("Engine is at capacity; retry later")
                .into_response();
        }
        if let Some(metrics) = &state.metrics {
            metrics
                .queue_depth
                .set((sched.waiting_queue.len() + sched.running_queue.len()) as f64);
        }
    }
    state.notify.notify_one();

    let model_name = state.model_name.clone();
    let request_id_header = request_id.to_string();

    if payload.stream.unwrap_or(false) {
        let tokenizer = state.tokenizer.clone();
        let timeout = state.request_timeout;
        let max_tokens = request_max_tokens;
        let stream = async_stream::stream! {
            let mut ids: Vec<u32> = Vec::new();
            let mut prev_text = String::new();
            let mut timed_out = false;
            let deadline = tokio::time::Instant::now() + timeout;
            loop {
                let token = match tokio::time::timeout_at(deadline, rx.recv()).await {
                    Ok(Some(token)) => token,
                    Ok(None) => break,
                    Err(_) => {
                        timed_out = true;
                        tracing::warn!(
                            request_id = request_id,
                            "stream timed out after {:?}",
                            timeout
                        );
                        break;
                    }
                };
                ids.push(token);
                let delta = match &tokenizer {
                    Some(tok) => {
                        let text = tok.decode(&ids).unwrap_or_default();
                        let delta = if text.starts_with(&prev_text) {
                            text[prev_text.len()..].to_string()
                        } else {
                            String::new()
                        };
                        prev_text = text;
                        delta
                    }
                    None => format!("token_{}", token),
                };
                let chunk = ChatCompletionStreamResponse {
                    id: format!("chatcmpl-{}", request_id),
                    object: "chat.completion.chunk".to_string(),
                    created: 1677652288,
                    model: model_name.clone(),
                    choices: vec![StreamChoice {
                        index: 0,
                        delta: Delta {
                            content: Some(delta),
                        },
                        finish_reason: None,
                    }],
                };
                yield Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&chunk).unwrap()));
            }
            let finish_reason = if timed_out {
                "timeout"
            } else if ids.len() >= max_tokens {
                "stop"
            } else {
                "cancelled"
            };
            let final_chunk = ChatCompletionStreamResponse {
                id: format!("chatcmpl-{}", request_id),
                object: "chat.completion.chunk".to_string(),
                created: 1677652288,
                model: model_name.clone(),
                choices: vec![StreamChoice {
                    index: 0,
                    delta: Delta { content: None },
                    finish_reason: Some(finish_reason.to_string()),
                }],
            };
            yield Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&final_chunk).unwrap()));
        };

        (
            [(
                axum::http::header::HeaderName::from_static("x-request-id"),
                request_id_header,
            )],
            Sse::new(stream),
        )
            .into_response()
    } else {
        let mut ids: Vec<u32> = Vec::new();
        let deadline = tokio::time::Instant::now() + state.request_timeout;
        loop {
            match tokio::time::timeout_at(deadline, rx.recv()).await {
                Ok(Some(token)) => ids.push(token),
                Ok(None) => break,
                Err(_) => {
                    return ApiError::timeout(format!(
                        "Request timed out after {:?}",
                        state.request_timeout
                    ))
                    .into_response();
                }
            }
        }

        let full_content = match &state.tokenizer {
            Some(tok) => tok.decode(&ids).unwrap_or_else(|_| {
                ids.iter()
                    .map(|t| format!("token_{}", t))
                    .collect::<Vec<_>>()
                    .join("")
            }),
            None => ids
                .iter()
                .map(|t| format!("token_{}", t))
                .collect::<Vec<_>>()
                .join(""),
        };

        let body = Json(ChatCompletionResponse {
            id: format!("chatcmpl-{}", request_id),
            object: "chat.completion".to_string(),
            created: 1677652288,
            model: state.model_name.clone(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: "assistant".to_string(),
                    content: MessageContent::Text(full_content),
                },
                finish_reason: "stop".to_string(),
            }],
        });
        (
            [(
                axum::http::header::HeaderName::from_static("x-request-id"),
                request_id.to_string(),
            )],
            body,
        )
            .into_response()
    }
}

pub async fn cancel_handler(
    State(state): State<Arc<AppState>>,
    Extension(principal): Extension<Principal>,
    Json(payload): Json<CancelRequest>,
) -> impl IntoResponse {
    if !state.ready.load(std::sync::atomic::Ordering::SeqCst) {
        return ApiError::unavailable("Engine is not ready").into_response();
    }
    let mut sched = state.scheduler.lock().await;
    if sched.cancel_request_for(payload.request_id, Some(&principal.0)) {
        if let Some(metrics) = &state.metrics {
            metrics.requests_cancelled_total.inc();
        }
        tracing::info!(request_id = payload.request_id, "request cancelled");
        (StatusCode::OK, "cancelled").into_response()
    } else {
        // Do not reveal whether an unknown ID belongs to another principal.
        ApiError::bad_request(format!("No such request: {}", payload.request_id)).into_response()
    }
}

pub async fn metrics_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match &state.registry {
        Some(registry) => {
            if let Some(metrics) = &state.metrics {
                let sched = state.scheduler.lock().await;
                metrics.cache_hits.set(sched.cache_hits as f64);
                metrics.cache_misses.set(sched.cache_misses as f64);
                metrics
                    .queue_depth
                    .set((sched.waiting_queue.len() + sched.running_queue.len()) as f64);
                metrics.kv_cache_usage.set(sched.kv_cache_usage_percent());
                metrics
                    .prefix_tokens_reused
                    .set(sched.block_manager.prefix_tokens_reused() as f64);
                metrics
                    .cache_evictions_total
                    .set(sched.block_manager.cache_evictions() as f64);
                metrics
                    .kv_allocated_bytes
                    .set(sched.block_manager.allocated_bytes() as f64);
                metrics
                    .kv_peak_allocated_bytes
                    .set(sched.block_manager.peak_allocated_bytes() as f64);
                drop(sched);
            }
            use prometheus::Encoder;
            let mut buffer = Vec::new();
            let encoder = prometheus::TextEncoder::new();
            match encoder.encode(&registry.gather(), &mut buffer) {
                Ok(_) => (
                    StatusCode::OK,
                    [("content-type", prometheus::TEXT_FORMAT)],
                    String::from_utf8(buffer).unwrap_or_default(),
                )
                    .into_response(),
                Err(e) => {
                    ApiError::internal(format!("Failed to encode metrics: {}", e)).into_response()
                }
            }
        }
        None => ApiError::unavailable("Metrics registry not configured").into_response(),
    }
}

pub async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "created": 1677652288u64,
            "owned_by": "kyro",
        }]
    }))
}

pub fn app(state: Arc<AppState>) -> Router {
    let protected = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/cancel", post(cancel_handler))
        .route("/v1/models", get(list_models))
        .route("/metrics", get(metrics_handler))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth));

    let public = Router::new()
        .route("/health", get(|| async { "OK" }))
        .route(
            "/ready",
            get(|State(state): State<Arc<AppState>>| async move {
                use std::sync::atomic::Ordering::SeqCst;
                if state.ready.load(SeqCst) {
                    (StatusCode::OK, "ready").into_response()
                } else {
                    (StatusCode::SERVICE_UNAVAILABLE, "not ready").into_response()
                }
            }),
        );

    public.merge(protected).with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_tools_includes_name_description_and_schema() {
        let tools = serde_json::from_str::<Vec<serde_json::Value>>(
            r#"[{"type": "function", "function": {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }}]"#,
        )
        .unwrap();
        let rendered = render_tools(&tools);
        assert!(rendered.contains("get_weather"));
        assert!(rendered.contains("Get current weather"));
        assert!(rendered.contains("Schema:"));
        assert!(rendered.contains("properties"));
    }

    #[test]
    fn render_tools_skips_malformed_entries() {
        let tools = serde_json::from_str::<Vec<serde_json::Value>>(
            r#"[{"type": "function"}, {"not": "a tool"}, {"function": {"name": "ok"}}]"#,
        )
        .unwrap();
        let rendered = render_tools(&tools);
        assert!(rendered.contains("ok"));
        assert!(!rendered.contains("not"));
    }

    #[test]
    fn render_tools_empty_list_is_empty() {
        assert_eq!(render_tools(&[]), "");
    }

    #[test]
    fn messages_to_prompt_renders_roles() {
        let messages = vec![
            Message {
                role: "user".into(),
                content: MessageContent::Text("hi".into()),
            },
            Message {
                role: "assistant".into(),
                content: MessageContent::Text("hello".into()),
            },
        ];
        let prompt = messages_to_prompt(&messages);
        assert!(prompt.contains("user: hi"));
        assert!(prompt.contains("assistant: hello"));
    }
}
