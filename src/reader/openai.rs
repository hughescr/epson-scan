//! An OpenAI-compatible chat server as a [`Reader`] (LM Studio and friends).
//!
//! One call is one `POST <base-url>/chat/completions` with `temperature: 0`
//! and one user message holding two parts: the page image as an `image_url`
//! data URL, and the text prompt ([`prompt_for`]: the bare `OCR:` for a model
//! whose id contains `paddleocr`, the documented
//! [`OVISOCR2_PROMPT`](super::OVISOCR2_PROMPT) for `ovisocr`, the
//! [`INSTRUCTION`](super::INSTRUCTION) otherwise). The reply's `choices[0].message.content` is the transcription.
//!
//! [`Reader::ask`] (the dispute tiebreaker) is the same request with one
//! `image_url` part per image, in order, and then the caller's text part; the
//! reply is checked in the same way. The caller's fixed instructions
//! ([`MultiRequest::system`](super::MultiRequest::system)) are a `system`
//! message before the user message (none, if empty), so page text, which is in
//! the user message only, is never in the system role.
//!
//! The base URL is an already-parsed [`Endpoint`], never a string handed to
//! the HTTP client, and the endpoint is built by appending path segments (see
//! [`super::endpoint`]).
//!
//! # What counts as a reply
//!
//! The status is read first. Anything but 200 is [`ReadError::Http`] with a
//! bounded, lossily decoded excerpt of the body (never the whole body, and an
//! undecodable one is no failure of its own). A 200 body is read up to
//! [`MAX_REPLY`] bytes ([`ReadError::TooLarge`] beyond) and must be valid
//! UTF-8 and JSON. `choices[0].finish_reason`, when present and not null,
//! must be `stop`; any other value (`length` above all) means the text is cut
//! off or withheld and is [`ReadError::Truncated`]. The content is a string
//! (an empty one is an empty transcription, allowed only when it is present)
//! or a list of parts of which at least one has text; anything else is
//! [`ReadError::Malformed`].
//!
//! Plain HTTP only: the client is built without TLS (see `Cargo.toml`), it
//! ignores proxy environment variables so that a request to a local server
//! cannot be sent through some other host, and it follows no redirects (a 3xx
//! is reported as an HTTP error, so the image is never re-posted elsewhere).
//! The whole call has one deadline: it starts before the request body (the
//! base64 of the images) is built, a call whose deadline has passed by the end
//! of the build sends nothing, and the HTTP client gets only the time left.

use std::io::{ErrorKind, Read};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

use super::endpoint::Endpoint;
use super::{DEFAULT_TIMEOUT, Deadline, MultiRequest, ReadError, Reader, Scope, prompt_for};

/// How much of an error response's body is kept in [`ReadError::Http`].
const BODY_EXCERPT: usize = 500;

/// The largest successful reply body accepted, in bytes. A transcription
/// worth aligning is under 1 MiB; the rest is JSON framing and slack.
pub const MAX_REPLY: u64 = 16 * 1024 * 1024;

/// A reader backed by an OpenAI-compatible server.
#[derive(Debug, Clone)]
pub struct OpenAiReader {
    endpoint: Endpoint,
    model: String,
    timeout: Duration,
    name: String,
    scope: Scope,
}

impl OpenAiReader {
    /// A reader for `model` at `endpoint` (such as `http://127.0.0.1:1234/v1`,
    /// without `/chat/completions`) with [`DEFAULT_TIMEOUT`] and the model's
    /// default [`Scope`].
    pub fn new(endpoint: Endpoint, model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            name: format!("openai:{endpoint}#{model}"),
            scope: Scope::default_for_model(&model),
            endpoint,
            model,
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// The same reader with another scope.
    #[must_use]
    pub fn with_scope(mut self, scope: Scope) -> Self {
        self.scope = scope;
        self
    }

    /// The same reader with another timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// The same reader under another report label.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Where the server is.
    #[must_use]
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// The model id sent in the request.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The deadline of one call.
    #[must_use]
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    fn request_body(&self, image: &[u8], media_type: &str) -> String {
        json!({
            "model": self.model,
            "temperature": 0,
            "messages": [{
                "role": "user",
                "content": [
                    image_part(image, media_type),
                    {"type": "text", "text": prompt_for(&self.model)},
                ],
            }],
        })
        .to_string()
    }

    /// The body of a multi-image question: a system message with the fixed
    /// instructions (if the request has any), then one user message with one
    /// `image_url` part per image, in order, and then the text.
    fn multi_request_body(&self, request: &MultiRequest<'_>) -> String {
        let mut content: Vec<Value> = request
            .images
            .iter()
            .map(|image| image_part(image.bytes, image.media_type))
            .collect();
        content.push(json!({"type": "text", "text": request.text}));
        let mut messages = Vec::new();
        if !request.system.is_empty() {
            messages.push(json!({"role": "system", "content": request.system}));
        }
        messages.push(json!({"role": "user", "content": content}));
        json!({
            "model": self.model,
            "temperature": 0,
            "messages": messages,
        })
        .to_string()
    }

    /// POST `body` and return the message text of the reply, under the one
    /// deadline, the status check, the size cap and the finish-reason check
    /// that apply to every call. `deadline` was started before `body` was
    /// built: with no time left nothing is sent, and the client is given only
    /// what is left.
    fn exchange(&self, body: String, deadline: Deadline) -> Result<String, ReadError> {
        let remaining = deadline.remaining()?;
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(remaining))
            .http_status_as_error(false)
            .max_redirects(0)
            .proxy(None)
            .build()
            .into();
        let mut response = agent
            .post(&self.endpoint.chat_completions_url())
            .header("Content-Type", "application/json")
            .send(body)
            .map_err(|e| self.transport_error(&e))?;
        let status = response.status().as_u16();
        if status != 200 {
            return Err(ReadError::Http {
                status,
                body: excerpt(response.body_mut()),
            });
        }
        let bytes = response
            .body_mut()
            .with_config()
            .limit(MAX_REPLY)
            .read_to_vec()
            .map_err(|e| self.transport_error(&e))?;
        let body = String::from_utf8(bytes)
            .map_err(|_| ReadError::Malformed("the body is not valid UTF-8".to_owned()))?;
        message_text(&body)
    }

    fn transport_error(&self, error: &ureq::Error) -> ReadError {
        match error {
            ureq::Error::Timeout(_) => ReadError::Timeout(self.timeout),
            ureq::Error::Io(e)
                if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) =>
            {
                ReadError::Timeout(self.timeout)
            }
            ureq::Error::BodyExceedsLimit(_) => ReadError::TooLarge(MAX_REPLY),
            other => ReadError::Transport(other.to_string()),
        }
    }
}

/// The message text of a chat completion reply.
fn message_text(reply: &str) -> Result<String, ReadError> {
    let json: Value = serde_json::from_str(reply)
        .map_err(|e| ReadError::Malformed(format!("the body is not JSON ({e})")))?;
    match json.pointer("/choices/0/finish_reason") {
        None | Some(Value::Null) => {}
        Some(Value::String(reason)) if reason == "stop" => {}
        Some(other) => {
            let reason = other
                .as_str()
                .map_or_else(|| other.to_string(), str::to_owned);
            return Err(ReadError::Truncated(reason));
        }
    }
    let content = json
        .pointer("/choices/0/message/content")
        .ok_or_else(|| ReadError::Malformed("no choices[0].message.content".to_owned()))?;
    match content {
        Value::String(text) => Ok(text.clone()),
        // Some servers return a list of typed parts.
        Value::Array(parts) => {
            let texts: Vec<&str> = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect();
            if texts.is_empty() {
                Err(ReadError::Malformed(
                    "message.content is a list with no text in it".to_owned(),
                ))
            } else {
                Ok(texts.join("\n"))
            }
        }
        _ => Err(ReadError::Malformed(
            "message.content is neither text nor a list of parts".to_owned(),
        )),
    }
}

/// Up to [`BODY_EXCERPT`] bytes from the start of an error body, decoded
/// lossily; whatever goes wrong while reading it just ends the excerpt.
fn excerpt(body: &mut ureq::Body) -> String {
    let mut kept = Vec::new();
    let _ = body
        .as_reader()
        .take(BODY_EXCERPT as u64)
        .read_to_end(&mut kept);
    String::from_utf8_lossy(&kept).into_owned()
}

impl Reader for OpenAiReader {
    fn name(&self) -> &str {
        &self.name
    }

    fn scope(&self) -> Scope {
        self.scope
    }

    fn identity(&self) -> String {
        format!("openai:{}#{}", self.endpoint.identity(), self.model)
    }

    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        let deadline = Deadline::start(self.timeout);
        self.exchange(self.request_body(image, media_type), deadline)
    }

    fn ask(&self, request: &MultiRequest<'_>) -> Result<String, ReadError> {
        let deadline = Deadline::start(self.timeout);
        self.exchange(self.multi_request_body(request), deadline)
    }
}

/// One `image_url` content part holding the image as a data URL.
fn image_part(image: &[u8], media_type: &str) -> Value {
    json!({
        "type": "image_url",
        "image_url": {
            "url": format!("data:{media_type};base64,{}", STANDARD.encode(image)),
        },
    })
}
