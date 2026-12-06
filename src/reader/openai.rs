//! An OpenAI-compatible chat server as a [`Reader`] (LM Studio and friends).
//!
//! One call is one `POST <base-url>/chat/completions` with `temperature: 0`
//! and one user message holding two parts: the page image as an `image_url`
//! data URL, and the text prompt ([`prompt_for`]: the bare `OCR:` for a model
//! whose id contains `paddleocr`, the documented
//! [`OVISOCR2_PROMPT`](super::OVISOCR2_PROMPT) for `ovisocr`, the
//! [`INSTRUCTION`](super::INSTRUCTION) otherwise). The reply's `choices[0].message.content` is the transcription.
//!
//! Plain HTTP only: the client is built without TLS (see `Cargo.toml`), and
//! it ignores proxy environment variables so that a request to a local server
//! cannot be sent through some other host. The whole call, connect to last
//! byte, has one deadline.

use std::io::ErrorKind;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

use super::{DEFAULT_TIMEOUT, ReadError, Reader, Scope, prompt_for};

/// How much of an error response's body is kept in [`ReadError::Http`].
const BODY_EXCERPT: usize = 500;

/// A reader backed by an OpenAI-compatible server.
#[derive(Debug, Clone)]
pub struct OpenAiReader {
    base_url: String,
    model: String,
    timeout: Duration,
    name: String,
    scope: Scope,
}

impl OpenAiReader {
    /// A reader for `model` at `base_url` (such as `http://127.0.0.1:1234/v1`,
    /// without a trailing `/chat/completions`) with [`DEFAULT_TIMEOUT`] and
    /// the model's default [`Scope`].
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        let base_url = base_url.into();
        let model = model.into();
        Self {
            name: format!("openai:{base_url}#{model}"),
            scope: Scope::default_for_model(&model),
            base_url,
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

    fn request_body(&self, image: &[u8], media_type: &str) -> String {
        json!({
            "model": self.model,
            "temperature": 0,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:{media_type};base64,{}", STANDARD.encode(image)),
                        },
                    },
                    {"type": "text", "text": prompt_for(&self.model)},
                ],
            }],
        })
        .to_string()
    }

    fn transport_error(&self, error: &ureq::Error) -> ReadError {
        match error {
            ureq::Error::Timeout(_) => ReadError::Timeout(self.timeout),
            ureq::Error::Io(e)
                if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) =>
            {
                ReadError::Timeout(self.timeout)
            }
            other => ReadError::Transport(other.to_string()),
        }
    }
}

/// The message text of a chat completion reply.
fn message_text(reply: &str) -> Result<String, ReadError> {
    let json: Value = serde_json::from_str(reply)
        .map_err(|e| ReadError::Malformed(format!("the body is not JSON ({e})")))?;
    let content = json
        .pointer("/choices/0/message/content")
        .ok_or_else(|| ReadError::Malformed("no choices[0].message.content".to_owned()))?;
    match content {
        Value::String(text) => Ok(text.clone()),
        // Some servers return a list of typed parts.
        Value::Array(parts) => Ok(parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n")),
        _ => Err(ReadError::Malformed(
            "message.content is neither text nor a list of parts".to_owned(),
        )),
    }
}

fn excerpt(body: &str) -> String {
    let mut end = body.len().min(BODY_EXCERPT);
    while !body.is_char_boundary(end) {
        end -= 1;
    }
    body[..end].to_owned()
}

impl Reader for OpenAiReader {
    fn name(&self) -> &str {
        &self.name
    }

    fn scope(&self) -> Scope {
        self.scope
    }

    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(self.timeout))
            .http_status_as_error(false)
            .proxy(None)
            .build()
            .into();
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let mut response = agent
            .post(&url)
            .header("Content-Type", "application/json")
            .send(self.request_body(image, media_type))
            .map_err(|e| self.transport_error(&e))?;
        let status = response.status().as_u16();
        let body = response
            .body_mut()
            .read_to_string()
            .map_err(|e| self.transport_error(&e))?;
        if status != 200 {
            return Err(ReadError::Http {
                status,
                body: excerpt(&body),
            });
        }
        message_text(&body)
    }
}
