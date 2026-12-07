//! A scripted model for the tests: no process, no network.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::NameModel;
use crate::reader::{MultiRequest, ReadError, Reader};

/// One request the fake model was asked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Seen {
    pub system: String,
    pub text: String,
    pub images: usize,
}

/// A model that gives its scripted answers in order, and records what it was
/// asked. With the script used up it fails.
pub(crate) struct Scripted {
    answers: Mutex<VecDeque<Result<String, ReadError>>>,
    seen: Mutex<Vec<Seen>>,
    /// Set when it is asked (a stop that arrives during naming).
    raises: Mutex<Option<Arc<AtomicBool>>>,
}

impl Scripted {
    pub(crate) fn new(answers: Vec<Result<String, ReadError>>) -> Arc<Self> {
        Arc::new(Self {
            answers: Mutex::new(answers.into()),
            seen: Mutex::new(Vec::new()),
            raises: Mutex::new(None),
        })
    }

    /// Set `flag` whenever this model is asked.
    pub(crate) fn raising(self: &Arc<Self>, flag: Arc<AtomicBool>) {
        *self.raises.lock().unwrap() = Some(flag);
    }

    /// A model that answers `reply` once.
    pub(crate) fn answering(reply: &str) -> Arc<Self> {
        Self::new(vec![Ok(reply.to_owned())])
    }

    /// A model that answers `{"title": <title>}` once.
    pub(crate) fn titling(title: &str) -> Arc<Self> {
        Self::answering(&serde_json::json!({ "title": title }).to_string())
    }

    /// How many requests it has been asked.
    pub(crate) fn calls(&self) -> usize {
        self.seen.lock().unwrap().len()
    }

    /// Every request it has been asked.
    pub(crate) fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }

    /// A namer that asks this model.
    pub(crate) fn namer(self: &Arc<Self>) -> NameModel {
        NameModel::new(Box::new(Handle(Arc::clone(self))))
    }
}

struct Handle(Arc<Scripted>);

impl Reader for Handle {
    fn name(&self) -> &'static str {
        "fake:namer"
    }

    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Err(ReadError::Protocol("the namer reads no image".to_owned()))
    }

    fn ask(&self, request: &MultiRequest<'_>) -> Result<String, ReadError> {
        self.0.seen.lock().unwrap().push(Seen {
            system: request.system.to_owned(),
            text: request.text.to_owned(),
            images: request.images.len(),
        });
        if let Some(flag) = self.0.raises.lock().unwrap().as_ref() {
            flag.store(true, Ordering::SeqCst);
        }
        self.0
            .answers
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Err(ReadError::Protocol("the script is used up".to_owned())))
    }
}
