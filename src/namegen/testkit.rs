//! A scripted model for the tests: no process, no network.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::NameModel;
use super::apple::{Answer, Availability, Bridge, BridgeError, Request, Unavailable};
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

/// What the fake Apple bridge was asked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SeenApple {
    pub instructions: String,
    pub head: String,
    pub text: String,
    pub tail: String,
    pub budget: u64,
    /// The request's naming deadline, if it had one.
    pub deadline: Option<Instant>,
    /// The picture the request carried, if any.
    pub image: Option<PathBuf>,
    /// The size of that picture's file while the request was made, if it
    /// could be read.
    pub image_bytes: Option<u64>,
}

/// A fake Apple bridge: it reports a fixed availability, gives its scripted
/// answers in order and records what it was asked. With the script used up
/// it fails.
pub(crate) struct FakeBridge {
    availability: Availability,
    answers: Mutex<VecDeque<Result<Answer, BridgeError>>>,
    seen: Mutex<Vec<SeenApple>>,
    /// How long each request takes before it answers; a request whose
    /// naming deadline comes first times out then, as the real one does.
    delay: Mutex<Duration>,
    /// How long the next requests take, in order, before `delay` applies.
    delays: Mutex<VecDeque<Duration>>,
}

impl FakeBridge {
    pub(crate) fn new(
        availability: Availability,
        answers: Vec<Result<Answer, BridgeError>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            availability,
            answers: Mutex::new(answers.into()),
            seen: Mutex::new(Vec::new()),
            delay: Mutex::new(Duration::ZERO),
            delays: Mutex::new(VecDeque::new()),
        })
    }

    /// Each request takes `delay` from now on.
    pub(crate) fn taking(self: &Arc<Self>, delay: Duration) {
        *self.delay.lock().unwrap() = delay;
    }

    /// The next requests take `delays`, in order.
    pub(crate) fn taking_each(self: &Arc<Self>, delays: Vec<Duration>) {
        *self.delays.lock().unwrap() = delays.into();
    }

    /// An available model that titles once.
    pub(crate) fn titling(title: &str) -> Arc<Self> {
        Self::new(
            Availability::Available {
                context_tokens: 8192,
            },
            vec![Ok(answer(title))],
        )
    }

    /// A model that is unavailable for `why`: every request says so.
    pub(crate) fn unavailable(why: &Unavailable) -> Arc<Self> {
        Self::new(
            Availability::Unavailable(why.clone()),
            vec![Err(BridgeError::Unavailable(why.clone())); 8],
        )
    }

    /// An available model whose requests fail with `error`.
    pub(crate) fn failing(error: BridgeError) -> Arc<Self> {
        Self::new(
            Availability::Available {
                context_tokens: 8192,
            },
            vec![Err(error)],
        )
    }

    pub(crate) fn calls(&self) -> usize {
        self.seen.lock().unwrap().len()
    }

    pub(crate) fn seen(&self) -> Vec<SeenApple> {
        self.seen.lock().unwrap().clone()
    }

    /// A namer that asks this bridge.
    pub(crate) fn namer(self: &Arc<Self>) -> NameModel {
        NameModel::apple(Box::new(BridgeHandle(Arc::clone(self))))
    }
}

/// An answer with `title` and typical figures.
pub(crate) fn answer(title: &str) -> Answer {
    Answer {
        title: title.to_owned(),
        context_tokens: 8192,
        prompt_tokens: 600,
        cut: false,
        kept: None,
    }
}

thread_local! {
    /// The fake that `namegen::build` uses for `apple` on this thread.
    static INSTALLED: std::cell::RefCell<Option<Arc<FakeBridge>>> =
        const { std::cell::RefCell::new(None) };
}

/// While it lives, `namegen::build` on this thread gives the `apple` model a
/// fake bridge instead of the helper beside the executable: the real
/// configuration and command-line paths reach the fake.
pub(crate) struct InstalledBridge;

impl Drop for InstalledBridge {
    fn drop(&mut self) {
        INSTALLED.with(|i| *i.borrow_mut() = None);
    }
}

/// Make `namegen::build` on this thread use `bridge` for `apple` until the
/// guard drops.
pub(crate) fn install_bridge(bridge: &Arc<FakeBridge>) -> InstalledBridge {
    INSTALLED.with(|i| *i.borrow_mut() = Some(Arc::clone(bridge)));
    InstalledBridge
}

/// The fake installed on this thread, as a bridge.
pub(crate) fn installed_bridge() -> Option<Box<dyn Bridge>> {
    INSTALLED.with(|i| {
        i.borrow()
            .as_ref()
            .map(|b| Box::new(BridgeHandle(Arc::clone(b))) as Box<dyn Bridge>)
    })
}

struct BridgeHandle(Arc<FakeBridge>);

impl Bridge for BridgeHandle {
    fn check(&self) -> Availability {
        self.0.availability.clone()
    }

    fn name(
        &self,
        request: &Request<'_>,
        _stop: Option<&AtomicBool>,
    ) -> Result<Answer, BridgeError> {
        self.0.seen.lock().unwrap().push(SeenApple {
            instructions: request.instructions.to_owned(),
            head: request.head.to_owned(),
            text: request.text.to_owned(),
            tail: request.tail.to_owned(),
            budget: request.budget,
            deadline: request.deadline,
            image: request.image.map(Path::to_path_buf),
            image_bytes: request
                .image
                .and_then(|path| std::fs::metadata(path).ok())
                .map(|meta| meta.len()),
        });
        // Each request uses up its scripted answer, even one that times out.
        let answer = self
            .0
            .answers
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(Err(BridgeError::Failed));
        let next = self.0.delays.lock().unwrap().pop_front();
        let delay = next.unwrap_or_else(|| *self.0.delay.lock().unwrap());
        if !delay.is_zero() {
            let start = Instant::now();
            match request.deadline {
                Some(deadline) if deadline < start + delay => {
                    std::thread::sleep(deadline.saturating_duration_since(start));
                    return Err(BridgeError::Timeout(
                        deadline.saturating_duration_since(start),
                    ));
                }
                _ => std::thread::sleep(delay),
            }
        }
        answer
    }
}
