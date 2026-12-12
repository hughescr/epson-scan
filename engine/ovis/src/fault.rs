//! Faults injected into speculative decoding by this crate's own tests.
//!
//! Speculative decoding is an optimisation: whatever goes wrong in it, a page
//! must come out as plain decoding reads it. The tests set these faults on
//! their own thread ([`set`], `cfg(test)` only) and check exactly that. In
//! any other build [`get`] returns [`Faults::NONE`], a constant, and the
//! checks compile away.

/// The faults of one job: each `None` or `false` is off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Faults {
    /// The tokenizer of live proposals does not load.
    pub tokenizer: bool,
    /// Allocating the slots or decode buffers sized for live verify rounds
    /// fails.
    pub live_alloc: bool,
    /// Indexing the hint of the page with this input index panics.
    pub hint: Option<usize>,
    /// The drafter of the decoder row with this id panics in `propose` once
    /// the row holds at least this many tokens.
    pub propose: Option<(usize, usize)>,
    /// As `propose`, in `commit`.
    pub commit: Option<(usize, usize)>,
}

impl Faults {
    /// No fault.
    pub const NONE: Faults = Faults { tokenizer: false, live_alloc: false, hint: None, propose: None, commit: None };

    /// Panics (an injected drafter fault) if `at` names row `id` with `len` tokens.
    pub fn drafter(at: Option<(usize, usize)>, id: usize, len: usize) {
        if at.is_some_and(|(row, from)| row == id && len >= from) {
            panic!("injected drafter fault");
        }
    }
}

#[cfg(test)]
thread_local! {
    static FAULTS: std::cell::Cell<Faults> = const { std::cell::Cell::new(Faults::NONE) };
}

/// The faults set on this thread (tests), else none.
#[inline]
pub(crate) fn get() -> Faults {
    #[cfg(test)]
    {
        FAULTS.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        Faults::NONE
    }
}

/// Sets this thread's faults (tests only).
#[cfg(test)]
pub(crate) fn set(f: Faults) {
    FAULTS.with(|c| c.set(f));
}
