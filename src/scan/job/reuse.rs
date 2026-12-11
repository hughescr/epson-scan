//! Vision's pages of the sides the blank check read, for the pipeline: a
//! kept side the check read is not read again. The pages are keyed by the
//! SHA-256 of the bytes Vision read, so the pipeline's first pass (the sides
//! as scanned) finds them, and anything else it asks about (a page turned by
//! the orientation step, or a page with its show-through painted out, whose
//! bytes differ from its side's) goes to Vision.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::pipeline::cli::Recognize;
use crate::vision::{self, VisionError};

/// The SHA-256 of a side's bytes.
pub(super) type Digest = [u8; 32];

/// The SHA-256 of `bytes`.
pub(super) fn digest(bytes: &[u8]) -> Digest {
    let mut out = [0_u8; 32];
    out.copy_from_slice(ring::digest::digest(&ring::digest::SHA256, bytes).as_ref());
    out
}

/// The pages the blank check read, by the digest of their bytes. A page is
/// handed over once: [`Read::recognize`] takes it out, so its memory goes
/// with the pipeline's raw pass that used it.
#[derive(Default)]
pub(super) struct Read {
    /// Per digest, the pages read from bytes of that digest (more than one
    /// when two sides have identical bytes and both were read). A `Mutex`
    /// because [`Read::recognize`] takes `&self`; it is never held while
    /// Vision is asked.
    pages: Mutex<HashMap<Digest, Vec<vision::Page>>>,
}

impl Read {
    fn lock(&self) -> MutexGuard<'_, HashMap<Digest, Vec<vision::Page>>> {
        self.pages.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Counts only: a page is document text.
impl fmt::Debug for Read {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pages: usize = self.lock().values().map(Vec::len).sum();
        f.debug_struct("Read").field("pages", &pages).finish()
    }
}

impl FromIterator<(Digest, vision::Page)> for Read {
    fn from_iter<I: IntoIterator<Item = (Digest, vision::Page)>>(iter: I) -> Self {
        let mut pages: HashMap<Digest, Vec<vision::Page>> = HashMap::new();
        for (digest, page) in iter {
            pages.entry(digest).or_default().push(page);
        }
        Self {
            pages: Mutex::new(pages),
        }
    }
}

fn too_few() -> Result<vision::Page, VisionError> {
    Err(VisionError::Request(
        "the recogniser returned too few pages".to_owned(),
    ))
}

/// A run of this many images or more still to read, next to each other, is
/// read as it lies (a slice of the caller's images, nothing copied): enough
/// to keep Vision's workers busy.
const LONG_RUN: usize = 2 * vision::DEFAULT_WORKERS;

/// The most images still to read that lie apart (shorter runs) copied into
/// one call: so many runs of one image cost one call, not one call each,
/// and the copies held at once stay bounded.
const COPIED_BATCH: usize = 8;

impl Read {
    /// One result per image of `images`, in order: the page read before
    /// where there is one, else `recognize`'s. With nothing read before,
    /// `recognize` answers as it is.
    ///
    /// A page read before is **handed over once**: it is taken out of this
    /// `Read` for the first image with its digest, so a second image with
    /// the same bytes (two identical sides with one page read between them,
    /// or the same call made again) goes to Vision, never to a page that
    /// was already used; two pages read from identical bytes serve two
    /// images.
    ///
    /// The images that still need reading are asked of `recognize` in
    /// batches: a run of at least [`LONG_RUN`] of them next to each other,
    /// or all of `images`, as it lies (a slice of `images`, nothing copied),
    /// and the shorter runs, which lie between
    /// pages read before, copied together into calls of at most
    /// [`COPIED_BATCH`] images (the copies of one call are held at once,
    /// never a second copy of every image).
    pub(super) fn recognize(
        &self,
        images: &[Vec<u8>],
        recognize: Recognize<'_>,
    ) -> Vec<Result<vision::Page, VisionError>> {
        let mut out: Vec<Option<Result<vision::Page, VisionError>>> = {
            let mut pages = self.lock();
            if pages.is_empty() {
                drop(pages);
                return recognize(images);
            }
            images
                .iter()
                .map(|image| {
                    let key = digest(image);
                    let page = pages.get_mut(&key).and_then(Vec::pop);
                    if pages.get(&key).is_some_and(Vec::is_empty) {
                        pages.remove(&key);
                    }
                    page.map(Ok)
                })
                .collect()
        };
        // The short runs' images waiting to be copied into one call.
        let mut pending: Vec<usize> = Vec::new();
        let flush = |pending: &mut Vec<usize>, out: &mut [Option<_>]| {
            if pending.is_empty() {
                return;
            }
            let batch: Vec<Vec<u8>> = pending.iter().map(|&i| images[i].clone()).collect();
            let mut fresh = recognize(&batch).into_iter();
            for &i in pending.iter() {
                out[i] = Some(fresh.next().unwrap_or_else(too_few));
            }
            pending.clear();
        };
        let mut at = 0;
        while at < out.len() {
            if out[at].is_some() {
                at += 1;
                continue;
            }
            let end = out[at..]
                .iter()
                .position(Option::is_some)
                .map_or(out.len(), |run| at + run);
            if end - at >= LONG_RUN || end - at == out.len() {
                let mut fresh = recognize(&images[at..end]).into_iter();
                for slot in &mut out[at..end] {
                    *slot = Some(fresh.next().unwrap_or_else(too_few));
                }
            } else {
                if pending.len() + (end - at) > COPIED_BATCH {
                    flush(&mut pending, &mut out);
                }
                pending.extend(at..end);
            }
            at = end;
        }
        flush(&mut pending, &mut out);
        out.into_iter()
            .map(|result| result.unwrap_or_else(too_few))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Read, digest};
    use crate::scan::testkit::vision_page;
    use crate::vision::{self, VisionError};
    use std::cell::RefCell;

    // No assertion here may print page text or image bytes: they are page
    // content. Failures carry counts, positions and booleans only.

    /// What each call of the recogniser was given: the address and length
    /// of the slice (so a test can tell which images, and that none was
    /// copied).
    type Calls = RefCell<Vec<(usize, usize)>>;

    /// A recogniser that answers with a page whose one line is the image's
    /// bytes as text, and notes what it was given.
    fn echo(calls: &Calls) -> impl Fn(&[Vec<u8>]) -> Vec<Result<vision::Page, VisionError>> + '_ {
        move |images: &[Vec<u8>]| {
            calls
                .borrow_mut()
                .push((images.as_ptr() as usize, images.len()));
            images
                .iter()
                .map(|i| Ok(vision_page(10, 10, &[&String::from_utf8_lossy(i)])))
                .collect()
        }
    }

    /// The first line of each page, or `None` for an error.
    fn texts(pages: &[Result<vision::Page, VisionError>]) -> Vec<Option<String>> {
        pages
            .iter()
            .map(|p| p.as_ref().ok().map(|p| p.lines[0].text.clone()))
            .collect()
    }

    fn at(images: &[Vec<u8>], index: usize) -> usize {
        images[index..].as_ptr() as usize
    }

    #[test]
    fn pages_read_before_are_not_read_again_and_the_rest_are_read_in_batches() {
        let read: Read = [(digest(b"two"), vision_page(10, 10, &["stored"]))]
            .into_iter()
            .collect();
        let calls = Calls::default();
        let recognize = echo(&calls);
        let images = [b"one".to_vec(), b"two".to_vec(), b"three".to_vec()];
        let pages = read.recognize(&images, &recognize);
        let got = texts(&pages);
        assert!(
            got == [
                Some("one".to_owned()),
                Some("stored".to_owned()),
                Some("three".to_owned())
            ],
            "the pages are not the stored one between the two read"
        );
        // Two short runs (one image each) apart: one call of both, copies.
        let asked = calls.borrow().clone();
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].1, 2);
        assert!(asked[0].0 != at(&images, 0) && asked[0].0 != at(&images, 2));

        // A long run of images between hits is one call on a slice of the
        // caller's images: nothing is copied.
        let read: Read = [(digest(b"one"), vision_page(10, 10, &["stored"]))]
            .into_iter()
            .collect();
        calls.borrow_mut().clear();
        let images: Vec<Vec<u8>> = (0..=super::LONG_RUN)
            .map(|k| {
                if k == 0 {
                    b"one".to_vec()
                } else {
                    vec![b'a'; k]
                }
            })
            .collect();
        let pages = read.recognize(&images, &recognize);
        assert_eq!(pages.len(), images.len());
        assert_eq!(*calls.borrow(), [(at(&images, 1), super::LONG_RUN)]);

        // Many short runs: calls of at most `COPIED_BATCH` images, not one
        // a run.
        let hits: Vec<Vec<u8>> = (0..20).map(|k| vec![b'h'; k + 1]).collect();
        let read: Read = hits
            .iter()
            .map(|h| (digest(h), vision_page(10, 10, &["stored"])))
            .collect();
        calls.borrow_mut().clear();
        let images: Vec<Vec<u8>> = hits
            .iter()
            .enumerate()
            .flat_map(|(k, h)| [h.clone(), vec![b'm'; k + 1]])
            .collect();
        let pages = read.recognize(&images, &recognize);
        assert_eq!(pages.len(), 40);
        let sizes: Vec<usize> = calls.borrow().iter().map(|&(_, n)| n).collect();
        assert_eq!(sizes, [8, 8, 4]);
        let images = [
            b"one".to_vec(),
            b"two".to_vec(),
            b"three".to_vec(),
            b"four".to_vec(),
        ];
        let read: Read = [(digest(b"one"), vision_page(10, 10, &["stored"]))]
            .into_iter()
            .collect();

        // Nothing read before: the recogniser is given all of the images,
        // as they are, once.
        calls.borrow_mut().clear();
        let none = Read::default();
        let pages = none.recognize(&images, &recognize);
        assert_eq!(pages.len(), 4);
        assert_eq!(*calls.borrow(), [(at(&images, 0), 4)]);
        // Pages read, but none of these images: all of them, once.
        calls.borrow_mut().clear();
        let pages = read.recognize(&images[1..], &recognize);
        assert_eq!(pages.len(), 3);
        assert_eq!(*calls.borrow(), [(at(&images, 1), 3)]);
    }

    #[test]
    fn all_of_the_images_read_before_ask_vision_nothing() {
        let read: Read = [(digest(b"two"), vision_page(10, 10, &["stored"]))]
            .into_iter()
            .collect();
        let calls = Calls::default();
        let recognize = echo(&calls);
        let pages = read.recognize(&[b"two".to_vec()], &recognize);
        assert!(
            texts(&pages) == [Some("stored".to_owned())],
            "not the stored page"
        );
        assert!(calls.borrow().is_empty());
        // No images at all: nothing to ask either.
        let read: Read = [(digest(b"two"), vision_page(10, 10, &["stored"]))]
            .into_iter()
            .collect();
        assert!(read.recognize(&[], &recognize).is_empty());
        assert!(calls.borrow().is_empty());
    }

    #[test]
    fn a_page_is_handed_over_once_and_a_second_ask_for_the_same_bytes_goes_to_vision() {
        let read: Read = [(digest(b"two"), vision_page(10, 10, &["stored"]))]
            .into_iter()
            .collect();
        let calls = Calls::default();
        let recognize = echo(&calls);
        let first = read.recognize(&[b"two".to_vec()], &recognize);
        assert!(
            texts(&first) == [Some("stored".to_owned())],
            "not the stored page"
        );
        assert!(calls.borrow().is_empty());
        // The same bytes asked about again (a retry): the entry is gone.
        assert!(
            format!("{read:?}").contains("pages: 0"),
            "the page was kept"
        );
        let again = read.recognize(&[b"two".to_vec()], &recognize);
        assert!(
            texts(&again) == [Some("two".to_owned())],
            "not Vision's page"
        );
        assert_eq!(calls.borrow().len(), 1);
    }

    #[test]
    fn two_identical_sides_with_one_page_read_get_it_once_and_the_other_goes_to_vision() {
        let read: Read = [(digest(b"same"), vision_page(10, 10, &["stored"]))]
            .into_iter()
            .collect();
        let calls = Calls::default();
        let recognize = echo(&calls);
        let images = [b"same".to_vec(), b"same".to_vec()];
        let pages = read.recognize(&images, &recognize);
        assert!(
            texts(&pages) == [Some("stored".to_owned()), Some("same".to_owned())],
            "the first side did not get the stored page and the second Vision's"
        );
        assert_eq!(calls.borrow().len(), 1);
        assert_eq!(calls.borrow()[0].1, 1);
    }

    #[test]
    fn two_pages_read_from_identical_bytes_serve_two_identical_sides() {
        let read: Read = [
            (digest(b"same"), vision_page(10, 10, &["first"])),
            (digest(b"same"), vision_page(10, 10, &["second"])),
        ]
        .into_iter()
        .collect();
        assert!(format!("{read:?}").contains("pages: 2"), "both are kept");
        let calls = Calls::default();
        let recognize = echo(&calls);
        let images = [b"same".to_vec(), b"same".to_vec(), b"same".to_vec()];
        let pages = read.recognize(&images, &recognize);
        let got = texts(&pages);
        // The first two sides get the two pages read (in either order); the
        // third goes to Vision.
        let mut served = [got[0].clone(), got[1].clone()];
        served.sort();
        assert!(
            served == [Some("first".to_owned()), Some("second".to_owned())],
            "the first two sides did not get the two pages read"
        );
        assert!(
            got[2].as_deref() == Some("same"),
            "the third is not Vision's"
        );
        assert_eq!(calls.borrow().len(), 1);
        assert_eq!(calls.borrow()[0].1, 1);
    }

    #[test]
    fn debug_shows_counts_and_no_page_text() {
        let read: Read = [
            (digest(b"a"), vision_page(10, 10, &["secret words"])),
            (digest(b"b"), vision_page(10, 10, &["more secret words"])),
        ]
        .into_iter()
        .collect();
        let shown = format!("{read:?}");
        assert!(
            shown == "Read { pages: 2 }",
            "debug shows more than the count"
        );
        assert!(!format!("{:?}", Read::default()).contains("pages: 1"));
    }

    #[test]
    fn a_painted_page_does_not_get_the_read_of_its_side_as_scanned() {
        // The side as scanned has words; the page with its show-through
        // painted out is other bytes, and goes to Vision.
        let read: Read = [(digest(b"side"), vision_page(10, 10, &["through"]))]
            .into_iter()
            .collect();
        let asked: RefCell<usize> = RefCell::default();
        let recognize = |images: &[Vec<u8>]| -> Vec<Result<vision::Page, VisionError>> {
            *asked.borrow_mut() += images.len();
            images
                .iter()
                .map(|_| Ok(vision_page(10, 10, &[])))
                .collect()
        };
        let pages = read.recognize(&[b"side painted".to_vec()], &recognize);
        assert!(pages[0].as_ref().unwrap().lines.is_empty());
        assert_eq!(*asked.borrow(), 1);
    }

    #[test]
    fn a_recogniser_that_answers_too_few_fails_the_rest() {
        let read: Read = [(digest(b"two"), vision_page(10, 10, &["two"]))]
            .into_iter()
            .collect();
        let recognize = |_: &[Vec<u8>]| -> Vec<Result<vision::Page, VisionError>> { Vec::new() };
        let pages = read.recognize(&[b"one".to_vec(), b"two".to_vec()], &recognize);
        assert!(pages[0].is_err());
        assert!(pages[1].is_ok());
    }
}
