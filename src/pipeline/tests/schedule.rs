//! The missed-words stage's schedule against the serial stage's.
//!
//! [`serial_stage`] is the stage as it ran before it planned beside the
//! readers (`recover_missed` at f5e0cc0), frozen: the same code, with the
//! page's grey pixels and `missed::plan_page` behind `plan_one`. Both are
//! driven by the same made-up plans and the same fake witness, and must
//! make the same witness requests (membership, order, batch boundaries) and
//! leave the same reports, gates, admissions and boxes, at the budget's
//! exact quarter, half and full-batch thresholds, with valid empty pages,
//! budget-skipped pages, pages Vision failed on, a failed band request, and
//! a stop or a crop timeout after an earlier band read.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::missed::detect::Area;
use crate::missed::pixels::InkShare;
use crate::missed::{self, Band, Candidate, Known, Plan, Report, Skip};
use crate::reader::BatchItem;

// ---- the serial stage, frozen ---------------------------------------------------

/// The serial stage's `recover_missed`, as it was: run after every reader
/// call had returned, holding the whole crop budget (free by then, so its
/// reservation always succeeded and is left out), with `plan_one` where it
/// cut the page's grey pixels and called `missed::plan_page`.
fn serial_stage(
    pages: &[Result<vision::Page, VisionError>],
    plan_one: &mut PlanPage<'_>,
    crop_bytes: usize,
    witness: Option<(&dyn Reader, usize)>,
    stop: Option<&AtomicBool>,
) -> Vec<Option<missed::Plan>> {
    let dpi = 300.0;
    let half = crop_bytes / 2;
    let waiting = |plans: &[Option<missed::Plan>]| {
        plans
            .iter()
            .flatten()
            .map(missed::Plan::waiting)
            .fold((0, 0), |(n, b), (m, c)| (n + m, b + c))
    };
    let mut plans: Vec<Option<missed::Plan>> = Vec::with_capacity(pages.len());
    for (page, vision) in pages.iter().enumerate() {
        let Ok(vision) = vision else {
            plans.push(None);
            continue;
        };
        if let Some((reader, limit)) = witness {
            // Room for this page's bands: the waiting ones are read first
            // when they hold more than half of theirs.
            if waiting(&plans).1 > half / 2 {
                missed::witness(&mut plans, Some((reader, limit)), dpi, stop, false);
            }
        }
        if stop.is_some_and(|s| s.load(std::sync::atomic::Ordering::SeqCst)) {
            plans.push(Some(missed::Plan::skipped(missed::Skip::Stopped)));
            continue;
        }
        let limits = missed::Limits {
            crop_bytes,
            band_bytes: half.saturating_sub(waiting(&plans).1),
            stop,
            witness: witness.is_some(),
        };
        let plan = plan_one(page, vision, &limits);
        let timed_out = plan.report.skipped == Some(missed::Skip::VisionTimeout);
        plans.push(Some(plan));
        if timed_out {
            return serial_abandon(plans, pages);
        }
        if let Some((reader, limit)) = witness
            && waiting(&plans).0 >= limit
        {
            missed::witness(&mut plans, Some((reader, limit)), dpi, stop, true);
        }
    }
    missed::witness(&mut plans, witness, dpi, stop, false);
    plans
}

/// The serial stage's `abandon`, as it was.
fn serial_abandon(
    mut plans: Vec<Option<missed::Plan>>,
    pages: &[Result<vision::Page, VisionError>],
) -> Vec<Option<missed::Plan>> {
    for plan in plans.iter_mut().flatten() {
        if plan.report.skipped != Some(missed::Skip::VisionTimeout) {
            *plan = missed::Plan::skipped(missed::Skip::Abandoned);
        }
    }
    let done = plans.len();
    plans.extend(pages[done..].iter().map(|p| {
        p.as_ref()
            .ok()
            .map(|_| missed::Plan::skipped(missed::Skip::Abandoned))
    }));
    plans
}

// ---- made-up pages ----------------------------------------------------------------

/// What planning a made-up page gives.
#[derive(Clone, Debug)]
enum Made {
    /// A page with one risky candidate per band, of these PNG sizes, and one
    /// candidate that needs no witness.
    Bands(Vec<usize>),
    /// A page Vision read with nothing to add.
    Empty,
    /// A page over the detection's limits.
    Budget,
    /// A page whose crop read did not answer in time.
    TimedOut,
    /// [`Made::Bands`], and the stop flag is set while it is planned (after
    /// its crop reads).
    StopDuring(Vec<usize>),
}

/// A made-up page: Vision failed on it (`None`) or what planning it gives.
type Spec = Option<Made>;

/// Vision's pages of `specs`.
fn vision_pages(specs: &[Spec]) -> Vec<Result<vision::Page, VisionError>> {
    specs
        .iter()
        .map(|spec| match spec {
            None => Err(VisionError::Request("made up".to_owned())),
            Some(_) => Ok(vision::Page {
                width: 1000,
                height: 1000,
                lines: Vec::new(),
            }),
        })
        .collect()
}

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

/// A band's PNG of exactly `size` bytes (at least 16) that names its page and
/// band.
fn band_png(page: usize, band: usize, size: usize) -> Vec<u8> {
    let mut png = PNG.to_vec();
    png.extend_from_slice(format!("p{page}b{band}").as_bytes());
    assert!(png.len() < size, "a band of {size} bytes is too small");
    png.resize(size, 0);
    png
}

/// The name of a band's PNG ([`band_png`]).
fn band_name(png: &[u8]) -> String {
    let rest = &png[PNG.len()..];
    let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
    String::from_utf8_lossy(&rest[..end]).into_owned()
}

fn candidate(text: &str, risky: bool, x: f64) -> Candidate {
    Candidate {
        text: text.to_owned(),
        area: Area {
            x0: x,
            y0: 100.0,
            x1: x + 40.0,
            y1: 130.0,
        },
        gate: None,
        risky,
        admitted: None,
        witness: None,
        contrast: Some(1.0),
        ink: InkShare::default(),
        aspect: 1.0,
    }
}

/// The plan of page `page` made as `plan_page` would within `limits`: one
/// risky `12` per band (a band that does not fit the room is not made, its
/// word dropped by `witness` and counted over budget) and a `word` that
/// needs no witness.
fn made_plan(page: usize, sizes: &[usize], limits: &missed::Limits<'_>) -> Plan {
    let mut candidates = vec![candidate("word", false, 0.0)];
    let mut bands = Vec::new();
    let mut report = Report {
        regions: sizes.len() + 1,
        regions_read: sizes.len() + 1,
        images: 2 * (sizes.len() + 1),
        candidates: sizes.len() + 1,
        ..Report::default()
    };
    let mut used = 0;
    for (b, &size) in sizes.iter().enumerate() {
        let i = candidates.len();
        #[allow(clippy::cast_precision_loss)]
        let mut c = candidate("12", true, 50.0 * (b + 1) as f64);
        if !limits.witness {
            c.gate = Some(missed::Gate::Witness);
            candidates.push(c);
            continue;
        }
        if used + size > limits.band_bytes {
            c.gate = Some(missed::Gate::Witness);
            report.over_budget += 1;
            candidates.push(c);
            continue;
        }
        used += size;
        bands.push(Band {
            png: Some(band_png(page, b, size)),
            words: vec![Known {
                text: "12".to_owned(),
                x: c.area.x0 + 20.0,
                member: Some(i),
            }],
        });
        candidates.push(c);
    }
    report.bands = bands.len();
    Plan::made_up(report, candidates, bands, 10)
}

/// Plans `specs`' pages as [`Made`] says, setting `stop` for
/// [`Made::StopDuring`].
fn planner<'a>(
    specs: &'a [Spec],
    stop: &'a AtomicBool,
) -> impl FnMut(usize, &vision::Page, &missed::Limits<'_>) -> Plan + 'a {
    move |page, _vision, limits| match specs[page].as_ref() {
        Some(Made::Bands(sizes)) => made_plan(page, sizes, limits),
        Some(Made::StopDuring(sizes)) => {
            stop.store(true, Ordering::SeqCst);
            made_plan(page, sizes, limits)
        }
        Some(Made::Empty) => Plan::made_up(Report::default(), Vec::new(), Vec::new(), 10),
        Some(Made::Budget) => Plan::skipped(Skip::Budget),
        Some(Made::TimedOut) => Plan::made_up(
            Report {
                skipped: Some(Skip::VisionTimeout),
                regions: 1,
                images: 2,
                ..Report::default()
            },
            Vec::new(),
            Vec::new(),
            10,
        ),
        None => unreachable!("a page Vision failed on is never planned"),
    }
}

// ---- the fake witness ------------------------------------------------------------

/// `engine:paddle` as a fake server: it keeps every request (its bands'
/// names, in order), fails the requests whose numbers are in `fail` as a
/// whole, and confirms every other band as `12`.
struct Witness {
    limit: usize,
    fail: Vec<usize>,
    requests: Mutex<Vec<Vec<String>>>,
}

impl Witness {
    fn new(limit: usize, fail: &[usize]) -> Self {
        Self {
            limit,
            fail: fail.to_vec(),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn requests(&self) -> Vec<Vec<String>> {
        self.requests.lock().unwrap().clone()
    }
}

impl Reader for Witness {
    fn name(&self) -> &'static str {
        "engine:paddle"
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(self.limit)
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Err(ReadError::Protocol("read item by item".to_owned()))
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        let mut requests = self.requests.lock().unwrap();
        let n = requests.len();
        requests.push(items.iter().map(|i| band_name(i.image)).collect());
        if self.fail.contains(&n) {
            return items
                .iter()
                .map(|_| Err(ReadError::Protocol("the server stopped".to_owned())))
                .collect();
        }
        items.iter().map(|_| Ok("12".to_owned())).collect()
    }
}

// ---- the comparison ---------------------------------------------------------------

/// One run of a stage: its plans (times zeroed), the plans finished, and the
/// witness's requests.
#[derive(Debug, PartialEq)]
struct Ran {
    plans: Vec<Option<Plan>>,
    outcomes: Vec<Option<missed::Outcome>>,
    requests: Vec<Vec<String>>,
}

fn ran(mut plans: Vec<Option<Plan>>, witness: &Witness) -> Ran {
    for plan in plans.iter_mut().flatten() {
        plan.report.elapsed = Duration::ZERO;
        plan.report.witness_elapsed = Duration::ZERO;
    }
    let outcomes = plans
        .iter()
        .cloned()
        .map(|p| p.map(missed::finish))
        .collect();
    Ran {
        plans,
        outcomes,
        requests: witness.requests(),
    }
}

/// A case: the pages, the crop budget, the witness's batch (`None`: no
/// witness reader), and the band requests that fail.
struct Case<'a> {
    specs: &'a [Spec],
    crop_bytes: usize,
    batch: Option<usize>,
    fail: &'a [usize],
}

/// The serial stage on `case`.
fn serial(case: &Case<'_>) -> Ran {
    serial_from(case, false)
}

/// The serial stage on `case`, with the stop flag set before it started
/// (`stopped`).
fn serial_from(case: &Case<'_>, stopped: bool) -> Ran {
    let pages = vision_pages(case.specs);
    let stop = AtomicBool::new(stopped);
    let witness = Witness::new(case.batch.unwrap_or(1), case.fail);
    let mut plan_one = planner(case.specs, &stop);
    let plans = serial_stage(
        &pages,
        &mut plan_one,
        case.crop_bytes,
        case.batch.map(|limit| (&witness as &dyn Reader, limit)),
        Some(&stop),
    );
    ran(plans, &witness)
}

/// The stage on `case` as a run plans it: beside a lane that is busy until
/// the planning first waits for it (`ahead`), or with the lane already done
/// (as when the planning thread cannot start). Also returns the requests
/// made before the lane was done (there must be none) and the pages
/// planned beside the lane.
fn overlapped(case: &Case<'_>, ahead: bool) -> (Ran, Vec<Vec<String>>, usize) {
    let pages = vision_pages(case.specs);
    let stop = AtomicBool::new(false);
    let witness = Witness::new(case.batch.unwrap_or(1), case.fail);
    let lane_done = Latch::default();
    if !ahead {
        lane_done.open(LaneEnd::Drained { stopped: false });
    }
    let schedule = MissedSchedule {
        crop_bytes: case.crop_bytes,
        witness: case.batch.map(|limit| (&witness as &dyn Reader, limit)),
        dpi: 300.0,
        stop: Some(&stop),
        lane_done: &lane_done,
    };
    let (before, (plans, times)) = thread::scope(|s| {
        let planning = s.spawn(|| {
            let mut plan_one = planner(case.specs, &stop);
            schedule_missed(&pages, &mut plan_one, &schedule)
        });
        // The lane is busy until the planning waits for it (or ends).
        while ahead
            && !planning.is_finished()
            && !lane_done.wait_for_a_waiter(Duration::from_millis(20))
        {}
        let before = if ahead {
            witness.requests()
        } else {
            Vec::new()
        };
        // As the run opens it: with whether the stop came while the
        // readers worked.
        lane_done.open(LaneEnd::Drained {
            stopped: stop.load(Ordering::SeqCst),
        });
        (before, planning.join().unwrap())
    });
    (ran(plans, &witness), before, times.pages_beside)
}

/// The stage on `case`, beside a busy lane and with the lane done, against
/// the serial stage.
fn same_as_serial(case: &Case<'_>) -> Ran {
    let serial = serial(case);
    for ahead in [true, false] {
        let (new, before, _) = overlapped(case, ahead);
        assert!(before.is_empty(), "a band read beside the lane: {before:?}");
        assert_eq!(new, serial, "ahead {ahead}, budget {}", case.crop_bytes);
    }
    serial
}

/// A page Vision read whose planning makes bands of `sizes` bytes.
#[allow(clippy::unnecessary_wraps)] // a spec, as the documents list them
fn bands(sizes: &[usize]) -> Spec {
    Some(Made::Bands(sizes.to_vec()))
}

/// The names of the bands of `page`, `0..n`.
fn names(page: usize, n: std::ops::Range<usize>) -> Vec<String> {
    n.map(|b| format!("p{page}b{b}")).collect()
}

// A budget of 4000 bytes: half (the bands' room) 2000, a quarter 1000.
const BUDGET: usize = 4000;

#[test]
fn bands_at_exactly_a_quarter_of_the_budget_wait_and_one_byte_more_are_read_first() {
    // Exactly a quarter waiting before page 1: not read before it; page 1
    // has the rest of the half (1000) and fills it exactly.
    let specs = [bands(&[600, 400]), bands(&[600, 400]), bands(&[16])];
    let ran = same_as_serial(&Case {
        specs: &specs,
        crop_bytes: BUDGET,
        batch: Some(48),
        fail: &[],
    });
    // Before page 2, 2000 bytes wait: all read, partial batch and all.
    let mut first = names(0, 0..2);
    first.extend(names(1, 0..2));
    assert_eq!(ran.requests, [first, names(2, 0..1)]);
    // Every band word was confirmed.
    for outcome in ran.outcomes.iter().flatten() {
        assert_eq!(outcome.report.admitted[0], outcome.report.bands);
    }
    // One byte past the quarter: page 0's bands are read alone before page 1.
    let specs = [bands(&[600, 401]), bands(&[600, 399]), bands(&[16])];
    let ran = same_as_serial(&Case {
        specs: &specs,
        crop_bytes: BUDGET,
        batch: Some(48),
        fail: &[],
    });
    assert_eq!(
        ran.requests,
        [names(0, 0..2), [names(1, 0..2), names(2, 0..1)].concat()]
    );
}

#[test]
fn a_band_one_byte_over_the_half_is_not_made_and_the_room_is_the_serial_room() {
    // 1000 wait (no read before page 1, exactly a quarter): page 1's room is
    // 1000; its bands of 600 and 401 do not both fit.
    let specs = [bands(&[1000]), bands(&[600, 401]), bands(&[600, 400])];
    let ran = same_as_serial(&Case {
        specs: &specs,
        crop_bytes: BUDGET,
        batch: Some(48),
        fail: &[],
    });
    let page1 = ran.plans[1].as_ref().unwrap();
    assert_eq!(page1.report.over_budget, 1);
    assert_eq!(page1.report.bands, 1);
}

#[test]
fn a_full_batch_is_read_right_after_its_page_and_the_rest_waits() {
    // Batches of 3: page 0 makes 4 bands, 3 are read after it and 1 waits;
    // page 1 makes 2 more, a batch again with the one waiting.
    let specs = [
        bands(&[16, 16, 16, 16]),
        bands(&[16, 16]),
        Some(Made::Empty),
        bands(&[16]),
    ];
    let ran = same_as_serial(&Case {
        specs: &specs,
        crop_bytes: BUDGET,
        batch: Some(3),
        fail: &[],
    });
    assert_eq!(
        ran.requests,
        [
            names(0, 0..3),
            [names(0, 3..4), names(1, 0..2)].concat(),
            names(3, 0..1),
        ]
    );
}

#[test]
fn the_reviews_example_two_pages_over_a_quarter_are_two_requests() {
    // Page A's bands just over a quarter, page B's more: the serial stage
    // read A alone before B, then B at the end; a band request that fails
    // drops B's words only.
    let specs = [bands(&[1001]), bands(&[900])];
    for fail in [&[][..], &[1][..], &[0][..]] {
        let ran = same_as_serial(&Case {
            specs: &specs,
            crop_bytes: BUDGET,
            batch: Some(48),
            fail,
        });
        assert_eq!(ran.requests, [names(0, 0..1), names(1, 0..1)]);
        let admitted: Vec<usize> = ran
            .outcomes
            .iter()
            .flatten()
            .map(|o| o.report.admitted[0])
            .collect();
        let want = match fail {
            [1] => [1, 0],
            [0] => [0, 1],
            _ => [1, 1],
        };
        assert_eq!(admitted, want, "failing {fail:?}");
    }
}

#[test]
fn empty_budget_skipped_and_failed_pages_keep_their_places() {
    let specs = [
        Some(Made::Empty),
        bands(&[700]),
        None,
        Some(Made::Budget),
        bands(&[400]),
        Some(Made::Empty),
        None,
        bands(&[300, 300]),
    ];
    let ran = same_as_serial(&Case {
        specs: &specs,
        crop_bytes: BUDGET,
        batch: Some(2),
        fail: &[],
    });
    assert!(ran.plans[2].is_none() && ran.plans[6].is_none());
    assert_eq!(
        ran.plans[3].as_ref().unwrap().report.skipped,
        Some(Skip::Budget)
    );
    // Without a witness reader no band is made and nothing is read.
    let ran = same_as_serial(&Case {
        specs: &specs,
        crop_bytes: BUDGET,
        batch: None,
        fail: &[],
    });
    assert!(ran.requests.is_empty());
}

#[test]
fn a_stop_after_the_first_band_read_ends_the_stage_as_the_serial_one_did() {
    // Batches of 2: page 0's two bands are read after it (the planning waits
    // there for the lane); the stop comes while page 2 is planned, so the
    // later pages are skipped and the bands left are given up.
    let specs = [
        bands(&[100, 100]),
        bands(&[100]),
        Some(Made::StopDuring(vec![100])),
        bands(&[100]),
        bands(&[100]),
    ];
    let ran = same_as_serial(&Case {
        specs: &specs,
        crop_bytes: BUDGET,
        batch: Some(2),
        fail: &[],
    });
    assert_eq!(ran.requests, [names(0, 0..2)]);
    let skipped: Vec<Option<Skip>> = ran
        .plans
        .iter()
        .map(|p| p.as_ref().unwrap().report.skipped)
        .collect();
    assert_eq!(
        skipped,
        [None, None, None, Some(Skip::Stopped), Some(Skip::Stopped)]
    );
}

#[test]
fn a_stop_while_the_readers_work_ends_the_stage_as_the_serial_stage_would_have() {
    // The stop comes while page 1 is planned beside the busy lane (before
    // the first band read, after page 2). The serial stage started after the
    // readers, flag already set: every page stopped, nothing read. A crop
    // timeout planned beside the lane after the stop changes nothing.
    for specs in [
        vec![
            bands(&[100]),
            Some(Made::StopDuring(vec![100])),
            bands(&[100]),
            bands(&[100]),
        ],
        vec![
            bands(&[100]),
            Some(Made::StopDuring(vec![100])),
            Some(Made::TimedOut),
            None,
        ],
    ] {
        let case = Case {
            specs: &specs,
            crop_bytes: BUDGET,
            batch: Some(3),
            fail: &[],
        };
        let serial = serial_from(&case, true);
        assert!(serial.requests.is_empty());
        let (new, before, beside) = overlapped(&case, true);
        assert!(before.is_empty(), "{before:?}");
        assert!(beside >= 2, "{beside}");
        assert_eq!(new, serial);
    }
}

#[test]
fn a_crop_timeout_after_the_first_band_read_abandons_as_the_serial_stage_did() {
    let specs = [
        bands(&[100, 100]),
        bands(&[100]),
        Some(Made::TimedOut),
        bands(&[100]),
    ];
    let ran = same_as_serial(&Case {
        specs: &specs,
        crop_bytes: BUDGET,
        batch: Some(2),
        fail: &[],
    });
    // The first batch was read before the timeout, as in the serial stage.
    assert_eq!(ran.requests, [names(0, 0..2)]);
    let skipped: Vec<Option<Skip>> = ran
        .plans
        .iter()
        .map(|p| p.as_ref().unwrap().report.skipped)
        .collect();
    assert_eq!(
        skipped,
        [
            Some(Skip::Abandoned),
            Some(Skip::Abandoned),
            Some(Skip::VisionTimeout),
            Some(Skip::Abandoned)
        ]
    );
}

#[test]
fn the_planning_runs_ahead_only_until_the_serial_stage_first_read_bands() {
    // Batches of 48 and a large budget: no band is read before the end, so
    // every page is planned beside the lane.
    let specs: Vec<Spec> = (0..6).map(|_| bands(&[100])).collect();
    let case = Case {
        specs: &specs,
        crop_bytes: 256 << 20,
        batch: Some(48),
        fail: &[],
    };
    assert_eq!(overlapped(&case, true).2, 6);
    // Batches of 2: the first read is after page 1, so pages 0 and 1 are
    // planned beside the lane and the rest after it.
    let case = Case {
        batch: Some(2),
        ..case
    };
    assert_eq!(overlapped(&case, true).2, 2);
}

/// A small generator of made-up documents (a fixed seed: the same cases
/// every run).
struct Seeded(u64);

impl Seeded {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(self.0 >> 33).unwrap() % below
    }
}

#[test]
fn made_up_documents_get_the_serial_requests_and_plans() {
    let mut seed = Seeded(17);
    for _ in 0..150 {
        let specs: Vec<Spec> = (0..=seed.next(12))
            .map(|_| match seed.next(10) {
                0 => None,
                1 => Some(Made::Empty),
                2 => Some(Made::Budget),
                3 if seed.next(4) == 0 => Some(Made::TimedOut),
                _ => bands(
                    &(0..seed.next(5))
                        .map(|_| 16 + seed.next(900))
                        .collect::<Vec<_>>(),
                ),
            })
            .collect();
        let fail: Vec<usize> = (0..seed.next(3)).map(|_| seed.next(4)).collect();
        let batch = [None, Some(1), Some(2), Some(3), Some(48)][seed.next(5)];
        let crop_bytes = [800, 2000, 4000, 4001, 10_000][seed.next(5)];
        same_as_serial(&Case {
            specs: &specs,
            crop_bytes,
            batch,
            fail: &fail,
        });
    }
}
