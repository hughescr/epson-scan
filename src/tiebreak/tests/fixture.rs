//! Hand-built pages for the tiebreak tests.

use std::time::Duration;

use crate::pipeline::{Options, PreparedPage, ReadOutcome, ReaderInfo, prepare_page};
use crate::reader::Scope;
use crate::vision::{self, Point, Rect};

pub const CHAR_W: f64 = 20.0;
pub const HEIGHT: f64 = 40.0;
pub const SPACE: f64 = 20.0;

pub fn rect(x: f64, y: f64, width: f64, height: f64) -> Rect {
    Rect {
        x,
        y,
        width,
        height,
    }
}

pub fn corners(r: Rect) -> [Point; 4] {
    [
        Point { x: r.x, y: r.y },
        Point {
            x: r.x + r.width,
            y: r.y,
        },
        Point {
            x: r.x + r.width,
            y: r.y + r.height,
        },
        Point {
            x: r.x,
            y: r.y + r.height,
        },
    ]
}

/// A line of words at `(x, y)`, each as wide as its characters.
pub fn text_line(text: &str, x: f64, y: f64) -> vision::Line {
    let mut at = x;
    let mut words = Vec::new();
    for w in text.split_whitespace() {
        #[allow(clippy::cast_precision_loss)]
        let width = CHAR_W * w.chars().count() as f64;
        let bounds = rect(at, y, width, HEIGHT);
        words.push(vision::Word {
            text: w.to_owned(),
            bounds,
            corners: corners(bounds),
        });
        at += width + SPACE;
    }
    let bounds = rect(x, y, at - SPACE - x, HEIGHT);
    vision::Line {
        text: text.to_owned(),
        candidates: vec![text.to_owned()],
        bounds,
        corners: corners(bounds),
        words,
    }
}

pub fn page(lines: Vec<vision::Line>) -> vision::Page {
    vision::Page {
        width: 3000,
        height: 3000,
        lines,
    }
}

/// A whole-page reading by reader `name`.
pub fn reading(name: &str, text: &str) -> ReadOutcome {
    ReadOutcome {
        reader: name.to_owned(),
        block: None,
        started: Duration::ZERO,
        elapsed: Duration::from_millis(10),
        result: Ok(text.to_owned()),
    }
}

/// The page prepared with whole-page readers `r1`, `r2`, ... that read the
/// given texts.
pub fn prepared(vision: &vision::Page, readings: &[&str]) -> PreparedPage {
    let names: Vec<String> = (1..=readings.len()).map(|i| format!("r{i}")).collect();
    let infos: Vec<ReaderInfo> = names
        .iter()
        .map(|n| ReaderInfo {
            name: n.clone(),
            scope: Scope::Page,
        })
        .collect();
    let outcomes: Vec<ReadOutcome> = names
        .iter()
        .zip(readings)
        .map(|(n, t)| reading(n, t))
        .collect();
    prepare_page(vision, &infos, &outcomes, &Options::default())
}
