//! Thin adapter from Vision's page type to the Vision-independent core.

use super::{Layout, LineBounds, Options, PageSize, Rect, group_lines};
use crate::vision;

impl From<vision::Rect> for Rect {
    fn from(r: vision::Rect) -> Self {
        Self::new(r.x, r.y, r.width, r.height)
    }
}

impl LineBounds for vision::Line {
    fn bounds(&self) -> Rect {
        self.bounds.into()
    }
}

/// Group the lines of a Vision [`vision::Page`]. Line indices in the result
/// are indices into `page.lines`.
#[must_use]
pub fn group_page(page: &vision::Page, options: &Options) -> Layout {
    let size = PageSize {
        width: f64::from(page.width),
        height: f64::from(page.height),
    };
    group_lines(&page.lines, size, options)
}
