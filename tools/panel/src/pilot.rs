//! The pilot pages: a small set that spans the manifest's kinds, resolution
//! bands, handwriting grades, colour modes, capture sources and page shapes,
//! chosen greedily (each pick covers the most values not yet covered; ties go
//! to the earlier page in manifest order), so the choice is reproducible.

use std::collections::HashSet;

use crate::manifest::Page;

/// The page's values on each axis the pilot should span.
fn traits(p: &Page) -> [(u8, String); 7] {
    let long = p.width.max(p.height);
    let size = match long {
        0..=2000 => "<=2000",
        2001..=3500 => "<=3500",
        _ => ">3500",
    };
    let aspect = f64::from(p.height) / f64::from(p.width.max(1));
    let shape = if aspect > 1.6 {
        "tall"
    } else if aspect < 1.0 {
        "landscape"
    } else {
        "portrait"
    };
    [
        (0, p.kind.clone()),
        (1, p.dpi_band().to_owned()),
        (2, p.handwriting.clone()),
        (3, p.colour.clone()),
        (4, p.capture.clone()),
        (5, size.to_owned()),
        (6, shape.to_owned()),
    ]
}

/// Pick `count` pages.
pub fn select(pages: &[Page], count: usize) -> Vec<Page> {
    let mut covered: HashSet<(u8, String)> = HashSet::new();
    let mut chosen: Vec<usize> = Vec::new();
    while chosen.len() < count.min(pages.len()) {
        let best = (0..pages.len())
            .filter(|i| !chosen.contains(i))
            .max_by(|&a, &b| {
                let gain = |i: usize| traits(&pages[i]).into_iter().filter(|t| !covered.contains(t)).count();
                gain(a).cmp(&gain(b)).then_with(|| b.cmp(&a))
            })
            .unwrap_or(0);
        covered.extend(traits(&pages[best]));
        chosen.push(best);
    }
    chosen.into_iter().map(|i| pages[i].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn page(id: &str, kind: &str, dpi: f64, hw: &str) -> Page {
        Page {
            id: id.into(),
            png: PathBuf::new(),
            width: 1700,
            height: 2200,
            dpi_x: dpi,
            dpi_y: dpi,
            colour: "gray".into(),
            kind: kind.into(),
            handwriting: hw.into(),
            capture: "scanner".into(),
            ..Page::default()
        }
    }

    #[test]
    fn greedy_cover_prefers_new_values_and_is_stable() {
        let pages = vec![
            page("a", "letter", 300.0, "none"),
            page("b", "letter", 300.0, "none"),
            page("c", "receipt", 150.0, "annotated"),
            page("d", "letter", 72.0, "none"),
        ];
        let picked: Vec<String> = select(&pages, 3).into_iter().map(|p| p.id).collect();
        assert_eq!(picked, ["a", "c", "d"]);
        assert_eq!(select(&pages, 9).len(), 4);
    }
}
