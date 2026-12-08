//! Which way up each selected page is, with scand's orientation detector
//! ([`scand::orient::detect`]: the direction of Vision's lines, weighed by
//! characters), and upright copies of the pages detected as turned.
//!
//! `panel orient` reads every page once with Apple Vision (scand's defaults),
//! keeps its geometry ([`crate::geometry`]), and classifies it:
//!
//! - `upright`, or `90`, `180`, `270` (the clockwise turn that brings it
//!   upright), when the detector is confident ([`Action::Upright`] or
//!   [`Action::Turned`]);
//! - `unclear` otherwise (too little text, no clear direction, or a turn that
//!   did not read upright once made).
//!
//! A page detected as turned is turned pixel for pixel (an exact permutation
//! of the decoded pixels, [`Orientation::display`]) into an owner-only PNG
//! under `upright/images/`, read again by Vision, and kept as turned only if
//! the detector then finds it upright (scand's own confirmation rule). The
//! selected pages are PNGs, which carry no orientation tag to rewrite, so the
//! pixels are turned instead of the tag.
//!
//! `orientation.tsv` (page id, class, action, turn, confidence, characters)
//! holds counts and ids only.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use scand::imageio::{DecodedImage, RgbaImage};
use scand::orient::{Action, Detection, Turn, detect};
use scand::vision;

use crate::geometry;
use crate::manifest::Page;
use crate::store::write_private;

/// One page's orientation.
#[derive(Debug, Clone, PartialEq)]
pub struct PageTurn {
    pub page: String,
    /// `upright`, `turned`, `little_text`, `unclear`, `unconfirmed`,
    /// `failed` or `vision_failed`.
    pub action: String,
    /// The clockwise turn applied (0 unless `turned`).
    pub turn: u16,
    pub confidence: f64,
    pub characters: usize,
}

impl PageTurn {
    /// The report class: `upright`, `90`, `180`, `270` or `unclear`.
    pub fn class(&self) -> String {
        match self.action.as_str() {
            "upright" => "upright".into(),
            "turned" => self.turn.to_string(),
            _ => "unclear".into(),
        }
    }

    pub fn turned(&self) -> bool {
        self.action == "turned"
    }
}

fn action_name(a: Action) -> &'static str {
    match a {
        Action::Upright => "upright",
        Action::Turned => "turned",
        Action::LittleText => "little_text",
        Action::Unclear => "unclear",
        Action::Unconfirmed => "unconfirmed",
        _ => "failed",
    }
}

/// The page's pixels turned by `turn` clockwise, as a PNG.
pub fn turn_png(bytes: &[u8], turn: Turn) -> Result<Vec<u8>, String> {
    let img = DecodedImage::decode(bytes).map_err(|e| e.to_string())?;
    let rgba = img.rgba().map_err(|e| e.to_string())?;
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let px: Vec<[u8; 4]> = rgba.pixels().as_chunks::<4>().0.to_vec();
    drop(rgba);
    let o = turn.orientation();
    let shown = o.display(&px, w, h).ok_or("cannot turn the pixels")?;
    drop(px);
    let (sw, sh) = o.shown_size(w as u32, h as u32);
    let flat: Vec<u8> = shown.into_iter().flatten().collect();
    RgbaImage::new(sw, sh, flat).ok_or("bad turned size")?.into_png_scaled(sw, sh).map_err(|e| e.to_string())
}

/// The upright copy of a page.
pub fn image_path(root: &Path, page: &str) -> PathBuf {
    root.join("upright").join("images").join(format!("{page}.png"))
}

/// Classify every page (see the module docs), writing the geometry, the
/// upright copies and `orientation.tsv` under `root`.
pub fn run(pages: &[Page], root: &Path, chunk: usize) -> Result<Vec<PageTurn>, String> {
    let mut out = Vec::with_capacity(pages.len());
    let opts = vision::Options::default();
    for (n, group) in pages.chunks(chunk.max(1)).enumerate() {
        let images: Vec<Vec<u8>> = group.iter().map(|p| std::fs::read(&p.png).unwrap_or_default()).collect();
        let seen = vision::recognize_pages(&images, &opts, vision::DEFAULT_WORKERS);
        let mut wanted: Vec<(usize, Turn, Vec<u8>)> = Vec::new();
        let mut rows: Vec<PageTurn> = Vec::new();
        for (i, (p, v)) in group.iter().zip(&seen).enumerate() {
            let Ok(vp) = v else {
                rows.push(PageTurn {
                    page: p.id.clone(),
                    action: "vision_failed".into(),
                    turn: 0,
                    confidence: 0.0,
                    characters: 0,
                });
                continue;
            };
            write_private(&geometry::path(root, &p.id, false), geometry::to_json(vp).to_string().as_bytes())?;
            let d: Detection = detect(vp);
            let action = d.action();
            rows.push(PageTurn {
                page: p.id.clone(),
                action: action_name(action).into(),
                turn: 0,
                confidence: d.confidence,
                characters: d.characters,
            });
            if action == Action::Turned {
                match turn_png(&images[i], d.turn) {
                    Ok(png) => wanted.push((i, d.turn, png)),
                    Err(_) => rows[i].action = "failed".into(),
                }
            }
        }
        if !wanted.is_empty() {
            let copies: Vec<&[u8]> = wanted.iter().map(|w| w.2.as_slice()).collect();
            let again = vision::recognize_pages(&copies, &opts, vision::DEFAULT_WORKERS);
            for ((i, turn, png), result) in wanted.into_iter().zip(again) {
                let row = &mut rows[i];
                match result {
                    Ok(up) if detect(&up).action() == Action::Upright => {
                        write_private(&image_path(root, &row.page), &png)?;
                        write_private(&geometry::path(root, &row.page, true), geometry::to_json(&up).to_string().as_bytes())?;
                        row.turn = turn.degrees();
                    }
                    Ok(_) => row.action = "unconfirmed".into(),
                    Err(_) => row.action = "failed".into(),
                }
            }
        }
        out.extend(rows);
        eprintln!("panel: orientation {}/{} pages", (n * chunk.max(1) + group.len()).min(pages.len()), pages.len());
    }
    write_private(&root.join("orientation.tsv"), tsv(&out).as_bytes())?;
    Ok(out)
}

pub fn tsv(rows: &[PageTurn]) -> String {
    let mut s = String::from("page_id\tclass\taction\tturn\tconfidence\tcharacters\n");
    for r in rows {
        let _ = writeln!(s, "{}\t{}\t{}\t{}\t{:.3}\t{}", r.page, r.class(), r.action, r.turn, r.confidence, r.characters);
    }
    s
}

/// `orientation.tsv` under `root`, by page id (empty if there is none).
pub fn load(root: &Path) -> HashMap<String, PageTurn> {
    let Ok(text) = std::fs::read_to_string(root.join("orientation.tsv")) else { return HashMap::new() };
    text.lines()
        .skip(1)
        .filter_map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            Some((
                c.first()?.to_string(),
                PageTurn {
                    page: c.first()?.to_string(),
                    action: c.get(2)?.to_string(),
                    turn: c.get(3)?.parse().ok()?,
                    confidence: c.get(4)?.parse().ok()?,
                    characters: c.get(5)?.parse().ok()?,
                },
            ))
        })
        .collect()
}

/// The upright pages of `pages` (those classified turned): the upright PNG,
/// with width, height and resolution exchanged for a quarter turn.
pub fn upright_pages<S: std::hash::BuildHasher>(pages: &[Page], turns: &HashMap<String, PageTurn, S>, root: &Path) -> Vec<Page> {
    pages
        .iter()
        .filter_map(|p| {
            let t = turns.get(&p.id).filter(|t| t.turned())?;
            let mut q = p.clone();
            q.png = image_path(root, &p.id);
            if t.turn % 180 == 90 {
                std::mem::swap(&mut q.width, &mut q.height);
                std::mem::swap(&mut q.dpi_x, &mut q.dpi_y);
            }
            Some(q)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsv_round_trip_and_classes() {
        let root = crate::testutil::temp_root("orient");
        std::fs::create_dir_all(&root).unwrap();
        let rows = vec![
            PageTurn { page: "a".into(), action: "upright".into(), turn: 0, confidence: 0.99, characters: 500 },
            PageTurn { page: "b".into(), action: "turned".into(), turn: 90, confidence: 0.95, characters: 300 },
            PageTurn { page: "c".into(), action: "little_text".into(), turn: 0, confidence: 0.0, characters: 3 },
        ];
        write_private(&root.join("orientation.tsv"), tsv(&rows).as_bytes()).unwrap();
        let back = load(&root);
        assert_eq!(back["b"].class(), "90");
        assert_eq!(back["c"].class(), "unclear");
        assert_eq!(back["a"].class(), "upright");
        let page = Page {
            id: "b".into(),
            png: PathBuf::from("/x.png"),
            width: 100,
            height: 200,
            dpi_x: 150.0,
            dpi_y: 300.0,
            colour: "gray".into(),
            kind: "k".into(),
            handwriting: "none".into(),
            capture: "scanner".into(),
            ..Page::default()
        };
        let up = upright_pages(&[page], &back, &root);
        assert_eq!((up[0].width, up[0].height, up[0].dpi_y), (200, 100, 150.0));
        assert_eq!(up[0].png, image_path(&root, "b"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
