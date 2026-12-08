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
//! `orientation.tsv` (page id, class, action, turn, confidence, characters,
//! the SHA-256 of the page image and of its upright copy) holds counts, ids
//! and fingerprints only. `orient --pages FILE` replaces the rows of the
//! listed pages and keeps the others. The geometry files record the SHA-256
//! of the image they were read from; the upright copy is a PNG with no
//! metadata chunk ([`crate::tiles::strip_png`]).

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
    /// The SHA-256 of the page image classified, and of the upright copy
    /// written (`None` when unknown: an older file, or no copy).
    pub sha256: Option<String>,
    pub upright_sha256: Option<String>,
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
    let png = RgbaImage::new(sw, sh, flat).ok_or("bad turned size")?.into_png_scaled(sw, sh).map_err(|e| e.to_string())?;
    crate::tiles::strip_png(&png)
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
        let shas: Vec<String> = images.iter().map(|b| crate::hash::sha256_hex(b)).collect();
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
                    sha256: Some(shas[i].clone()),
                    upright_sha256: None,
                });
                continue;
            };
            write_private(&geometry::path(root, &p.id, false), geometry::to_json_bound(vp, &shas[i]).to_string().as_bytes())?;
            let d: Detection = detect(vp);
            let action = d.action();
            rows.push(PageTurn {
                page: p.id.clone(),
                action: action_name(action).into(),
                turn: 0,
                confidence: d.confidence,
                characters: d.characters,
                sha256: Some(shas[i].clone()),
                upright_sha256: None,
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
                        let sha = crate::hash::sha256_hex(&png);
                        write_private(&image_path(root, &row.page), &png)?;
                        write_private(
                            &geometry::path(root, &row.page, true),
                            geometry::to_json_bound(&up, &sha).to_string().as_bytes(),
                        )?;
                        row.turn = turn.degrees();
                        row.upright_sha256 = Some(sha);
                    }
                    Ok(_) => row.action = "unconfirmed".into(),
                    Err(_) => row.action = "failed".into(),
                }
            }
        }
        out.extend(rows);
        eprintln!("panel: orientation {}/{} pages", (n * chunk.max(1) + group.len()).min(pages.len()), pages.len());
    }
    write_private(&root.join("orientation.tsv"), tsv(&merge(load_rows(root), &out)).as_bytes())?;
    Ok(out)
}

/// `old` rows with those of `new` pages replaced (and new pages added at the
/// end), in `old`'s order.
pub fn merge(old: Vec<PageTurn>, new: &[PageTurn]) -> Vec<PageTurn> {
    let by_new: HashMap<&str, &PageTurn> = new.iter().map(|r| (r.page.as_str(), r)).collect();
    let mut out: Vec<PageTurn> = old.into_iter().map(|r| by_new.get(r.page.as_str()).map_or(r, |n| (*n).clone())).collect();
    for r in new {
        if !out.iter().any(|o| o.page == r.page) {
            out.push(r.clone());
        }
    }
    out
}

pub fn tsv(rows: &[PageTurn]) -> String {
    let mut s = String::from("page_id\tclass\taction\tturn\tconfidence\tcharacters\tsha256\tupright_sha256\n");
    for r in rows {
        let _ = writeln!(
            s,
            "{}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{}",
            r.page,
            r.class(),
            r.action,
            r.turn,
            r.confidence,
            r.characters,
            r.sha256.as_deref().unwrap_or("-"),
            r.upright_sha256.as_deref().unwrap_or("-")
        );
    }
    s
}

/// The rows of `orientation.tsv` under `root`, in file order (empty if there
/// is none).
pub fn load_rows(root: &Path) -> Vec<PageTurn> {
    let Ok(text) = std::fs::read_to_string(root.join("orientation.tsv")) else { return Vec::new() };
    let opt = |c: Option<&&str>| c.filter(|s| !s.is_empty() && **s != "-").map(|s| (*s).to_owned());
    text.lines()
        .skip(1)
        .filter_map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            Some(PageTurn {
                page: c.first()?.to_string(),
                action: c.get(2)?.to_string(),
                turn: c.get(3)?.parse().ok()?,
                confidence: c.get(4)?.parse().ok()?,
                characters: c.get(5)?.parse().ok()?,
                sha256: opt(c.get(6)),
                upright_sha256: opt(c.get(7)),
            })
        })
        .collect()
}

/// `orientation.tsv` under `root`, by page id (empty if there is none).
pub fn load(root: &Path) -> HashMap<String, PageTurn> {
    load_rows(root).into_iter().map(|r| (r.page.clone(), r)).collect()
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
        let row = |page: &str, action: &str, turn: u16| PageTurn {
            page: page.into(),
            action: action.into(),
            turn,
            confidence: 0.9,
            characters: 300,
            sha256: Some(format!("{page}-sha")),
            upright_sha256: (turn > 0).then(|| format!("{page}-up")),
        };
        let rows = vec![row("a", "upright", 0), row("b", "turned", 90), row("c", "little_text", 0)];
        write_private(&root.join("orientation.tsv"), tsv(&rows).as_bytes()).unwrap();
        // A run over a subset of pages replaces their rows and keeps the rest.
        let subset = vec![row("b", "unconfirmed", 0), row("d", "upright", 0)];
        let merged = merge(load_rows(&root), &subset);
        assert_eq!(merged.iter().map(|r| r.page.as_str()).collect::<Vec<_>>(), ["a", "b", "c", "d"]);
        assert_eq!(merged[1].action, "unconfirmed");
        assert_eq!(merged[0], rows[0]);
        let back = load(&root);
        assert_eq!(back["b"].upright_sha256.as_deref(), Some("b-up"));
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

    #[test]
    fn upright_copies_carry_no_metadata_chunks() {
        let src = crate::tiles::tests::tagged_png(30, 50);
        let png = turn_png(&src, Turn::Cw90).unwrap();
        let kinds = crate::tiles::png_chunks(&png).unwrap();
        assert!(kinds.iter().all(|k| crate::tiles::KEPT_CHUNKS.contains(&k)));
        let d = DecodedImage::decode(&png).unwrap();
        assert_eq!((d.width(), d.height()), (50, 30));
    }
}
