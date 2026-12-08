//! Orientation stages: the whole page turned (fed sideways or upside down), the stored pixels under an EXIF
//! orientation tag, and one block turned in place. All of them only permute pixels, so no pixel value changes.

use serde_json::{Value, json};

use crate::image::Image;
use crate::orient::{self, exif_tag};
use crate::rng::Rng;
use crate::stage::{Ctx, GeoOp, RotatedBlock, StageSpec};

/// The page turned clockwise by `deg` (90, 180 or 270).
pub fn turn(deg: u16, img: &Image, ctx: &mut Ctx) -> (Image, Value) {
    ctx.geo.push(GeoOp::Affine(orient::turn_map(deg, img.w, img.h)));
    let out = img.turned_cw(deg);
    let info = json!({ "turn_cw": deg, "width": out.w, "height": out.h });
    (out, info)
}

/// The page stored as the tag asks: the upright page transformed by the inverse of the tag's display transform, and
/// the tag recorded for the JPEG writer.
pub fn exif_orientation(spec: &StageSpec, img: &Image, ctx: &mut Ctx) -> (Image, Value) {
    let t = exif_tag(spec.i("tag") as u8).unwrap_or_else(|| panic!("exif_orientation: tag {} is not 1..8", spec.i("tag")));
    for m in t.store_maps(img.w, img.h) {
        ctx.geo.push(GeoOp::Affine(m));
    }
    let out = t.store(img);
    ctx.out.exif_orientation = Some(t.tag);
    let info = json!({ "tag": t.tag, "meaning": t.meaning, "mirrored": t.mirrored, "stored_turn_cw": t.stored_turn_cw,
                       "width": out.w, "height": out.h });
    (out, info)
}

/// One block of consecutive truth lines turned in place (`turn_cw` 90 or 270): cut out, the area painted paper
/// colour, the turned block pasted where `orient::placements` allows. The seed picks among the placements
/// `orient::preferred` keeps (blocks in clear paper, of three lines or more, first). The moved line boxes are
/// recorded; the truth text does not change.
/// A page without a placement is returned unchanged (the set plans no mixed variant for it).
pub fn rotate_block(spec: &StageSpec, img: &Image, ctx: &mut Ctx) -> (Image, Value) {
    let turn = spec.i("turn_cw") as u16;
    assert!(turn == 90 || turn == 270, "rotate_block: turn_cw {turn} is not 90 or 270");
    let all = orient::placements(ctx.page);
    let pool = orient::preferred(&all);
    if pool.is_empty() {
        return (img.clone(), json!({ "rotated": false, "reason": "no block fits" }));
    }
    let p = *Rng::new(spec.seed).pick(&pool);
    let mut out = img.clone();
    let block = img.crop(p.from.x0, p.from.y0, p.from.x1, p.from.y1).turned_cw(turn);
    out.fill_rect(p.from.x0, p.from.y0, p.from.x1, p.from.y1, orient::paper_rgb(ctx.page));
    out.paste(&block, p.to.x0, p.to.y0);
    let lines: Vec<usize> = (p.first..=p.last).collect();
    for &i in &lines {
        ctx.moved.insert(i, orient::turned_box(&p, turn, &ctx.page.boxes[i]));
    }
    ctx.rotated = Some(RotatedBlock { lines: lines.clone(), turn_cw: turn, from: p.from, to: p.to });
    let info = json!({ "rotated": true, "turn_cw": turn, "first_line": p.first, "last_line": p.last,
                       "foreign_ink_cells": p.foreign_cells,
                       "from": [p.from.x0, p.from.y0, p.from.x1, p.from.y1], "to": [p.to.x0, p.to.y0, p.to.x1, p.to.y1],
                       "placements": all.len() });
    (out, info)
}
