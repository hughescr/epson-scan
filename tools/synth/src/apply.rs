//! Runs stage specs on a clean page. `render` is a pure function of its
//! arguments: same page, specs and scanner background give the same pixels.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::image::Image;
use crate::page::{Page, Rect};
use crate::stage::{Ctx, GeoOp, Kind, Output, RotatedBlock, StageSpec, Touch, background};
use crate::stages::{geometry, ink, marks, orient, paper, sensor};

/// A variant after its stages ran, before file encoding.
pub struct Rendered {
    pub image: Image,
    /// What each stage realised (positions, chosen pages, counts), in applied order.
    pub applied: Vec<Value>,
    /// Truth line index to the stages that destroyed or covered it.
    pub damaged: BTreeMap<usize, Vec<String>>,
    /// Truth line index to the marks that overlap it (text still present).
    pub overlapped: BTreeMap<usize, Vec<String>>,
    /// Text added by stages that is not in the truth.
    pub inserted: Vec<String>,
    pub out: Output,
    /// Each truth line's box in the output image (bounding box of the mapped clean box).
    pub line_boxes: Vec<Rect>,
    /// The block a `rotate_block` stage turned, if any.
    pub rotated: Option<RotatedBlock>,
}

/// Stages run in the order a page physically meets them, whatever order they are listed in.
pub fn canonical_order(specs: &[StageSpec]) -> Vec<StageSpec> {
    let mut v = specs.to_vec();
    v.sort_by_key(|s| s.kind.rank());
    v
}

pub fn render(page: &Page, pages: &BTreeMap<String, Arc<Page>>, specs: &[StageSpec], bg_name: &str) -> Rendered {
    let mut ctx = Ctx::new(page, pages, background(bg_name));
    let mut img = Image::from_rgb8(page.w, page.h, &page.rgb);
    let mut applied = Vec::new();
    for spec in canonical_order(specs) {
        let (next, info) = apply_stage(&spec, img, &mut ctx);
        img = next;
        img.clamp();
        applied.push(json!({ "stage": spec.kind.name(), "result": info }));
    }
    // Lines pushed off the page by the feed geometry are lost.
    let boxes: Vec<Rect> = page.boxes.iter().enumerate().map(|(i, b)| ctx.forward_rect(ctx.moved.get(&i).unwrap_or(b))).collect();
    for (i, b) in boxes.iter().enumerate() {
        if b.x0 < 0 || b.y0 < 0 || b.x1 > img.w as i64 || b.y1 > img.h as i64 {
            ctx.note("crop", Touch::Damaged, i);
        }
    }
    Rendered {
        image: img,
        applied,
        damaged: ctx.damaged,
        overlapped: ctx.overlapped,
        inserted: ctx.inserted,
        out: ctx.out,
        line_boxes: boxes,
        rotated: ctx.rotated,
    }
}

fn apply_stage(spec: &StageSpec, mut img: Image, ctx: &mut Ctx) -> (Image, Value) {
    match spec.kind {
        Kind::Skew => geometry::skew(spec, &img, ctx),
        Kind::ScaleError => geometry::scale_error(spec, &img, ctx),
        Kind::FeedJitter => geometry::feed_jitter(spec, &img, ctx),
        Kind::TranslateCrop => geometry::translate_crop(spec, &img, ctx),
        Kind::Turn90 => orient::turn(90, &img, ctx),
        Kind::Turn180 => orient::turn(180, &img, ctx),
        Kind::Turn270 => orient::turn(270, &img, ctx),
        Kind::ExifOrientation => orient::exif_orientation(spec, &img, ctx),
        Kind::RotateBlock => orient::rotate_block(spec, &img, ctx),
        Kind::ResampleDpi => {
            let dpi = spec.i("dpi") as u32;
            let (nw, nh) = (
                (img.w as f64 * f64::from(dpi) / 300.0).round() as usize,
                (img.h as f64 * f64::from(dpi) / 300.0).round() as usize,
            );
            let out = img.resample_area(nw, nh);
            ctx.geo.push(GeoOp::Scale(f64::from(dpi) / 300.0));
            ctx.out.dpi = dpi;
            (out, json!({ "width": nw, "height": nh }))
        }
        k => {
            let info = match k {
                Kind::Defocus => sensor::defocus(spec, &mut img),
                Kind::MotionBlur => sensor::motion_blur(spec, &mut img),
                Kind::SensorNoise => sensor::sensor_noise(spec, &mut img),
                Kind::Streaks => sensor::streaks(spec, &mut img),
                Kind::Banding => sensor::banding(spec, &mut img),
                Kind::EdgeShadow => sensor::edge_shadow(spec, &mut img),
                Kind::UnevenIllumination => sensor::uneven_illumination(spec, &mut img),
                Kind::Tint => paper::tint(spec, &mut img),
                Kind::FibreTexture => paper::fibre_texture(spec, &mut img),
                Kind::ShowThrough => paper::show_through(spec, &mut img, ctx),
                Kind::Stains => paper::stains(spec, &mut img, ctx),
                Kind::FoldCrease => paper::fold_crease(spec, &mut img, ctx),
                Kind::Wrinkles => paper::wrinkles(spec, &mut img),
                Kind::PunchHoles => paper::punch_holes(spec, &mut img, ctx),
                Kind::Staples => paper::staples(spec, &mut img, ctx),
                Kind::DogEar => paper::dog_ear(spec, &mut img, ctx),
                Kind::TornCorner => paper::torn_corner(spec, &mut img, ctx),
                Kind::Fade => ink::fade(spec, &mut img),
                Kind::InkBleed => ink::ink_bleed(spec, &mut img),
                Kind::BrokenStrokes => ink::broken_strokes(spec, &mut img),
                Kind::TonerSpeckle => ink::toner_speckle(spec, &mut img),
                Kind::SaltPepper => ink::salt_pepper(spec, &mut img),
                Kind::ThermalFade => ink::thermal_fade(spec, &mut img),
                Kind::DotMatrix => ink::dot_matrix(spec, &mut img),
                Kind::HalftoneBg => ink::halftone_bg(spec, &mut img, ctx),
                Kind::Highlighter => marks::highlighter(spec, &mut img, ctx),
                Kind::PenMarks => marks::pen_marks(spec, &mut img, ctx),
                Kind::RubberStamp => marks::rubber_stamp(spec, &mut img, ctx),
                Kind::Scribble => marks::scribble(spec, &mut img, ctx),
                Kind::ColourMode => {
                    ctx.out.mode = if spec.s("mode") == "gray" { "gray" } else { "bw" };
                    ctx.out.threshold = spec.i("threshold") as u8;
                    json!({ "mode": ctx.out.mode, "threshold": ctx.out.threshold })
                }
                Kind::JpegQuality => {
                    ctx.out.quality = spec.i("quality") as u8;
                    json!({ "quality": ctx.out.quality })
                }
                Kind::Skew
                | Kind::ScaleError
                | Kind::FeedJitter
                | Kind::TranslateCrop
                | Kind::ResampleDpi
                | Kind::Turn90
                | Kind::Turn180
                | Kind::Turn270
                | Kind::ExifOrientation
                | Kind::RotateBlock => unreachable!("handled above"),
            };
            (img, info)
        }
    }
}
