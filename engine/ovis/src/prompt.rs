//! The one prompt this engine ever runs, pre-tokenised.
//!
//! Rendered from the model's chat template with the OCR instruction from the
//! ATH-MaaS/OvisOCR2 model card (user turn: image, then text; thinking
//! disabled), then tokenised once with the model's tokenizer. Only the image
//! token run in the middle varies with the page grid. The ids are checked
//! against the reference dumps in `tests/parity.rs`.

/// `<|im_start|>user\n<|vision_start|>`
pub const PREFIX: [i32; 4] = [248045, 846, 198, 248053];

/// `<|vision_end|>\nExtract all readable content ... paraphrasing.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
pub const SUFFIX: [i32; 123] = [
    248054, 198, 28014, 660, 32680, 2144, 494, 279, 2099, 303, 5629, 3611, 5122, 1906, 321, 2468, 279, 1067, 430, 264, 3074, 70703, 2128, 13, 1690, 25296, 466,
    5167, 11, 3875, 1070, 1608, 449, 9032, 2099, 4619, 25, 361, 1827, 2212, 420, 3519, 3359, 1944, 14717, 2282, 49798, 3369, 49798, 1246, 49798, 14430, 7563,
    17438, 1, 74900, 1332, 2047, 11, 1844, 11, 1245, 11, 5445, 513, 29619, 3618, 13534, 29689, 310, 498, 15, 11, 220, 16, 15, 15, 15, 553, 14606, 52264, 430,
    94535, 13, 14606, 12269, 430, 9032, 25, 361, 1938, 29, 25573, 1938, 13867, 3922, 3014, 660, 975, 1414, 430, 5129, 70703, 13, 78503, 279, 3889, 1414, 1973,
    14053, 466, 60134, 93144, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271,
];

pub const IMAGE_TOKEN: i32 = 248056;
/// `<|im_end|>`: the real end of the assistant turn.
pub const IM_END: i32 = 248046;
/// `<|endoftext|>` (config.json's eos_token_id); also treated as a stop.
pub const END_OF_TEXT: i32 = 248044;

/// Full prompt ids for a page with `image_tokens` merged visual tokens.
pub fn ids(image_tokens: usize) -> Vec<i32> {
    let mut v = Vec::with_capacity(PREFIX.len() + image_tokens + SUFFIX.len());
    v.extend_from_slice(&PREFIX);
    v.extend(std::iter::repeat_n(IMAGE_TOKEN, image_tokens));
    v.extend_from_slice(&SUFFIX);
    v
}

/// Multimodal RoPE positions `[3][L]` (t, h, w) for the prompt, plus the
/// delta to add to a decode step's cache offset (mlx-vlm `get_rope_index`).
/// `th`, `tw`: merged token grid (patch grid / 2).
pub fn mrope_positions(th: usize, tw: usize) -> ([Vec<i32>; 3], i32) {
    let pre = PREFIX.len();
    let n_img = th * tw;
    let l = pre + n_img + SUFFIX.len();
    let mut p = [vec![0i32; l], vec![0i32; l], vec![0i32; l]];
    for i in 0..pre {
        for a in &mut p {
            a[i] = i as i32;
        }
    }
    let base = pre as i32;
    for r in 0..th {
        for c in 0..tw {
            let i = pre + r * tw + c;
            p[0][i] = base;
            p[1][i] = base + r as i32;
            p[2][i] = base + c as i32;
        }
    }
    let next = base + th.max(tw) as i32;
    for j in 0..SUFFIX.len() {
        for a in &mut p {
            a[pre + n_img + j] = next + j as i32;
        }
    }
    let last = next + SUFFIX.len() as i32 - 1;
    (p, last + 1 - l as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_grid_positions() {
        // 22x56 patches -> 11x28 tokens; reference rope delta -280.
        let (p, delta) = mrope_positions(11, 28);
        assert_eq!(delta, -280);
        assert_eq!(p[0].len(), 4 + 308 + 123);
        assert_eq!((p[0][4], p[1][4], p[2][4]), (4, 4, 4));
        assert_eq!((p[0][311], p[1][311], p[2][311]), (4, 14, 31));
        assert_eq!(p[0][312], 32);
    }
}
