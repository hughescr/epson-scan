//! Spike: Apple Vision text recognition from Rust via the objc2 crates.
//!
//! `vision-objc2 <image> [--mode url|data|cgimage] [--quads] [--candidates N]
//!   [--lang en-US,fr-FR] [--fast] [--no-correction]` prints the same JSON as
//! `vision-words.swift` (plus optional `quad` fields with `--quads`).
//! `vision-objc2 --languages` lists the languages Vision supports.
//! `vision-objc2 <image> --bench N` times N copies of the page (see `bench`).

use std::time::Instant;

use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::AnyObject;
use objc2::AnyThread;
use objc2_core_foundation::{CFData, CFRetained, CFString, CFURLPathStyle, CFURL};
use objc2_core_graphics::CGImage;
use objc2_foundation::{NSArray, NSData, NSDictionary, NSRange, NSString, NSURL};
use objc2_image_io::CGImageSource;
use objc2_vision::{
    VNImageRequestHandler, VNRecognizeTextRequest, VNRecognizedText, VNRequest,
    VNRequestTextRecognitionLevel,
};
use serde_json::{json, Map, Value};

type Res<T> = Result<T, String>;

#[derive(Clone)]
struct Opts {
    mode: Mode,
    quads: bool,
    candidates: usize,
    langs: Vec<String>,
    fast: bool,
    correction: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// `VNImageRequestHandler initWithURL:` - Vision reads and decodes the file.
    Url,
    /// `VNImageRequestHandler initWithData:` - Vision decodes in-memory bytes.
    Data,
    /// ImageIO CGImage then `initWithCGImage:` - what the Swift script does.
    CgImage,
}

/// Where the image comes from. Bytes mode never touches the disk after the read.
enum Input<'a> {
    Path(&'a str),
    Bytes(&'a [u8]),
}

// ---- the few unsafe call sites, wrapped so the rest of the file is safe code ----

/// Open the image through ImageIO. `CGImageSourceCreateImageAtIndex` is lazy for JPEG
/// (size known, pixels not decoded); PNG decodes eagerly here (measured ~0.12 s).
fn open_image(input: &Input) -> Res<CFRetained<CGImage>> {
    // SAFETY: options are None; the CF constructors take valid refs we just built.
    let src: CFRetained<CGImageSource> = unsafe {
        match input {
            Input::Path(p) => {
                let path = CFString::from_str(p);
                let url = CFURL::with_file_system_path(None, Some(&path), CFURLPathStyle::CFURLPOSIXPathStyle, false)
                    .ok_or("bad path")?;
                CGImageSource::with_url(&url, None)
            }
            Input::Bytes(b) => CGImageSource::with_data(&CFData::from_bytes(b), None),
        }
    }
    .ok_or("ImageIO cannot open image")?;
    // SAFETY: index 0, options None.
    unsafe { src.image_at_index(0, None) }.ok_or_else(|| "ImageIO cannot create CGImage".into())
}

fn image_size(input: &Input) -> Res<(f64, f64)> {
    let img = open_image(input)?;
    Ok((CGImage::width(Some(&img)) as f64, CGImage::height(Some(&img)) as f64))
}

fn make_handler(input: &Input, mode: Mode) -> Res<Retained<VNImageRequestHandler>> {
    let opts: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::new();
    match (mode, input) {
        (Mode::Url, Input::Path(p)) => {
            let url = NSURL::fileURLWithPath(&NSString::from_str(p));
            // SAFETY: empty options dictionary, any value type is fine.
            Ok(unsafe { VNImageRequestHandler::initWithURL_options(VNImageRequestHandler::alloc(), &url, &opts) })
        }
        (Mode::Data, Input::Bytes(b)) => {
            Ok(VNImageRequestHandler::initWithData_options(VNImageRequestHandler::alloc(), &NSData::with_bytes(b), &opts))
        }
        (Mode::Data, Input::Path(p)) => {
            let bytes = std::fs::read(p).map_err(|e| e.to_string())?;
            let data = NSData::with_bytes(&bytes);
            Ok(VNImageRequestHandler::initWithData_options(VNImageRequestHandler::alloc(), &data, &opts))
        }
        (Mode::CgImage, _) => {
            let img = open_image(input)?;
            // SAFETY: empty options dictionary.
            Ok(unsafe { VNImageRequestHandler::initWithCGImage_options(VNImageRequestHandler::alloc(), &img, &opts) })
        }
        (Mode::Url, Input::Bytes(_)) => Err("url mode needs a path".into()),
    }
}

fn make_request(o: &Opts) -> Retained<VNRecognizeTextRequest> {
    let req = VNRecognizeTextRequest::new();
    req.setRecognitionLevel(if o.fast {
        VNRequestTextRecognitionLevel::Fast
    } else {
        VNRequestTextRecognitionLevel::Accurate
    });
    req.setUsesLanguageCorrection(o.correction);
    let langs: Vec<Retained<NSString>> = o.langs.iter().map(|l| NSString::from_str(l)).collect();
    req.setRecognitionLanguages(&NSArray::from_retained_slice(&langs));
    req
}

/// Run `requests` on `handler`; returns seconds spent in `perform`.
fn perform(handler: &VNImageRequestHandler, reqs: &[&VNRecognizeTextRequest]) -> Res<f64> {
    let reqs: Vec<&VNRequest> = reqs.iter().map(|r| -> &VNRequest { r }).collect();
    let arr = NSArray::from_slice(&reqs);
    let t = Instant::now();
    handler.performRequests_error(&arr).map_err(|e| e.localizedDescription().to_string())?;
    Ok(t.elapsed().as_secs_f64())
}

/// Pixel box as the Swift script computes it: truncating Int() conversions.
fn px(x: f64, y: f64, w: f64, h: f64, iw: f64, ih: f64) -> [(&'static str, Value); 4] {
    [
        ("x", json!((x * iw) as i64)),
        ("y", json!(((1.0 - (y + h)) * ih) as i64)),
        ("w", json!((w * iw) as i64)),
        ("h", json!((h * ih) as i64)),
    ]
}

/// Normalised bounding box (origin bottom-left) of any detected-object observation.
fn bbox(o: &objc2_vision::VNDetectedObjectObservation) -> objc2_core_foundation::CGRect {
    // SAFETY: plain property getter on a live observation.
    unsafe { o.boundingBox() }
}

/// Corners as pixels, origin top-left: [topLeft, topRight, bottomRight, bottomLeft].
fn quad(o: &objc2_vision::VNRectangleObservation, iw: f64, ih: f64) -> Value {
    // SAFETY: plain property getters on a live observation.
    let pts = unsafe { [o.topLeft(), o.topRight(), o.bottomRight(), o.bottomLeft()] };
    Value::Array(pts.iter().map(|p| json!([p.x * iw, (1.0 - p.y) * ih])).collect())
}

/// Byte offset -> UTF-16 offset conversion for `boundingBoxForRange`.
fn words_utf16(s: &str) -> Vec<(usize, usize, &str)> {
    // \S+ runs, with (start, len) in UTF-16 code units.
    let mut out = Vec::new();
    let (mut u16pos, mut start): (usize, Option<(usize, usize)>) = (0, None);
    for (bi, c) in s.char_indices() {
        if c.is_whitespace() {
            if let Some((sb, su)) = start.take() {
                out.push((su, u16pos - su, &s[sb..bi]));
            }
        } else if start.is_none() {
            start = Some((bi, u16pos));
        }
        u16pos += c.len_utf16();
    }
    if let Some((sb, su)) = start {
        out.push((su, u16pos - su, &s[sb..]));
    }
    out
}

fn lines_json(req: &VNRecognizeTextRequest, o: &Opts, iw: f64, ih: f64) -> Res<Vec<Value>> {
    let mut lines = Vec::new();
    for obs in req.results().map(|r| r.to_vec()).unwrap_or_default() {
        let cands = obs.topCandidates(o.candidates);
        let Some(best) = cands.firstObject() else { continue };
        let s = best.string().to_string();
        let mut words = Vec::new();
        for (loc, len, w) in words_utf16(&s) {
            let text: &VNRecognizedText = &best;
            // SAFETY: documented fallible message; range is inside the string.
            let rect = unsafe { text.boundingBoxForRange_error(NSRange::new(loc, len)) }
                .map_err(|_| format!("no box for word '{w}' in line '{s}'"))?;
            let b = bbox(&rect);
            let mut m = Map::new();
            m.insert("text".into(), json!(w));
            for (k, v) in px(b.origin.x, b.origin.y, b.size.width, b.size.height, iw, ih) {
                m.insert(k.into(), v);
            }
            if o.quads {
                m.insert("quad".into(), quad(&rect, iw, ih));
            }
            words.push(Value::Object(m));
        }
        let mut m = Map::new();
        m.insert("text".into(), json!(s));
        m.insert("confidence".into(), json!(best.confidence()));
        m.insert("candidates".into(), json!(cands.iter().map(|c| c.string().to_string()).collect::<Vec<_>>()));
        m.insert("words".into(), Value::Array(words));
        let b = bbox(&obs);
        for (k, v) in px(b.origin.x, b.origin.y, b.size.width, b.size.height, iw, ih) {
            m.insert(k.into(), v);
        }
        if o.quads {
            m.insert("quad".into(), quad(&obs, iw, ih));
        }
        lines.push(Value::Object(m));
    }
    Ok(lines)
}

/// Full single-page pipeline. Returns (json, perform seconds).
fn ocr(input: &Input, o: &Opts) -> Res<(Value, f64)> {
    autoreleasepool(|_| {
        let t0 = Instant::now();
        let (iw, ih) = image_size(input)?;
        let t1 = t0.elapsed().as_secs_f64();
        let handler = make_handler(input, o.mode)?;
        let req = make_request(o);
        let t2 = t0.elapsed().as_secs_f64();
        let secs = perform(&handler, &[&req])?;
        let t3 = t0.elapsed().as_secs_f64();
        let lines = lines_json(&req, o, iw, ih)?;
        if std::env::var_os("VISION_PHASES").is_some() {
            eprintln!("phases: size {t1:.3} handler {:.3} perform {:.3} lines {:.3}", t2 - t1, t3 - t2, t0.elapsed().as_secs_f64() - t3);
        }
        Ok((json!({"width": iw as i64, "height": ih as i64, "seconds": secs, "lines": lines}), secs))
    })
}

fn languages() -> Res<Vec<String>> {
    let req = VNRecognizeTextRequest::new();
    // SAFETY: plain query method.
    let l = unsafe { req.supportedRecognitionLanguagesAndReturnError() }.map_err(|e| e.localizedDescription().to_string())?;
    Ok(l.iter().map(|s| s.to_string()).collect())
}

/// Throughput test on `n` copies of the in-memory page.
fn bench(bytes: &[u8], o: &Opts, n: usize, threads: usize) -> Res<()> {
    let run_ms = |name: &str, f: &dyn Fn() -> Res<usize>| -> Res<()> {
        let t = Instant::now();
        let words = f()?;
        let el = t.elapsed().as_secs_f64();
        println!("{name:<28} {n} pages  {el:.3}s total  {:.3}s/page  {:.2} pages/s  ({words} words total)", el / n as f64, n as f64 / el);
        Ok(())
    };
    let count = |v: &Value| v["lines"].as_array().map_or(0, |l| l.iter().map(|x| x["words"].as_array().map_or(0, |w| w.len())).sum());
    // 1. sequential, fresh request + handler each page
    run_ms("sequential, new request", &|| {
        let mut w = 0;
        for _ in 0..n { w += count(&ocr(&Input::Bytes(bytes), o)?.0); }
        Ok(w)
    })?;
    // 2. sequential, ONE request object reused for every page
    run_ms("sequential, reused request", &|| {
        let req = make_request(o);
        let mut w = 0;
        for _ in 0..n {
            autoreleasepool(|_| -> Res<()> {
                let input = Input::Bytes(bytes);
                let (iw, ih) = image_size(&input)?;
                let h = make_handler(&input, o.mode)?;
                perform(&h, &[&req])?;
                w += count(&json!({"lines": lines_json(&req, o, iw, ih)?}));
                Ok(())
            })?;
        }
        Ok(w)
    })?;
    // 3. parallel: `threads` workers, each with its own request/handler
    run_ms(&format!("parallel x{threads} threads"), &|| {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let total = std::sync::atomic::AtomicUsize::new(0);
        let err = std::sync::Mutex::new(None::<String>);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    if next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= n { break; }
                    match ocr(&Input::Bytes(bytes), o) {
                        Ok((v, _)) => { total.fetch_add(count(&v), std::sync::atomic::Ordering::Relaxed); }
                        Err(e) => { *err.lock().unwrap() = Some(e); break; }
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        Ok(total.into_inner())
    })?;
    // 4. one perform() call carrying n requests on one handler (same image)
    run_ms("one perform, n requests", &|| {
        autoreleasepool(|_| -> Res<usize> {
            let input = Input::Bytes(bytes);
            let (iw, ih) = image_size(&input)?;
            let h = make_handler(&input, o.mode)?;
            let reqs: Vec<_> = (0..n).map(|_| make_request(o)).collect();
            let refs: Vec<&VNRecognizeTextRequest> = reqs.iter().map(|r| &**r).collect();
            perform(&h, &refs)?;
            let mut w = 0;
            for r in &refs { w += count(&json!({"lines": lines_json(r, o, iw, ih)?})); }
            Ok(w)
        })
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut o = Opts { mode: Mode::Url, quads: false, candidates: 3, langs: vec!["en-US".into()], fast: false, correction: true };
    let (mut path, mut bench_n, mut threads, mut list) = (None, None, 8usize, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--mode" => o.mode = match it.next().map(String::as_str) { Some("url") => Mode::Url, Some("data") => Mode::Data, Some("cgimage") => Mode::CgImage, _ => return eprintln!("bad --mode") },
            "--quads" => o.quads = true,
            "--fast" => o.fast = true,
            "--no-correction" => o.correction = false,
            "--candidates" => o.candidates = it.next().and_then(|v| v.parse().ok()).unwrap_or(3),
            "--lang" => o.langs = it.next().map(|v| v.split(',').map(String::from).collect()).unwrap_or_default(),
            "--bench" => bench_n = it.next().and_then(|v| v.parse().ok()),
            "--threads" => threads = it.next().and_then(|v| v.parse().ok()).unwrap_or(8),
            "--languages" => list = true,
            p => path = Some(p.to_string()),
        }
    }
    let result = (|| -> Res<()> {
        if list {
            println!("{}", languages()?.join("\n"));
            return Ok(());
        }
        let path = path.ok_or("usage: vision-objc2 <image> [options]")?;
        if let Some(n) = bench_n {
            let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
            o.mode = Mode::Data; // production path: in-memory bytes
            return bench(&bytes, &o, n, threads);
        }
        let (v, secs) = if o.mode == Mode::Data {
            let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
            ocr(&Input::Bytes(&bytes), &o)?
        } else {
            ocr(&Input::Path(&path), &o)?
        };
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
        eprintln!("perform: {secs:.3}s");
        Ok(())
    })();
    if let Err(e) = result {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::words_utf16;

    #[test]
    fn utf16_offsets_ascii() {
        assert_eq!(words_utf16("In reply  to:"), vec![(0, 2, "In"), (3, 5, "reply"), (10, 3, "to:")]);
    }

    #[test]
    fn utf16_offsets_bmp_non_ascii() {
        // 'é' is 2 UTF-8 bytes but 1 UTF-16 unit; byte offsets would be wrong from here on.
        assert_eq!(words_utf16("Café naïve"), vec![(0, 4, "Café"), (5, 5, "naïve")]);
    }

    #[test]
    fn utf16_offsets_astral() {
        // U+1F600 is 4 UTF-8 bytes and 2 UTF-16 units; NBSP (U+00A0) is whitespace to \S.
        assert_eq!(words_utf16("a\u{1F600}b\u{A0}c"), vec![(0, 4, "a\u{1F600}b"), (5, 1, "c")]);
    }
}
