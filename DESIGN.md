# scand: feeder to searchable PDF on the Desktop

Goal: the owner loads a multi-page document in the feeder of an Epson ES-C320W
scanner and turns the scanner on. With no further effort, a multi-page, OCR'd,
searchable PDF with a sensible filename appears on `~/Desktop`.

Each PDF page shows the scan image, with an invisible text layer whose words sit
exactly over the printed words. Apple Vision supplies word positions and the
text. In a later stage Haiku corrects the text; positions always come from
Vision.

## Components

| Part | Language | Job |
|---|---|---|
| `scand` (working name) | Rust, one signed binary, run as a LaunchAgent | Finds the scanner, watches the feeder, scans over ESC/I-2, spools pages, drops blank sides, runs OCR, writes the PDF, names it, saves it to the Desktop, posts notifications |
| Vision bridge | Rust bindings (the `objc2` family of crates) or one small Swift helper, `vision-ocr` | Runs Vision text recognition on one page side; returns lines, **word boxes** and top-3 candidates per line. A spike decides; the Swift helper is the fallback |
| Language model | External: Claude Code CLI or the Anthropic Messages API | Filename (Stage 1); text correction (Stage 2) |

A LaunchAgent is a per-user background program that launchd (the macOS service
manager) starts at login and keeps running in the login session.

### Why Rust

- **One signed binary with a stable identity.** macOS ties Local Network
  permission and Desktop folder access to the program's code signature. A
  single, consistently signed binary keeps those grants across updates. A
  TypeScript/Bun orchestrator plus helpers would spread that identity over
  several programs and an interpreter.
- **Pixel work is batch numeric work.** Thresholding, downsampling and cropping
  run over whole images; Rust does this without per-pixel interpreter cost.
- **The PDF writer must emit any stream filter.** The layered PDF (Stage 3)
  needs CCITT G4 or JBIG2 streams. CoreGraphics chooses stream compression
  itself and cannot emit either, so the PDF is written by Rust code with a
  low-level PDF writing crate. The candidate is `pdf-writer`; to be confirmed.
  There is no CoreGraphics PDF helper.

Swift is used only if the Vision spike shows the Rust bindings are not
workable.

## Stages

A spike is a short experiment that answers one question before code depends
on the answer.

| Stage | Content | Exit test |
|---|---|---|
| 0 | Spikes: trigger (Start button, feeder "loaded" value); Vision from Rust vs Swift helper; Claude Code CLI sign-in from a LaunchAgent | Each spike answered and written into this document |
| 1 | End to end without text correction: daemon, trigger, ESC/I-2 scan (port of the prototype driver), spool, blank-side drop, Vision OCR, plain PDF (page JPEG plus invisible text placed from Vision word boxes), Haiku filename, Desktop save, notification | A loaded feeder plus power-on yields a named, searchable PDF on the Desktop. **This stage alone meets the goal.** |
| 2 | Haiku text correction: blind-read windows, votes, disputes, guardrail | Ground-truth CER tests show the merge never scores worse than Vision |
| 3 | Layered PDF (MRC) and image-region detection | Only if Stage 1 file size or look proves inadequate |
| 4 | Handwriting and rotated text; resolution experiments | Per the experiments below |

The current OCR evidence is one page (the test letter). Build the ground-truth
set before Stage 2 work starts.

## Scanner

### Measured facts (2026-12-06, ES-C320W on the LAN)

Bonjour is Apple's name for local-network service announcements (multicast
DNS plus DNS service discovery). The scanner announces itself as
`ES-C320W Scanner`, hostname `Scanner.local.`:

| Service | Port | Protocol |
|---|---|---|
| `_scanner._tcp` | 1865 | ESC/I-2, Epson's native scanning protocol |
| `_uscan._tcp` | 443 | eSCL 2.9, the standard HTTP scanning protocol (also called AirScan) |

The TXT record includes `scannerAvailable=1`, `duplex=T`, `is=adf`.

- **eSCL status.** `GET /eSCL/ScannerStatus` (HTTPS, self-signed certificate)
  returns `<pwg:State>Idle</pwg:State>` and
  `<scan:AdfState>ScannerAdfEmpty</scan:AdfState>`. It needs no lock, so it is
  the cheap way to ask "is paper loaded". The loaded value is expected to be
  `ScannerAdfLoaded` (standard eSCL); **not yet observed on this device.**
- **ESC/I-2 `STAT`** with an empty feeder returns `#ERRADF PE` (paper empty).
  It requires taking the scanner's job lock.
- **ESC/I-2 `INFO` and `CAPA`** list no push-button token. Whether a Start
  button press is visible over the network is unknown.
- **`CAPA` highlights:** duplex, skew correction, auto crop, double-feed
  detection, resolutions 50–600 dpi, JPEG quality 1–100, 24-bit colour and
  8-bit mono.
- **eSCL scanning** offers JPEG and PDF at 100/200/300/600 dpi but no
  JPEG-quality control.

Scanning therefore stays on ESC/I-2: the prototype driver works and gives
quality control. eSCL is used for status only.

The self-signed eSCL certificate is accepted for this scanner only: pin it on
first contact rather than turning off certificate checks.

### Buttons

As best identified, from Epson convention rather than the manual: power,
Wi-Fi connect (chain-link icon), Wi-Fi, Stop (triangle in circle), Start
(vertical bar in diamond).

### ESC/I-2 session (port of the prototype driver)

All integers big-endian.

1. TCP connect to port 1865; read the welcome frame.
2. **Frames.** 12-byte header: `IS`, 2-byte type, 2-byte `0x000c`, 4-byte
   payload size; then the payload.
3. **Lock.** Frame type `0x2100` with the 7-byte payload SANE uses
   (`01 a0 04 00 00 01 2c`). Reply byte `0x06` means granted.
4. **Passthrough** (type `0x2000`): an 8-byte data header (payload length,
   expected reply length), then the payload. First send `FS X`
   (`0x1c 0x58`) to enter ESC/I-2 mode; `0x06` is ACK.
5. **Commands.** Four letters, `x`, then 7 hex digits of payload length. The
   reply starts with a 12-byte head of the same form, followed by `#`-tokens
   (3-letter name, then value). A non-zero length in the head means more data
   to read. Numbers in token values: `d` + 3 decimal digits, `i` + 7 decimal
   digits, `x` + 7 hex digits.
6. **Scan.** `STAT` (refuse to scan on any `#err`), then `PARA` with
   `#ADFDPLXSKEWCRP #COLC024#FMTJPG #JPGdNNN#RSMdNNN#RSSdNNN#BSZi1048576#ACQ…`:
   feeder, duplex, skew correction, crop; 24-bit colour; scanner JPEG at
   quality NNN; resolution; 1 MiB block size; acquisition area 8.5 × 14 in.
   Then `TRDT` to start, then `IMG ` repeatedly. `IMG ` tokens: `typ` names
   the side (A front, B back) and applies to the whole reply; `pst` page start
   (width, padding, height estimate); `pen` page end (width, height); `err`
   scanner error; `atn CAN` cancelled at the scanner; `lft d000` no sheets
   left.
7. **Finish.** `FIN `, then unlock (type `0x2101`) and close. Always unlock,
   also on error.

Each side's data must start with the JPEG marker `FF D8`. In raw mode (not
used), rows are padded (2545 px arrived as 2560 px rows) and the stride comes
from total bytes ÷ page-end height, not from the `pst` padding field.

Double-feed detection is in `CAPA` but the prototype does not enable it. The
`PARA` token for it is not yet known (open question).

## Trigger

**Primary.** The daemon browses Bonjour. When the scanner appears and eSCL
status says paper is loaded, it waits a short settle delay (a few seconds,
configurable) and scans.

**More documents while the scanner stays on.** The feeder going from empty to
loaded starts the same settle delay and scan.

**Start button (spike).** Watch eSCL status and ESC/I-2 `STAT` while pressing
Start. Also check whether the scanner tries to contact the computer: Epson's
own software uses a push protocol on port 2968 (details unverified).

**Polling rules.** Poll eSCL status with short connections, only while the
scanner is announced. Never hold the ESC/I-2 lock while idle: it blocks other
clients.

### State machine

A pure function from (state, event) to (state, actions), so it is unit-tested
without a scanner.

| State | Event | Next state | Action |
|---|---|---|---|
| Absent | scanner appears, feeder loaded | Settling | start settle timer |
| Absent | scanner appears, feeder empty | Waiting | — |
| Waiting | feeder empty → loaded | Settling | start settle timer |
| Settling | feeder empty again | Waiting | cancel timer |
| Settling | timer expires, still loaded | Scanning | start a job |
| Scanning | job done, feeder empty | Waiting | — |
| Scanning | job done, paper still in feeder | Settling | start settle timer |
| Scanning | job failed, paper still in feeder | Blocked | notify |
| Scanning | job done, scanner gone | Absent | — |
| Scanning | job failed, scanner gone | Absent | notify |
| Blocked | feeder empty (or status leaves its error state) | Waiting | — |
| not Scanning | scanner disappears | Absent | cancel timer if Settling |
| Scanning | scanner disappears | Scanning | none; the job reports its own outcome |

Blocked stops a jam from causing a scan loop. Only the job ends Scanning, so a
scanner that drops off and re-announces mid-job cannot start a second job. The eSCL values for a jam or an
open cover are not yet observed (trigger spike).

## Document flow

One job per feeder load:

1. **Scan** all sheets duplex as scanner-native JPEG.
2. **Spool.** Write each side to a spool directory (a per-job folder under
   `~/Library/Application Support/scand/`) as soon as it arrives, before any
   OCR. Sides are numbered by sheet and side, so page order is fixed.
3. **Vision pass** on each side.
4. **Drop blank sides:** no Vision text and near-zero ink. The ink threshold is
   tuned on real blank sides (open question).
5. **Text correction** (Stage 2 only).
6. **Assemble** one PDF in page order.
7. **Name** it (see Filename).
8. **Save.** Write to a hidden temporary file in `~/Desktop`, then rename it to
   the final name. Never leave a half-written file under the final name. The
   rename must not replace an existing file (macOS `renamex_np` with
   `RENAME_EXCL`); on a name collision, add a numeric suffix (` (2)`, ` (3)`, …)
   and retry.
9. **Notify:** a macOS notification on success, jam, or failure.
10. **Clean up.** Delete the spool only after the PDF is safely on the Desktop.

### Failure rules

- **Scanned pages are never lost.** The spool stays until the PDF is saved. At
  start-up, the daemon finishes any job left in the spool and reports it.
- **Language-model failure.** Produce a Vision-only PDF and say so in the
  notification. A failed filename call falls back to the default name.
- **Jam mid-document.** Keep the pages scanned so far and build the PDF from
  them. A side whose transfer did not finish (no `pen` page end) is left out.
  The notification says the document is incomplete, from which sheet to
  rescan, and that `err ADF PJ` only clears by opening and closing the cover
  (the Stop button does not clear it).

## Filename

Send the OCR text of the first one or two pages (text, not images) to Haiku
and ask for `YYYY-MM-DD Sender – Subject`. Use the document's own date when it
has one, otherwise the scan date.

Sanitise for the filesystem: no `/` or `:`, no control characters, no leading
dot, collapsed whitespace, bounded length. If the call fails, use
`Scan YYYY-MM-DD HHMM`.

## Per-page OCR

### Vision pass (Stage 1)

About 0.2 s per page side (measured). Settings carried over from the
prototype: accurate recognition level, language correction on, `en-US`.

Output per line: text, confidence, line box, top-3 candidate strings, and
per-word boxes (`VNRecognizedText.boundingBox(for: range)`). Words are runs of
non-space characters. If Vision gives no box for a word, fail loudly rather
than guess one. Coordinates are pixels, origin top-left.

In Stage 1 the Vision text is the text layer.

### Haiku correction (Stage 2)

1. **Sliding windows.** Group Vision's lines into columns, then cut overlapping
   windows so that every line is read at least twice with different neighbours
   and no line is only ever seen at a window edge. Window size and overlap are
   parameters (the prototype used 8 lines with a stride of 4, height capped at
   900 px, 12 px padding). Windows give Haiku paragraph context; band-sized
   windows keep the crop at full resolution.
2. **Blind Haiku reads, in parallel.** Haiku never sees Vision's text.
   (Tested: when shown Vision's draft, Haiku copied the "B-l" error on the PNG;
   blind reads got "B-1" every time.) The prompt asks for the printed text
   exactly as printed, one output line per printed line: read the glyphs, do
   not correct spelling or guess what a code should be, ignore show-through
   from the back of the paper, write `[?]` for an unreadable character, reply
   with only the transcription.
3. **Votes and disputes.** Each window reading is word-aligned to Vision's
   words, so every Vision word gets one or two Haiku votes. Vision + all votes
   agree → accept. Otherwise it is a dispute: one more request per page side
   shows each disputed word enlarged (up to 4×), its line as context, and the
   candidate readings (Vision, Haiku votes, Vision's alternates), asking what
   the glyphs show, shapes first.
4. **Guardrail.** A window whose reading differs >30 % from confident Vision
   text (mean line confidence above 0.8) is ignored and flagged. Positions
   always come from Vision's word boxes.
5. **Missed text (later).** Vision occasionally misreads or skips small text
   next to logos. A low-res whole-page Haiku call can list text that matches
   no Vision line; add it only if Vision's top candidates in that area support
   it.

Request granularity is a parameter, not fixed at 8 lines. Measured on the test
letter (see Language-model access): one request for the whole page side gave the
same 207 words on every run, including the two places that Vision gets wrong, in
2.7 s. So the starting point for Stage 2 is two independent reads per side: one
of the whole side, and one of two or three overlapping bands at full resolution.
Each read is its own CLI process, which keeps reads independent as the
blind-read rule needs. That is roughly 3 to 4 requests per side instead of 12.
The ground-truth tests decide the final sizes: the whole-side image is
downscaled by the API (4,668 input tokens for an 8.5-megapixel scan), so small
print is the case to test before trusting large windows.

Model input: send grayscale PNG crops. Cost depends on pixel count, not file
size.

## Language-model access

One interface, two backends:

| Backend | How | Notes |
|---|---|---|
| (a) Claude Code CLI | Spawn `claude -p` (headless mode) | Uses the owner's Claude subscription; works from any language. The Agent SDK is only a wrapper around this CLI, so it is not a language constraint |
| (b) Messages API | HTTP with an API key, or a compatible local proxy | Any Anthropic-Messages-compatible endpoint can stand in for Haiku. Whether a given proxy passes images through is untested |

### Measured: backend (a)

One Haiku call transcribing one line image, sent as a base64 image block on
stdin. Same image, same result ("REF 207B / 1101 14") in both setups:

| | Default setup | Stripped down |
|---|---|---|
| Fixed input tokens per call | 34,328 | 645 (image and system prompt included) |
| Wall-clock | 5.0 s | 1.3–1.5 s |
| API time | 2.1 s | 0.6–0.8 s |
| Output tokens | 248 (235 thinking) | 13 |

The default setup loads Claude Code's built-in tool definitions, the owner's
settings, plugins and MCP servers (external tool connections). The stripped
setup is the one `scand` uses:

    claude -p --model haiku --effort low \
      --tools "" --strict-mcp-config --setting-sources "" \
      --disable-slash-commands --no-session-persistence \
      --system-prompt "…" \
      --input-format stream-json --output-format stream-json --verbose

Do not use `--bare`: it never reads the subscription sign-in, only an API key.

A long-lived CLI process is not used for window reads: its messages share one
conversation, so later reads would see earlier ones.

### Measured: whole page side in one request

Test letter front, 2545 × 3328 px JPEG, one request, stripped-down CLI, three
runs per model. All nine transcripts were word-for-word identical (207 words)
and include "B-1" and the logo heading, the two places Vision gets wrong. The
transcript was compared against Vision's text, not against a hand-checked
one.

| Model | Wall-clock | Input tokens | Output tokens |
|---|---|---|---|
| Haiku | 2.7 s | 4,668 | 474 |
| `luna` (OpenAI, via the local proxy) | 7.5–7.8 s | 4,099 | 342 |
| `deepseek-flash` (via the local proxy) | 5.3–12.9 s | 1,480 | 953–3,085 |

One typed page is not evidence about small print, forms or handwriting.

### Measured: parallelism

64 single-line Haiku requests, stripped-down CLI, one process each, through
the local proxy. No request was refused at any level, so the subscription's
rate limit was not reached.

| In parallel | Time for 64 | Requests per second |
|---|---|---|
| 8 | 22.1 s | 2.9 |
| 16 | 16.0 s | 4.0 |
| 32 | 9.0 s | 7.1 |
| 64 | 6.3 s | 10.2 |

Parallelism is a setting; back off when a request is refused.

### Open

- Whether `claude -p` finds its sign-in when spawned from a LaunchAgent. The
  measurement ran in a shell that had `ANTHROPIC_BASE_URL` set to a local
  proxy; a LaunchAgent does not inherit that.
- How cached input tokens count against subscription limits.
- The subscription's actual rate limit, and behaviour without the local proxy.

### Privacy

Page images and text go to whichever model provider is configured. Haiku through
the Claude subscription is the default. Other models through the local proxy
send the page to their own providers (OpenAI for `luna`, DeepSeek for
`deepseek-flash`). Vision-only mode is the offline option.

## PDF output

### Plain PDF (Stage 1)

Per page: the scanner's JPEG fills the page, embedded as-is (DCT stream, no
re-encode). Each word is drawn invisibly in its box (PDF text rendering mode
3), font size from box height, horizontal scale stretched to the box width, so
search highlights land on the printed word.

Open questions for the writer: confirm `pdf-writer` covers text rendering
mode, horizontal scaling and pre-encoded image streams; choose the font (a
standard font covers Latin text only; other scripts need an embedded font with
a Unicode map).

### PDF page layout: mixed raster content (MRC, Stage 3)

MRC splits a page into layers, each compressed the way that suits it. Layers,
bottom to top:

1. **Background:** the page at low resolution (about 100–150 dpi), JPEG. Holds
   paper tone, logos, light shading. Text pixels are painted over with the
   surrounding paper colour first ("inpainting"), so text does not appear twice
   as a blurry ghost.
2. **Image regions:** each detected photo or logo cut from the full-resolution
   scan and placed as its own JPEG (higher quality, ~300 dpi) at its exact spot.
3. **Text stencil:** a 1-bit mask of ink pixels at full resolution, lossless
   (CCITT G4 or **lossless** JBIG2; never lossy JBIG2, whose symbol reuse can
   silently swap digits). Filled with the text colour; for coloured text
   (stamps, signatures) use one stencil per colour or a small low-res colour
   layer behind the stencil (full three-layer MRC).
4. **Invisible OCR text** from Vision (Stage 1) or the Vision + Haiku merge
   (Stage 2).

Finding ink pixels: adaptive thresholding (e.g. Sauvola), applied only inside
Vision's text boxes so photos and logos are never binarised.

Open question: which Rust encoder produces the G4 or lossless JBIG2 data;
`pdf-writer` only writes the stream.

### Image-region detection (experiments to run)

1. Vision saliency request (objectness-based) on the full page → candidate boxes.
2. Drop candidates that mostly overlap Vision text boxes (and, where available,
   Vision document-layout tables, lists, barcodes).
3. Keep what is left only if it has real tonal or colour variation (rejects
   coffee stains, shadows, fold lines).
4. Fallback rule if saliency misses things: regions outside text boxes with many
   mid-tone or coloured pixels count as images.

Test pages: a letter with a logo, a page with a photo, a coloured form, a page
with a stamp or signature. Measure: regions found vs. drawn by hand, false hits,
and final PDF size vs. the all-JPEG version.

## Handwriting and rotated text (Stage 4)

Not yet handled: the prototype Vision script keeps only upright bounding
boxes, the window grouping assumes horizontal lines, and the PDF text layer
assumes upright words. Required changes:

1. **Keep Vision's quadrilaterals.** Record the four corners of every line and
   word (`topLeft`, `topRight`, `bottomRight`, `bottomLeft` on the observation and
   on each word's rectangle), plus the line angle.
2. **Separate rotated lines.** Lines more than ~3° off horizontal (and anything
   Haiku or a heuristic marks as handwriting) leave the sliding-window path and
   are processed one region at a time.
3. **Deskew before reading.** Cut each rotated line or note with a perspective
   transform from its quadrilateral to an upright rectangle, so Haiku reads it
   level. Group nearby lines with the same angle into one region for context.
4. **Stronger reader for handwriting.** Haiku reads handwriting less reliably
   than typed text; send handwriting regions (or only their disputes) to a
   stronger model, and record per-word confidence in the report.
5. **PDF text at the right angle.** Draw invisible words with a rotated text
   matrix built from the word's quadrilateral, so selection and search
   highlights follow the diagonal ink.
6. **Keep handwriting as image, not stencil.** 1-bit thresholding loses faint
   pencil and coloured ink; put handwriting regions in the image layer
   (greyscale or colour, ~300 dpi) and keep the OCR text over them.
7. **Open question for the experiments:** whether Vision finds strongly
   rotated text at all. If it misses notes beyond some angle, add a fallback:
   detect ink outside known text, try rotations, and run Vision again on the
   rotated crop.

## Resolution experiments (Stage 4)

Scan once at the highest useful resolution and downsample each PDF layer
separately (stencil ~300 dpi, photos ~150–200 dpi, background ~100 dpi).
Test pages: typed letter, tiny print (receipt or footnotes), diagonal handwritten
note in pen and in pencil. Scan each at 300 and 600 dpi; compare OCR error rate
per method, scan time per side, and final PDF size. Expected default: 300 dpi;
600 dpi only if handwriting or sub-6-pt print measurably improves.

## macOS permissions and packaging

| Permission | Why |
|---|---|
| Local Network | Required for background programs on recent macOS to reach LAN devices (Bonjour, eSCL, ESC/I-2) |
| Desktop folder access | Writing the PDF to `~/Desktop` |
| Notifications | Success, jam and failure messages |

All three attach to the binary's code signature, so every build is signed
with the same identity. A LaunchAgent plist starts `scand` at login and keeps
it running.

Open questions: how the Local Network prompt is raised and granted for a
binary started by launchd (it may need an embedded Info.plist with a usage
description and the Bonjour service types); whether posting notifications
needs `scand` wrapped in a minimal app bundle.

## Testing (TDD)

- A small ground-truth set of pages (start with the test letter; add small print,
  forms, handwriting, a photo), each with a hand-checked transcript.
- Metric: character error rate (CER: character edits needed to reach the true
  text, divided by its length) for Vision alone, Haiku alone, and merged,
  plus a list of changed tokens. The merge must never score worse than Vision.
- Unit tests for the aligner (splits, merges, insertions, deletions) and the
  guardrail; golden-file test that the PDF text layer extracts back to the
  merged text with boxes within N px of Vision's.
- ESC/I-2 framing and token parsing, tested against recorded byte fixtures.
- A fake scanner (a local TCP server replaying a recorded session) for
  end-to-end tests without hardware.
- Atomic save and name-collision logic.
- The trigger state machine (appear, loaded, settle, scan, empty, loaded
  again; jam and Blocked) as a pure function with unit tests.

## Measured so far (test letter, 300 dpi, 2026-12-06)

- Scanner, raw colour 300 dpi: ~1.5 s to first data, ~10.5 s/side over Wi-Fi,
  28 s for one duplex page (25 MB/side).
- Scanner, native JPEG q95 300 dpi: ~3.6 s to first data, ~1.8 s/side,
  7.8 s for one duplex page (4.1 MB/side). Paper speed, not Wi-Fi, is now the limit.
- Scanner, native JPEG q10 300 dpi: 6.1 s for one duplex page, ~0.25 MB/side
  (~1/16 of q95). Text stays crisp and readable; paper texture turns into flat
  blocks, the background greys, and a vertical seam appears down the page
  (likely a boundary between the scanner's internal image strips). Fine for OCR,
  poor as the kept image. Not yet OCR-tested.
- A paper-jam error (`err ADF PJ`) stays lit until the cover is opened and closed;
  the Stop button does not clear it.
- Vision: ~0.2 s/page; body text identical at JPEG q10–q95 and PNG (JPEGs
  encoded from the raw scan, not scanner-native). Errors: "B-l" for "B-1";
  garbled small heading by the logo.
- Haiku on tiles: no errors at any quality, but no positions.
- Claude Code CLI, one Haiku call on one line image: see Language-model access.

## Line-by-line correction test (Vision draft shown to Haiku)

- PNG: fixed the logo heading; kept Vision's "B-l" (anchored on the draft).
- JPEG q10: fixed "B-1" (its note cited knowing the form, i.e. a guess from
  meaning, not glyphs); kept a stray "-"; dropped "RLN".
- Conclusion: read blind, compare in code, ask only about disagreements.

## Open questions

Spikes for Stage 0 are listed under Stages. Others, settled in the stage that
first needs them:

- Scanner JPEG quality for the kept image. q95 is 4.1 MB/side (about 160 MB
  for a 20-sheet duplex document); q10 looks poor. The candidate range is
  q50–75, not yet measured natively; native q10 is not OCR-tested.
- Blank-side ink threshold, tuned on real blank sides.
- eSCL `AdfState` values for loaded, jam and open cover on this device.
- Whether the scanner re-announcing itself (for example after a Wi-Fi drop)
  with paper still loaded would start an unwanted scan.
- The `PARA` token for double-feed detection, and whether to enable it.
- Pages fed upside down are not handled; the rotated-text work may cover it.
- Local Network permission and notifications for a launchd-started binary
  (see macOS permissions).
- `pdf-writer` coverage, the font for the text layer, and a G4 or JBIG2
  encoder.
- Claude Code CLI sign-in from a LaunchAgent (see Language-model access).

## Prototype

An earlier TypeScript/Swift prototype is kept outside this repository
(`scan.ts`, `probe.ts`, `ocr/`). What gets ported:

| Prototype | Becomes |
|---|---|
| `scan.ts`: working ESC/I-2 duplex scan driver | The Rust ESC/I-2 session above |
| `probe.ts`: read-only `INFO`/`CAPA`/`RESA`/`STAT` probe (never sends `PARA` or `TRDT`, so it cannot feed paper) | A `scand probe` diagnostic command |
| `ocr/vision-words.swift`: Vision word boxes and candidates as JSON | The Vision bridge (Rust bindings or the Swift helper) |
| `ocr/align.ts` + tests: word-level edit-distance alignment, with similar-word substitution cheaper than delete + insert so "B-l" pairs with "B-1"; line change ratio | Rust aligner, tests ported (Stage 2) |
| `ocr/pipeline.ts`: columns, windows, blind reads, votes, disputes, guardrail, report | Stage 2 correction |
