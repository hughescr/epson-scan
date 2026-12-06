# scand: feeder to searchable PDF on the Desktop

Goal: the owner loads a multi-page document in the feeder of an Epson ES-C320W
scanner and turns the scanner on. With no further effort, a multi-page, OCR'd,
searchable PDF with a sensible filename appears on `~/Desktop`.

Each PDF page shows the scan image, with an invisible text layer whose words sit
exactly over the printed words. Apple Vision supplies word positions and the
text. Two local OCR models read each page as well, and a Vision word changes
only where the two models agree on a different, similar word. A hosted
language model settles the disputes that remain. Positions always come from
Vision. Whole page images stay on the Mac.

## Components

| Part | Language | Job |
|---|---|---|
| `scand` (working name) | Rust, one signed binary, run as a LaunchAgent | Finds the scanner, watches the feeder, scans over ESC/I-2, spools pages, drops blank sides, runs OCR, writes the PDF, names it, saves it to the Desktop, posts notifications |
| Vision | Rust, inside `scand`, through the `objc2` crates (Rust bindings to Apple's Objective-C frameworks). No Swift helper | Runs Vision text recognition on one page side; returns lines, **word boxes** and top-3 candidates per line |
| Local readers | Two OCR models, PaddleOCR-VL 1.8 and OvisOCR2, served by LM Studio (a desktop app that runs models locally) on the Mac. Own engines for them are a side project (see Local model engines) | Transcribe a block or a whole page blind, that is without seeing Vision's text; where two readers agree against Vision, they correct its word |
| Hosted language model | External: Claude Code CLI or the Anthropic Messages API | Filename (Stage 1); tiebreaking of disputed words (Stage 2, not built) |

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
  itself and cannot emit either, so the PDF is written by Rust code. The
  `pdf-writer` crate writes only the dictionaries; the page content and the
  font are built by hand. There is no CoreGraphics PDF helper.
- **Apple frameworks are reachable from Rust.** Vision, ImageIO and
  CoreGraphics are called through the `objc2` crates, so there is no Swift
  helper.

## Stages

A spike is a short experiment that answers one question before code depends
on the answer.

| Stage | Content | Exit test |
|---|---|---|
| 0 | Spikes: trigger (Start button, feeder "loaded" value); sign-in of the hosted model from a LaunchAgent | Each spike answered and written into this document |
| 1 | End to end without text correction: daemon, trigger, ESC/I-2 scan (port of the prototype driver), spool, blank-side drop, Vision OCR, plain PDF (page JPEG plus invisible text placed from Vision word boxes), filename from a hosted model, Desktop save, notification | A loaded feeder plus power-on yields a named, searchable PDF on the Desktop. **This stage alone meets the goal.** |
| 2 | Text correction: blind local readers, votes, disputes, guardrail; a hosted model breaks the ties | Ground-truth CER tests show the merge never scores worse than Vision |
| 3 | Layered PDF (MRC) and image-region detection | Only if Stage 1 file size or look proves inadequate |
| 4 | Handwriting and rotated text; resolution experiments | Per the experiments below |

The current OCR evidence is one page (the test letter). Build the ground-truth
set before dispute tiebreaking is built.

### Status

Built, with tests:

- the trigger state machine (`src/trigger.rs`);
- the ESC/I-2 codec, session and the read-only `scand probe` (`src/esci2/`);
- Apple Vision text recognition (`src/vision.rs`);
- layout, that is blocks and reading order (`src/layout.rs`);
- the correction core (`src/correct.rs`);
- the PDF writer (`src/pdf.rs`);
- `scand process` (`src/pipeline.rs`), which runs Vision, layout, readers,
  correction and the PDF writer on page JPEGs.

Remaining:

- dispute tiebreaking;
- daemon wiring: Bonjour discovery, the eSCL status watcher, the spool,
  blank-side drop, the filename from a model, the Desktop save,
  notifications, and LaunchAgent packaging and permissions;
- a transcript fixture of a real scan (the recorded replies so far come from
  the read-only probe);
- batching a whole document's pages through the readers within a memory limit;
- adopting an engine in place of LM Studio (see Local model engines).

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

1. TCP connect to port 1865; read the welcome frame (type `0x8000`; a read
   timeout here is tolerated).
2. **Frames.** 12-byte header: `IS`, 2-byte type, 2-byte `0x000c`, 4-byte
   payload size, two zero bytes; then the payload. The decoder looks only at
   the magic, the type and the size: the scanner's own headers differ in
   bytes 4 to 6 (`38 0c`), and that is ignored. Every frame the session
   reads has its type checked against the one expected at that point; a
   mismatch is a protocol error. A declared payload is checked against a
   budget (16 MiB for image data, 64 KiB for a control reply) before anything
   is allocated or read.
3. **Lock.** Frame type `0x2100` with the 7-byte payload SANE uses
   (`01 a0 04 00 00 01 2c`). A reply of type `0xa100` whose first byte is
   `0x06` means granted.
4. **Passthrough** (type `0x2000`, reply type `0xa000`): an 8-byte data
   header (payload length, expected reply length), then the payload. First
   send `FS X` (`0x1c 0x58`) to enter ESC/I-2 mode; `0x06` is ACK.
5. **Commands.** Four letters, `x`, then 7 hex digits of payload length. The
   reply starts with a 12-byte head of the same form, followed by `#`-tokens
   (3-letter name, then value). A non-zero length in the head means more data
   to read. Numbers in token values: `d` + 3 decimal digits, `i` + 7 decimal
   digits, `x` + 7 hex digits.
6. **Scan.** `STAT` (refuse to scan on any device error: an `ERR` or `err`
   token in the reply header or in its data block), then `PARA` with
   `#ADFDPLXSKEWCRP #COLC024#FMTJPG #JPGdNNN#RSMdNNN#RSSdNNN#BSZi1048576#ACQ…`:
   feeder, duplex, skew correction, crop; 24-bit colour; scanner JPEG at
   quality NNN; resolution; 1 MiB block size; acquisition area 8.5 × 14 in.
   Then `TRDT` to start (its reply is checked for a device error too), then
   `IMG ` repeatedly. `IMG ` tokens: `typ` names the side (A front, B back)
   and applies to the whole reply; `pst` page start (width, padding, height
   estimate); `pen` page end (width, height); `err` scanner error, which ends
   the scan at once; `atn CAN` cancelled at the scanner; `lft d000` no sheets
   left. `STAT` spells the error token `ERR`, `IMG ` spells it `err`; both
   are checked in the reply header and in the data block. A scan is bounded
   by `ScanLimits`: 2400 polls in a row that bring no data and no page event
   (two minutes at one poll per 50 ms) end it as stalled, and one job may
   start at most 2000 sides.
7. **Finish.** `FIN `, then unlock (type `0x2101`) and close. Always unlock,
   also on error. Once the lock request has been written, even partly, the
   scanner may hold our lock whatever happened to the reply, and a scanner
   left locked blocks every other client until it is power-cycled. So after
   any failure, including a failed open, the session sends `FIN ` and then
   the unlock, each once, even if `FS X` was lost or `FIN ` fails. Only a
   well-formed lock reply that refuses the lock skips this.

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
| Scanning | job failed, feeder empty | Waiting | notify |
| Scanning | job done, scanner gone | Absent | — |
| Scanning | job failed, scanner gone | Absent | notify |
| Blocked | feeder empty (or status leaves its error state) | Waiting | — |
| not Scanning | scanner disappears | Absent | cancel timer if Settling |
| Scanning | scanner disappears | Scanning | none; the job reports its own outcome |

Blocked stops a jam from causing a scan loop. Only the job ends Scanning, so a
scanner that drops off and re-announces mid-job cannot start a second job. The
eSCL values for a jam or an open cover are not yet observed (trigger spike).

## Document flow

One job per feeder load:

1. **Scan** all sheets duplex as scanner-native JPEG.
2. **Spool.** Write each side to a spool directory (a per-job folder under
   `~/Library/Application Support/scand/`) as soon as it arrives, before any
   OCR. Sides are numbered by sheet and side, so page order is fixed.
3. **Vision pass** on each side, then **layout**: group the side's lines into
   blocks in reading order.
4. **Drop blank sides:** no Vision text and near-zero ink. The ink threshold is
   tuned on real blank sides (open question).
5. **Text correction** (Stage 2): the local readers, the correction core, and
   tiebreaking of the disputes that remain (see Per-page OCR).
6. **Assemble** one PDF in page order.
7. **Name** it (see Filename).
8. **Save.** Write to a hidden temporary file in `~/Desktop` (unique name,
   owner-only, created exclusively), then rename it to the final name. Never
   leave a half-written file under the final name. The rename must not replace
   an existing file (macOS `renamex_np` with `RENAME_EXCL`); on a name
   collision, add a numeric suffix (` (2)`, ` (3)`, …) and retry. The library
   does this in `Staging::publish_numbered`; `scand process` fails on a name
   clash instead of numbering.
9. **Notify:** a macOS notification on success, jam, or failure.
10. **Clean up.** Delete the spool only after the PDF is safely on the Desktop.

### Failure rules

- **Scanned pages are never lost.** The spool stays until the PDF is saved. At
  start-up, the daemon finishes any job left in the spool and reports it.
- **Reader or hosted-model failure.** A failed reader call costs only that
  reading, and a word is replaced only where two readings still agree; where
  they do not, Vision's word stays. A dispute that cannot be sent to a hosted
  model keeps Vision's word. The notification says that text correction was
  incomplete. A failed filename call falls back to the default name.
- **Jam mid-document.** Keep the pages scanned so far. A side whose transfer
  did not finish (no `pen` page end) is left out. Whether to build a PDF from
  the kept pages and mark it incomplete, or to hold them and append the
  rescanned pages, is open (see Open questions). The notification says the
  document is incomplete, from which sheet to rescan, and that `err ADF PJ`
  only clears by opening and closing the cover (the Stop button does not
  clear it).

## Filename

Send the OCR text of the first one or two pages (text, not images) to Haiku
and ask for `YYYY-MM-DD Sender – Subject`. Use the document's own date when it
has one, otherwise the scan date.

Sanitise for the filesystem: no `/` or `:`, no control characters, no leading
dot, collapsed whitespace, bounded length. If the call fails, use
`Scan YYYY-MM-DD HHMM`.

## Per-page OCR

### Vision pass (Stage 1)

Vision runs inside `scand`, through the `objc2` crates, on the encoded JPEG.
About 0.2 s per page side (measured; a few worker threads give 4 to 5 pages
per second at best). Settings carried over from the prototype: accurate
recognition level, language correction on, `en-US`.

Output per line: text, top-3 candidate strings, line box with its four corner
points, and per-word boxes with their corner points
(`VNRecognizedText.boundingBox(for: range)`). Words are runs of non-space
characters. If Vision gives no box for a word, fail loudly rather than guess
one. Coordinates are pixels, origin top-left.

Vision's confidence is always 1.0 at the accurate level, so it carries no
information and is not used. Vision is not fully deterministic on poor input.

The first Vision call from an executable at a new path takes about 30 s: Apple
compiles and caches its model for that binary. Later runs of the same
executable are fast. Installation therefore runs one warm-up recognition.

With no readers the Vision text is the text layer.

### Layout (built)

Vision lists lines in its own order, which interleaves side-by-side columns.
The layout step (`src/layout.rs`) cuts a page's lines into blocks and puts the
blocks in reading order. The PDF text layer is written block by block, and a
block-reading model is given one block at a time.

Let `m` be the page's median line height. Two lines are fragments of one
printed row when their vertical extents overlap by at least half of the
smaller height and the gap between them is at most 2 `m`; same-row lines with
a larger gap are never in one block. Otherwise two lines are related when
they are vertically adjacent (gap under 0.8 `m`) and either overlap
horizontally by at least 30 % of the narrower line's width or have left
edges, or right edges, within 0.5 `m`. Blocks are the connected components of
that relation, so a paragraph break starts a new block.

Blocks are ordered by a recursive XY-cut: cut the group at its widest empty
gap, horizontal or vertical (measured against the group's height or width; a
tie goes to the horizontal cut), and order the halves upper before lower and
left before right. Inside a block, lines go row by row, top to bottom and left
to right. Lines stacked in one row (each overlapping the one before it
horizontally by more than half of the narrower line) go top first, whatever
their left edges.

The constants were tuned on the test letter. Known limit: a table of short
cells whose columns are more than 2 `m` apart becomes one block per column,
read down each column in turn.

### Local readers and correction (built)

1. **Readers.** Besides Vision, two local OCR models read each page:
   PaddleOCR-VL 1.8 and OvisOCR2, both served by LM Studio on the Mac. Whole
   pages therefore stay on the Mac. A reader is an HTTP endpoint (LM Studio's
   OpenAI-compatible server; plain HTTP, no redirects) or one Claude Code CLI
   process per call. **Rule: use each model exactly as its model card
   documents (prompt, input slicing, limits) before judging it.** Each reader
   has a scope, which says what one call reads (`page` or `block`); the
   default follows the model, and a `page=` or `block=` prefix on the reader
   spec overrides it:
   - PaddleOCR-VL 1.8 reads **one block crop per call** with the prompt
     `OCR:`. Its documented limits are about 1.0 megapixel per image
     (1,003,520 pixels; a larger crop is scaled down by the server) and 512
     output tokens. A crop is the block's bounds plus a margin of half the
     page's median line height, cut from the original JPEG at full resolution
     and sent as lossless PNG, so the model sees the scan's own pixels. Each
     page is decoded once and all its crops are cut from that decode.
   - OvisOCR2 reads **a whole page per call** with the prompt its model card
     documents, verbatim. It is a Qwen3.5-0.8B vision-language model after OCR
     post-training. It answers in Markdown with HTML tables and image
     placeholders; a cleaning step removes only that markup before alignment,
     and nothing that could be printed (a masked number such as
     `***-**-NNNN` is kept).
2. **Blind reads, in parallel.** A reader never sees Vision's text. (Tested:
   when shown Vision's draft, Haiku copied the "B-l" error on the PNG; blind
   reads got "B-1" every time.) Reader calls of both scopes share one pool of
   worker threads (8 by default). A failed call, or a crop that cannot be
   cut, costs only its own reading.
3. **Alignment and guardrail.** Each reading is aligned, word by word, to the
   Vision words it covers: a page reading covers every word, a block reading
   only its block's words. The alignment follows word order, never line
   breaks. A reading is discarded when more than 30 % of the words differ
   from Vision's **and** more than 2 words differ: the percentage alone would
   throw away one good fix in a three-word heading. Vision's confidence is not
   an input. Positions always come from Vision's word boxes.
4. **Decisions.** Each Vision word gets one:
   - **Keep:** no reading covers it, or every reading agrees with it.
   - **Replace:** no reading agrees with Vision, and two or more readings
     agree on one different text. The replacement is applied only if it is
     similar to Vision's word (character edit distance at most half of the
     longer length). Two readers agreeing on an unrelated word are most
     likely both misaligned, so that case becomes a dispute.
   - **Dispute:** anything else where a reading differs, including a reading
     that omits the word. Vision's word stays until the tiebreak below.
   - **Digit rule:** a word whose Vision text or replacement contains a digit
     is replaced only if at least two readers agree on the replacement. The
     Replace rule already needs two agreeing readings, so today this rule
     holds nothing back; it keeps digits safe if that rule is ever relaxed.
   Regroups (a reading that joins or splits Vision's words with the same
   characters) count as the same text, so Vision's words and boxes stay.
   Insertions (a reading word that matches no Vision word) are counted and
   never placed, because no position can be derived for them.
5. **Missed text (later).** Vision occasionally misreads or skips small text
   next to logos. An insertion could be added only if Vision's top candidates
   in that area support it.

### The `scand process` command

`scand process --out FILE.pdf [--reader SPEC]... PAGE.jpg...` runs all of the
above on scanner JPEGs and writes one searchable PDF (macOS only, because it
uses Vision). Its rules:

- **Private by default.** The scans are private mail, so the program's own
  summaries and errors hold counts, word and block indices, reader names,
  timings, HTTP status codes and error kinds, never document text. `--show-text`
  adds the replaced and disputed words and raw reader diagnostics for
  debugging.
- **Strict reader addresses.** A reader address is plain HTTP and may not hold
  a user name, password, query, fragment or `..` segment. A host other than
  this Mac is refused unless `--allow-remote-readers` is given, because the
  page image goes there. The same reader listed twice, however spelled, is
  rejected, because one reader's answer would count as two agreeing votes.
- **Time limits and cleanup.** Every call has a timeout (120 s unless
  `--reader-timeout` says otherwise). A Claude Code CLI call runs in its own
  process group, which is killed and reaped on a timeout, a failure or an
  early return, so no grandchild survives.
- **Never replace.** Before any OCR or upload the command checks every page
  image (a JPEG without its end marker is a cut-off transfer and is refused)
  and every output path. The PDF is written to a hidden, owner-only staging
  file and published by an atomic rename that fails if the name exists; a
  failed run leaves nothing behind. The daemon uses the numbered variant of
  the rename (see Document flow).
- **`--strict`.** Words that Vision found but the PDF's text layer lacks (a
  line with no usable geometry, a word with no width) are counted and
  reported, and the PDF is still published. With `--strict` any such word is
  an error and nothing is published.

The README has the full option list.

### Dispute tiebreaking (decided, not built)

A disputed word keeps Vision's text until a hosted model decides. Hosted models
are tiebreakers for disputes only, never first-line readers: Haiku or `luna`
first, then Sonnet or `terra`.

One request per document holds:

- the whole document's text as context, each disputed word shown as a numbered
  gap;
- for each dispute, an enlarged crop of the word (up to 4×) and the candidate
  readings that Vision and the local readers produced for it, asking what the
  glyphs show, shapes first.

Rules:

- The tiebreaker may only choose among the candidates some reader produced;
  it cannot write a new word.
- A word that contains digits is decided by the image and the reader votes
  only, never by context.
- A dispute the tiebreaker does not resolve keeps Vision's word.

Crops for the tiebreaker are grayscale PNG; cost to a model depends on pixel
count, not file size. How much text leaves the Mac is set by the privacy
setting (see Privacy).

## Language-model access

Hosted models write the filename and break ties between disputed words. (The
local readers are reached over HTTP; see Local readers and correction.) One
interface, two backends:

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

A long-lived CLI process is not used for reads: its messages share one
conversation, so later reads would see earlier ones.

### Measured: whole page side in one request

Test letter front, 2545 × 3328 px JPEG, one request, stripped-down CLI, three
runs per model. All nine transcripts were word-for-word identical (207 words)
and include "B-1" and the logo heading, the two places Vision gets wrong. The
transcript was compared against Vision's text, not against a hand-checked
one. The whole-side image is downscaled by the API (4,668 input tokens for an
8.5-megapixel scan), so small print is the case to test before trusting a
whole-page read.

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

Whole page images go only to the local readers on the Mac; a reader at any
other host is refused unless explicitly allowed. A hosted model sees only what
a tiebreak request holds (document text as context and enlarged crops of the
disputed words) and, for the filename, the text of the first one or two pages.
Haiku through the Claude subscription is the default. Other models through the
local proxy send that material to their own providers (OpenAI for `luna`,
DeepSeek for `deepseek-flash`).

A privacy setting has three levels for the tiebreak request:

1. **Full document text as context** (the default).
2. **The surrounding paragraph only.**
3. **Nothing hosted:** no dispute goes to a hosted model, and Vision's word
   stays.

Vision alone, or Vision with the local readers, builds the text layer without
any hosted model.

## Local model engines (side project, in progress)

The two local readers run in LM Studio today. `engine/paddle/` and
`engine/ovis/` are standalone Rust + Metal (Apple's GPU programming interface)
crates that run the same two models. They are built for this program's exact
call pattern: one fixed prompt, greedy decoding (always the most likely next
token), all crops or pages known before the run starts, and batched decoding
of all of them at once. Generic features such as sampling, chat templates and
streaming are dropped. Each crate has an `ARCHITECTURE.md` with the forward
pass, the parity tests (token-for-token agreement with the reference) and the
timings.

They are licensed GPL-3.0-or-later, because they reuse ideas and possibly code
from the GPL project erisinky. The rest of the project is intended to be
Apache-2.0, so the engines stay separable: they are not part of the root crate
and the root crate does not depend on them.

Python exists only as a throwaway reference oracle under `engine/*/ref/`: the
mlx-vlm run (a Python package that runs models on Apple's MLX machine-learning
library) that the parity tests compare against. It is debt to retire.

### PaddleOCR-VL engine

Built end to end: preprocessing, vision tower, projector and batched decoding.
Its greedy output is token-identical to mlx-vlm on 8 synthetic crops
(258 tokens) and on the 12 blocks of the test letter (404 tokens), every crop
of a set in one batch. Timings, in seconds per page of the test letter
(2545 × 3328 px, 300 dpi), on an Apple M3 Max with a quiet GPU, minimum of 5
runs after a warm-up (`engine/paddle/ARCHITECTURE.md`, section 6):

| system | 12 block crops | whole page as one crop |
|---|---|---|
| our engine, one batch | 2.44 | 2.08–2.19 |
| mlx-vlm, phase by phase | 3.30 | 1.96 |
| mlx-vlm `generate`, sequential | 3.07 | |
| LM Studio, sequential | 3.43 | 2.17 |
| LM Studio, 4 requests at once | 2.79 | |

The engine's peak memory on the 12-block page is 773 MB, because the weights
are mapped from LM Studio's file; mlx-vlm peaks at 2203 MB. Load time is
0.05–0.19 s against 0.41 s. Four pages (48 blocks) in one batch cost 2.30 s
per page.

### OvisOCR2 engine

So far: preprocessing, the vision encoder and the visual-token embedding run on
Metal for a batch of pages and match the reference; the text decoder is not
built. Fed to mlx-vlm's decoder, the engine's visual tokens give
token-identical output on three synthetic pages. The vision encoder takes
4.54 s per page at the card's resolution against 4.74 s for mlx-vlm, and loads
in 0.05 s against 0.87 s (`engine/ovis/ARCHITECTURE.md`, sections 2 and 3;
these runs shared the GPU, and the figures are minimums).

The baseline is mlx-vlm at the resolution the model card documents (at most
2880 × 2880 pixels, 7956 image tokens for a 2545 × 3328 page), one page per
call, on three synthetic pages: 8.3 s for a page with a 332-token answer
(vision 4.74 s, prefill 1.63 s, decode 1.69 s; prefill is the model reading
the prompt and the image tokens, decode is writing the answer) and 10.1 s for
each of the other two. Vision attention grows with the square of the patch
count, so resolution is the main lever (a separate sweep on the same pages):

| `max_pixels` | image tokens | vision s | prefill s | text against the card's |
|---|---|---|---|---|
| 16,777,216 (bundled default) | 8320 | 4.16 | 1.53 | identical on all three pages |
| 8,294,400 (card, 2880²) | 7956 | 3.96 | 1.46 | the reference |
| 4,194,304 (2048²) | 4015 | 1.15 | 0.69 | identical on two pages; the codes page differs |
| 2,359,296 (1536²) | 2214 | 0.42 | 0.37 | identical on two pages; the codes page differs |
| 1,048,576 (1024²) | 972 | 0.13 | 0.18 | nearly identical on two pages; the codes page differs |

The codes page carries masked identifiers, and lower resolution is not simply
worse: the card resolution lost a card number that the lower settings kept.
LM Studio's output matches the 2048² setting, not the card's 2880², and it
caches the vision features and prompt of a repeated request (an identical
repeat returned in 1.8 s). Its 2.1 to 3.9 s per page at best is therefore at
about half the card's pixel count and is not a like-for-like comparison with
the figures above. mlx-vlm's batched call is slower per page than one page at a
time (15.1 s against 8.3–10.1 s) and not deterministic across batch size.

### What is measured so far

- The gain comes from batching across crops: batched decode of all crops
  (1.03 s down to 0.39 s) and packed prefill (0.35 s down to 0.23 s) on the 12
  blocks. On one whole page, a single sequence, the engine is not faster than
  mlx-vlm or LM Studio.
- Raw kernels only match MLX: the vision matrix multiplications (GEMMs) run at
  9.5–10.5 TFLOP/s (trillions of arithmetic operations a second) against
  9.0–10.9 for MLX on the same shapes, and the vision tower takes 1.70 s
  against 1.82 s.
- The largest remaining lever is the amount of image work, not kernel speed.
  Vision is 70 % of the PaddleOCR engine's time. The minimum-size rule
  upscales small crops (a 124 × 64 px word becomes 612 patches, about 15 times
  what its own pixels would give), and block crops stay near native 300 dpi,
  so 12 blocks cost 14,528 patches against 4960 for the whole page. Capping
  the work or lowering the resolution would cut vision time roughly in
  proportion, at an unmeasured accuracy cost. That needs an accuracy test
  before any choice.

Adopting an engine in place of LM Studio is not done.

## PDF output

### Plain PDF (Stage 1, built)

Per page: the scanner's JPEG fills the page, embedded as-is (DCT stream, no
re-encode). The text is invisible (PDF text rendering mode 3) and written one
text object per line. All words of a line share one baseline and one font
size; each word has its own horizontal scaling, so it spans exactly its box
width; and a real space character spans the gap between two words. Search
highlights land on the printed word, a drag along a line in Preview selects
that line, and text extraction gives `word word word`.

The font is an embedded glyphless font (one empty glyph, so nothing is drawn)
with a `ToUnicode` map, so any Unicode text extracts correctly.

PDFKit (Apple's PDF engine, used by Preview) rebuilds lines and reading order
from the geometry of the text, and otherwise splits a printed line into
pieces or confuses neighbouring lines. So:

- A line's baseline and height come from Vision's line corners. A line merged
  from fragments is fitted to its word boxes instead, ignoring descender and
  comma outliers.
- A line tilted under about 2° is written level; a steeper line is written
  along its baseline.
- The font's text box, which is the selection rectangle, is 75 % of the text
  height, centred on the line.
- Fragments of one printed row are merged into one line only within a block.
- Lines are written block by block, in layout order.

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
4. **Invisible OCR text** from Vision (Stage 1) or the Vision + readers merge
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

The Vision module keeps the four corners of every line and word, which give
the line angle, and the PDF writer writes a line along its baseline when it is
tilted by more than about 2°. Not yet handled: the layout grouping assumes
horizontal lines, and the readers' crops are upright rectangles. Required
changes:

1. **Separate rotated lines.** Lines more than ~3° off horizontal (and anything
   a model or a heuristic marks as handwriting) leave the block path and are
   processed one region at a time.
2. **Deskew before reading.** Cut each rotated line or note with a perspective
   transform from its quadrilateral to an upright rectangle, so a reader sees
   it level. Group nearby lines with the same angle into one region for
   context.
3. **Stronger reader for handwriting.** Haiku reads handwriting less reliably
   than typed text; send handwriting regions (or only their disputes) to a
   stronger model, and record per-word confidence in the report.
4. **PDF text at the right angle.** Check that selection and search highlights
   follow diagonal ink with the writer's rotated lines.
5. **Keep handwriting as image, not stencil.** 1-bit thresholding loses faint
   pencil and coloured ink; put handwriting regions in the image layer
   (greyscale or colour, ~300 dpi) and keep the OCR text over them.
6. **Open question for the experiments:** whether Vision finds strongly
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

- A small ground-truth set of pages (start with the test letter; add small
  print, forms, handwriting, a photo), each with a hand-checked transcript.
  Not built yet.
- Metric: character error rate (CER: character edits needed to reach the true
  text, divided by its length) for Vision alone, each reader alone, and
  merged, plus a list of changed tokens. The merge must never score worse than
  Vision.
- Unit tests for the aligner (splits, merges, insertions, deletions), the
  guardrail and the layout grouping (built); a round-trip test that reads the
  PDF's text layer back with an independent PDF parser and checks lines, words
  and boxes (built).
- A manual PDFKit check, `tools/pdf-text-check.swift` (a Swift script), reads
  a PDF back as Preview would: each word's extracted string and selection
  bounds, then the owner's drag from the first to the last word of every line,
  which must select exactly that line's words, single-spaced.
- ESC/I-2 framing and token parsing, tested against recorded byte fixtures
  (built). A fake scanner that replays a recorded session transcript, for
  end-to-end tests without hardware (built for the session layer; a replay of
  a real scan is still to be recorded).
- Atomic save and name-collision logic (built, `src/publish.rs`).
- The trigger state machine (appear, loaded, settle, scan, empty, loaded
  again; jam and Blocked) as a pure function with unit tests (built).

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
- `scand process` on the front page, Vision plus the two local readers through
  LM Studio: 206 words, 14 blocks; 2 words replaced and 1 disputed; 32 of 32
  lines select correctly in the PDFKit check. Cutting the block crops costs
  0.1–0.4 s per page.
- The local engines' timings are under Local model engines.

## Line-by-line correction test (Vision draft shown to Haiku)

- PNG: fixed the logo heading; kept Vision's "B-l" (anchored on the draft).
- JPEG q10: fixed "B-1" (its note cited knowing the form, i.e. a guess from
  meaning, not glyphs); kept a stray "-"; dropped a word of the logo heading.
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
- A G4 or JBIG2 encoder (Stage 3).
- Sign-in of the hosted models from a LaunchAgent (see Language-model
  access).
- Jam behaviour: a partial PDF marked incomplete, or hold the scanned pages
  and append the rescanned ones (see Failure rules).
- Whether the Start button is visible over the network (see Trigger).
- Whether the two local readers share blind spots: two readers that misread a
  word in the same way would agree, and a similar wrong text would replace
  Vision's word.
- The production input resolution for each local model (see Local model
  engines). The amount of image work is the largest cost, and lower
  resolution changed one model's answer on one synthetic page.
- OvisOCR2 printed a masked number (`***-**-NNNN`) with an extra asterisk in
  some runs and correctly in another. The cause is not known.

## Prototype

An earlier TypeScript/Swift prototype is kept outside this repository
(`scan.ts`, `probe.ts`, `ocr/`). What gets ported:

| Prototype | Becomes |
|---|---|
| `scan.ts`: working ESC/I-2 duplex scan driver | The Rust ESC/I-2 session above |
| `probe.ts`: read-only `INFO`/`CAPA`/`RESA`/`STAT` probe (never sends `PARA` or `TRDT`, so it cannot feed paper) | A `scand probe` diagnostic command |
| `ocr/vision-words.swift`: Vision word boxes and candidates as JSON | The Vision module, `src/vision.rs` (Rust, `objc2`) |
| `ocr/align.ts` + tests: word-level edit-distance alignment, with similar-word substitution cheaper than delete + insert so "B-l" pairs with "B-1"; line change ratio | Rust aligner, tests ported (`src/correct/align.rs`) |
| `ocr/pipeline.ts`: columns, windows, blind reads, votes, disputes, guardrail, report | Stage 2 correction: layout blocks replace the columns and windows (`src/layout.rs`), then `src/pipeline.rs` and `src/correct.rs`; tiebreaking of disputes is not built |

The port differs from the prototype in one behaviour of the scan driver: the
prototype looked for a lowercase `#err` in the `STAT` reply header only, and
the scanner reports `#ERR` in the data block, so its check never fired. The
port checks both spellings in both places.
