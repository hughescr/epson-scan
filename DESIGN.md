# scand: feeder to searchable PDF on the Desktop

Goal: the owner loads a multi-page document in the feeder of an Epson ES-C320W
scanner and turns the scanner on. With no further effort, a multi-page, OCR'd,
searchable PDF with a sensible filename appears on `~/Desktop`.

Each PDF page shows the cleaned page as its picture: placed on its exact paper
size, with the other face's show-through removed, and upright. By default the
picture is layered (a small background, picture regions and the ink as masks;
see Page pictures). Over it lies an invisible text layer whose words sit
exactly over the printed words. Apple Vision supplies word positions and the
text. Two local engines read each page as well, and a Vision word changes only
where both agree on the same, different, similar text. A hosted language model
can settle the disputes that remain; none is configured by default. Positions
always come from Vision. Whole page images stay on the Mac; a tiebreaking model
(when configured) sees candidate words and pictures of the disputed lines only,
and the file-name model (Apple's model on this Mac by default) sees the first
page's text and picture, and the next page's text only as a fallback (see
Privacy).

## Components

| Part | Language | Process | Job |
|---|---|---|---|
| `scand daemon` (`src/daemon/`) | Rust | The login job (`LaunchAgent`) that `Scand.app` registers; always running, holds no model | Finds the scanner (Bonjour), polls its feeder status (eSCL), runs the trigger state machine, starts and ends the job worker, posts notifications, keeps the log |
| `scand worker` (`src/daemon/worker.rs`) | Rust, the same executable as the daemon | A child of the daemon, started when a job or start-up recovery needs it, ended `idle_unload_seconds` after the last job | Runs each job: scan over ESC/I-2, spool, placement, show-through removal, blank check, Vision, readers, correction, naming, PDF, publication; holds Apple Vision's model; reports progress |
| Vision | Rust, inside the worker, through the `objc2` crates (Rust bindings to Apple's Objective-C frameworks). No Swift helper | The worker | Runs Vision text recognition on one page; returns lines, **word boxes** and top-3 candidates per line |
| `paddle-serve`, `ovis-serve` (`engine/`) | Rust and Metal, GPL, separate programs | Children of the worker, started while the first sheet is scanned, ended with the worker | `engine:paddle` (PaddleOCR-VL 1.8) reads block crops; `engine:ovis` (OvisOCR2) reads whole pages and takes Vision's text only as a drafting hint (see Local model engines) |
| `scand-apple-name` (`bridge/apple-name`) | Swift | One short-lived process per naming request, started by the worker | Passes the page text (and the first page's picture) to Apple's language model on this Mac, which has no Objective-C interface |
| `scand-progress` (`bridge/scand-progress`) | Swift | One per job, started by the worker | Shows the job's stage in the menu bar |
| `Scand.app` (`bridge/scand-app`) | Swift | The app's window, while it is open | The one bundle everything ships in; registers the login job with `SMAppService` |
| Other models (optional) | External: the Claude Code CLI, or an OpenAI-compatible endpoint (a local proxy or LM Studio, a desktop app that runs models locally) | Outside this repository | Extra readers (`--reader`) and tiebreak tiers (`--tiebreak`); a fresh install configures neither |

A LaunchAgent (here: the login job) is a per-user background program that
launchd (the macOS service manager) starts at login and keeps running in
the login session. scand's is declared inside the app and registered by it
(see README, Install, update, uninstall).

### Why Rust

- **One executable with a stable identity.** The daemon, the job worker and the
  command are one executable, `scand`, in the signed `Scand.app`. macOS ties
  Local Network permission and Desktop folder access to the program's code
  signature, so one consistently signed program keeps those grants across
  updates (with a code-signing identity; see README, Signing). A
  TypeScript/Bun orchestrator plus helpers would spread that identity over
  several programs and an interpreter.
- **Pixel work is batch numeric work.** Placement, show-through removal, the
  blank rule, cropping and the layered page's masks run over whole images in
  rows; Rust does this without per-pixel interpreter cost.
- **The PDF writer must emit any stream filter.** The layered page needs CCITT
  Group 4 image masks (encoded by `src/pageimage/g4.rs`) next to JPEG and
  JPEG 2000 images, so the PDF is written by Rust code (`src/pdf.rs`): the
  `pdf-writer` crate writes the page, catalog, information and font
  dictionaries, and the content and image streams are built here. There is no
  CoreGraphics PDF helper.
- **Apple frameworks are reachable from Rust.** Vision, ImageIO and
  CoreGraphics are called through the `objc2` crates, so there is no Swift
  helper for them. The three Swift programs are the file-name bridge to
  Apple's language model that runs on this Mac (see Model-written names),
  which has no Objective-C interface; the menu bar progress display
  `scand-progress` (see The job worker), which keeps AppKit's event loop out
  of both Rust processes; and the app's window, which registers the login job.

## Pipeline

One document, from the feeder to the PDF, in the order the code runs it. Each
step names its modules, the process it runs in and the section that holds the
detail. `scand daemon` runs all of it; `scand scan` runs steps 3 to 15 once,
without the daemon (`src/scan/`); `scand process` runs steps 4, 5, 7 to 12 and
14 on page JPEGs it is given, as its flags ask, with no scan, blank check,
naming or spool (`src/pipeline/cli.rs`; see The `scand process` command).

1. **Notice** (daemon). Bonjour announces the scanner (`src/discover/`); eSCL
   status polls say whether the feeder is empty or loaded (`src/escl/`); the
   trigger state machine (`src/trigger.rs`, driven by `src/daemon.rs`) starts a
   job when paper has been loaded for the settle time. See Trigger and The
   daemon.
2. **Start the worker** (daemon, `scand worker`, `paddle-serve`, `ovis-serve`).
   The daemon sends the job to the current worker, or starts one
   (`src/daemon/process_jobs.rs`, `src/daemon/worker.rs`). While the first
   sheet is scanned, the worker loads Vision's model and each engine reader
   starts its server. See The job worker.
3. **Scan** (worker). One duplex ESC/I-2 job; each side arrives as a JPEG of
   the scanner's whole frame (with `page_geometry` `mac`, the scanner's deskew
   and crop are off) and is written to the spool as it arrives
   (`src/esci2/`, `src/scan/acquire.rs`, `src/spool.rs`). See Scanner and
   Spool.
4. **Place** (worker). Both faces of a sheet are planned together: one angle,
   one uniform scale of at most 1 and a shift, onto the exact paper size
   (`src/geometry.rs`, run by `src/pipeline/place.rs`, `Job::place_sheets` in
   `src/scan/job.rs`). See Page geometry.
5. **Clean** (worker). On the scanner's frames, before any rotation: fold
   creases are found (`src/folds.rs`), the two faces are registered and the
   other face's show-through is lifted (`src/showthrough.rs`), and each
   changed frame is rendered through the placement again. The cleaned page,
   encoded for the readers and again for the PDF's picture, is what every later
   step reads (`src/sheetblank.rs`, `judge_and_clean`;
   `src/pipeline/place.rs`). With `page_geometry` `scanner` or `none` there
   is no placement, and the frames as scanned are cleaned instead
   (`Job::clean_unplaced`). See Show-through removed.
6. **Drop blank sides** (worker). From the same measurement the two faces of a
   sheet are judged as one, with the scanner's backing and the creases'
   shading explained (`src/sheetblank.rs`); the production pixel rule
   (`src/blank.rs`), a stroke or colour veto, and Apple Vision's words (a word
   keeps a face unless the show-through check confirms it as the other face,
   `src/blank/show_through.rs`) can each keep a face
   (`Job::drop_blank_sides` and `src/scan/job/joint.rs`). The pages Vision
   read here go to step 7. See Blank sides.
7. **Read** (worker). Apple Vision reads each kept page, with its orientation
   detected and the page turned upright, and layout groups its lines into
   blocks (`src/vision.rs`, `src/orient.rs`, `src/layout.rs`;
   `src/pipeline.rs`). See Per-page OCR, Vision pass, Page orientation and
   Layout.
8. **Remove leftover show-through words** (worker). A word of Vision's that is
   the other face's faint, mirrored print is dropped and painted out
   (`src/bleed.rs`, `src/pipeline/sheets.rs`). See Bleed-through of the other
   side.
9. **Read again** (worker, `paddle-serve`, `ovis-serve`). `engine:paddle` gets
   one crop per layout block, `engine:ovis` the whole page with Vision's text
   as a drafting hint; requests go as batches through one lane
   (`src/reader.rs`, `src/reader/engine.rs`, `src/pipeline/crop.rs`,
   `src/pipeline/lane.rs`). See Local readers and correction and Local model
   engines.
10. **Correct** (worker). Each reading is aligned to Vision's words and votes;
    a word is replaced only where both engines agree on the same different,
    similar text, otherwise Vision's word stays or is a dispute
    (`src/correct.rs`, `decide_word` in `src/pipeline.rs`). See Local readers
    and correction.
11. **Add missed words** (worker). A second Vision pass over ink that no word
    covers is planned while the readers run, and its words are added after the
    correction if they pass the gates (`src/missed.rs`). See Words Vision
    missed.
12. **Tiebreak** (worker, optional). With `tiebreaks` configured (none by
    default), the disputes of the whole document go to a language model, tier
    by tier, and edit the page's text layer (`src/tiebreak/`,
    `src/pipeline/textlayer.rs`). See Dispute tiebreaking.
13. **Name** (worker, `scand-apple-name`). The corrected text of the first
    kept page (and its picture) goes to the name model
    (`src/namegen/`, `src/scan/name.rs`); the name is recorded in the spool
    before anything is written. See Filename and Model-written names.
14. **Write the PDF** (worker). The text layer's lines are merged within
    blocks and given baselines (`src/pipeline/rows.rs`); each page's picture is
    made from its cleaned page (layered, recompressed or as received, with the
    size and fidelity guards) and drawn under the invisible text
    (`src/pdf.rs`, `src/pageimage.rs`, `src/pageimage/`; `write_document` in
    `src/pipeline/cli.rs`). See PDF output and Page pictures.
15. **Publish** (worker, daemon). The PDF is staged beside its destination
    and renamed into place without replacing anything
    (`src/publish.rs`); the spool is deleted once the manifest records the
    publication, and the daemon posts the notice that the setting allows, by
    default failures only (`src/notify.rs`). See Spool and Failure rules.
16. **Unload** (daemon, worker). The daemon ends the worker
    `idle_unload_seconds` (60 by default) after its last job; Vision's model
    and the engine servers go with it, and the daemon is left as the one small
    waiting process (`src/daemon/process_jobs.rs`). See The job worker.

Start-up recovery (`src/daemon/recover.rs`) finishes, in a worker, any spool
an earlier run left behind with steps 4 to 15.

## Scanner

### Measured facts

The scanner announces itself over Bonjour (Apple's name for local-network
service announcements) as `ES-C320W Scanner`: `_scanner._tcp` on port 1865
(ESC/I-2, Epson's native scanning protocol) and `_uscan._tcp` on port 443
(eSCL, the standard HTTP scanning protocol, also called AirScan). The daemon
browses only `_uscan._tcp`; the ESC/I-2 port is configuration (`esci2_port`),
never the announced one.

- **eSCL status.** `GET /eSCL/ScannerStatus` (HTTPS) needs no job lock, so it
  is the cheap way to ask whether paper is loaded: `<scan:AdfState>` is
  `ScannerAdfEmpty` or `ScannerAdfLoaded`. Any other value (processing, a
  fault, unknown, absent) gives no feeder reading and never starts a scan.
- **`STAT`** (ESC/I-2) with an empty feeder returns `#ERRADF PE`. It needs the
  job lock.
- **`INFO` and `CAPA`** name no push button, so the Start button is not
  visible over the network; the daemon starts on paper in the feeder (see
  Trigger). `CAPA` lists the `ADF` codes `DPLX`, `PEDT` (paper-end
  detection), `LDF ` (double-feed detection), `NSDF`, `EJCT`, `CRP `, `SKEW`,
  `OVSN`; feeder resolutions 200, 300, 600 dpi; JPEG quality 1 to 100;
  24-bit colour and 8-bit mono.

Scanning is ESC/I-2, which has the JPEG quality control; the scanner's eSCL
(version 2.9) scans JPEG or PDF with no quality control, so eSCL is for status
only. The self-signed eSCL certificate is pinned on first contact, or checked
against `scanner_fingerprint` (see The daemon). The pin protects the status
request only; the scan itself is plaintext.

### Buttons

The Stop button reaches a running scan as `atn CAN` (below). No other button
is visible to the program.

### ESC/I-2 session

All integers are big-endian. Code under `src/esci2/` and
`src/scan/acquire.rs` cites these step numbers.

1. **Connect.** TCP to the ESC/I-2 port. A scan connection waits 5 s to
   connect or write and 60 s to read (`IMG ` replies can be slow). Read the
   welcome frame (type `0x8000`); a read timeout here is tolerated.
2. **Frames.** A 12-byte header (`IS`, 2-byte type, `0x000c`, 4-byte payload
   size, two zero bytes), then the payload. The decoder reads only magic, type
   and size (the scanner's own header differs in bytes 4 to 6). A frame of an
   unexpected type is a protocol error. A declared payload is checked against
   a budget (16 MiB image data, 64 KiB control reply) before anything is
   allocated or read.
3. **Lock.** Type `0x2100`, payload `01 a0 04 00 00 01 2c` (as SANE sends it).
   Reply type `0xa100` with first byte `0x06` (ACK) means granted.
4. **Passthrough** (type `0x2000`, reply `0xa000`): an 8-byte data header
   (payload length, expected reply length), then the payload. First send
   `FS X` (`0x1c 0x58`) to enter ESC/I-2 mode; the reply is ACK.
5. **Commands.** Four letters, `x`, 7 hex digits of payload length. A reply
   starts with a head of the same form (a non-zero length means that much more
   data to read), then `#`-tokens: a 3-letter name and a value of numbers
   (`d` + 3 decimal digits, `i` + 7 decimal digits, `x` + 7 hex digits) or
   four-byte codes.

**6. Scan.** `STAT`, `PARA`, `TRDT`, then `IMG ` polls. `INFO` is never sent.

- `STAT`: a device error (an `ERR` token in the reply header or data block)
  ends the job. Paper empty before any page is the "feeder empty" end.
- `PARA` carries the scan request. A reply that rejects it is a protocol error
  and `TRDT` is not sent. `TRDT` starts the scan; its reply gets the same
  checks.
- Each side arrives as the scanner's JPEG; the sink checks for `FF D8`.

*The scan request*, `#ADFDPLX#COLC024#FMTJPG #JPGdNNN#RSMdNNN#RSSdNNN#BSZi1048576#ACQ…`:

| Token | Value | Meaning |
|---|---|---|
| `ADF` | `DPLX`; with `scanner` geometry also `SKEW`, `CRP ` | feeder, duplex; the scanner's skew correction and crop; then the diagnostic codes |
| `COL` | `C024` | 24-bit colour |
| `FMT`, `JPG` | `JPG `, `dNNN` | the scanner's JPEG at quality NNN: 50 unless `scanner_jpeg_quality` (1 to 100) says otherwise |
| `RSM`, `RSS` | `dNNN` | resolution (`i` + 7 digits above 999 dpi) |
| `BSZ` | `i1048576` | 1 MiB blocks |
| `ACQ` | four `i` numbers | area: x 0, y 0, width 8.5 in, height below |

`page_geometry` (`mac` by default, `scanner`, `none`; `scand scan
--page-geometry`) says who places each sheet on its page. With `mac` and
`none` the scanner's skew correction, crop and paper-end detection are off:
every side is the scanner's whole frame, as long as `paper_size` (`letter`
11 in, `i0003300` at 300 dpi; `legal` 14 in; `a4` 297 mm rounded up to whole
rows: 2339 at 200 dpi, 3508 at 300, 7016 at 600) and never shorter than the
page the geometry plans on that size. With `mac`, scand then places each sheet
itself (see Page geometry under Document flow). With `scanner`, the `ADF` run
adds `SKEW` and `CRP `, the area is 14 in long, and the scanner straightens and
crops each side.

Three diagnostic keys (and the `scand scan` options of the same names) change
the request for feed-speed experiments; unset, it is exactly the one above.

- `scanner_adf_flags`: at most 8 more `ADF` codes, none twice, not `DPLX`,
  `SKEW` or `CRP `. Each is an uppercase letter, then uppercase letters or
  digits, then trailing spaces only, so that none can read as a number or `h`
  blob and swallow `#COLC024`. `PEDT` is sent only with `scanner` geometry.
- `scanner_para_extra`: at most 256 printable ASCII bytes of whole tokens,
  appended after `#ACQ`. Each is `#`, three letters or digits, and a value
  that decodes completely within its own token (codes, `dNNN`, `iNNNNNNN`,
  `xNNNNNNN`; no `h` blob). No name twice, none of `ADF COL FMT JPG RSM RSS
  BSZ ACQ`.
- `scanner_idle_poll_ms`: the wait before polling again after an `IMG ` reply
  with no data, 0 to 1000 ms, default 0.

The codec refuses a request that breaks these rules and decodes the finished
`PARA` payload again, which must give the expected tokens. What the scanner
does with a token the request does not normally set is unverified.

*`IMG ` tokens.*

| Token | Meaning |
|---|---|
| `typ` | The side, A (front) or B (back), for the whole reply; it carries over to the next reply (the first is A). |
| `pst` | Page start: width, padding, height estimate. |
| `pen` | Page end: width, height. |
| `lft` | Sheets left. The first zero latches "none left"; the job is done when that is latched and no page is open. |
| `err` | A device error; ends the scan at once. (`STAT` spells it `ERR`; both are read.) |
| `atn CAN` | The scanner's cancel request (the user pressed Stop); ends the scan as cancelled. |

*Cancel.* The session answers with `CAN ` (framed like `FIN `, no payload) and
checks its reply for a device error, so the order on the wire is `CAN `,
`FIN `, unlock. A `CAN ` the scanner refuses or leaves unanswered is a warning
by category (no reply bytes in the log); the release and the cancelled end
follow regardless. No other end sends `CAN `.

*Limits.* More than two minutes' worth of polls in a row with no data and no
page event ends the scan as stalled, each poll counting as at least 10 ms:
12000 polls at the default 0 ms, 2400 at 50 ms, 120 at 1000 ms. It is a count,
so its wall time depends on how fast the scanner answers. The job's side, size,
time and disk limits end a scan too (see Acquisition limits); the session's
side bound (the smaller of 2000 and one more than `max_sides`) is a backstop.

**7. Finish.** `FIN `, then unlock (type `0x2101`) and close. Once the lock
request has been written, even partly, the scanner may hold our lock, and a
scanner left locked blocks every other client until it is power-cycled. So
after any failure, including a failed open, the session sends `FIN ` and then
the unlock, each once, even if `FS X` was lost or `FIN ` fails. Only a
well-formed lock reply that refuses the lock skips this.

**The scanner's name, in a session of its own.** The published file's "Where
from" (see "The document's own metadata") names the scanner. Nothing in a scan
session says what it is; the `PRD` token of the `INFO` reply does. The scan
session never asks, so that a cosmetic attribute cannot fail or slow a scan.
Instead, once the scan has returned and the scanner is released:

1. Only if the job has sides to publish (some were scanned, and a scan that
   ended early is not under `--on-failure keep-spool`), `scand scan` and the
   daemon open a second session on a fresh TCP connection to the same address
   and port, with timeouts of their own (2 s to connect, 3 s to read or
   write).
2. It runs what `scand probe` runs, without `CAPA` and `STAT`: welcome, lock,
   `FS X`, `INFO`, `FIN `, unlock, close.
3. Only the `PRD` token is parsed (`product_name`, then `scanner_label`, which
   puts the make in front: `EPSON ES-C320W`). The rest of the reply, which
   holds the serial number, is dropped at once: not parsed, logged or kept.
4. The label goes into the job's manifest (`scanner`), where publishing and
   recovery find it.

The answer, found or not, is remembered per process and address: the scanner
is asked at most once per process run. Any failure leaves the attribute out
and is logged once per process, in one line with no path and no reply byte;
it never changes the job's outcome, exit status, warnings or scanner status.
The worst case, a hung scanner, is about eleven seconds, once. The session is
not part of a `--record` transcript. A job the daemon leaves for start-up
recovery (a stop during the scan) does not wait for the lookup, so its
recovered document has no "Where from".

## Trigger

**Primary.** The daemon browses Bonjour. When the scanner appears and eSCL
status shows paper in the feeder, a scan starts after the appearance delay, 0
seconds by default (`appear_settle_seconds`, `--appear-settle`). The daemon's
own first status answer counts as an appearance, so a daemon that starts while
the scanner is online and loaded scans at once too.

**More documents while the scanner stays on.** The feeder going from empty to
loaded starts the settle delay, 2 seconds by default (`settle_seconds`,
`--settle`), so the owner can finish placing the sheets. The scan follows if
the paper is still there; if the feeder is empty again first, no job starts.
Paper left by a finished job waits the same delay.

**Start button.** The daemon does not read it. Paper in the feeder is the only
trigger.

**Polling rules.** eSCL status is polled with short connections (one request,
5 seconds at most), only while the scanner is announced. A running job alone
holds the ESC/I-2 lock; an idle daemon never does, as it blocks other clients.

### State machine

`trigger::step` (`src/trigger.rs`) is a pure function from (state, event) to
(state, action), with no I/O and no clock, so it is unit-tested without a
scanner. The daemon loop owns the settle timer and the polling.

| State | Event | Next state | Action |
|---|---|---|---|
| Absent | scanner appears, feeder loaded | Settling | start settle timer (appearance delay) |
| Absent | scanner appears, feeder empty | Waiting | — |
| Waiting | feeder empty → loaded | Settling | start settle timer (settle delay) |
| Settling | feeder empty again | Waiting | cancel timer |
| Settling | timer expires, still loaded | Scanning | start a job |
| Scanning | job done, feeder empty | Waiting | — |
| Scanning | job done, paper still in feeder | Settling | start settle timer (settle delay) |
| Scanning | job failed, paper still in feeder | Blocked | notify |
| Scanning | job failed, feeder empty | Waiting | notify |
| Scanning | job done, scanner gone | Absent | — |
| Scanning | job failed, scanner gone | Absent | notify |
| Blocked | feeder empty | Waiting | — |
| not Scanning | scanner disappears | Absent | cancel timer if Settling |
| Scanning | scanner disappears | Scanning | none; the job reports its own outcome |

Every other pair changes nothing. A job starts only from Settling on the
timer's expiry (an exhaustive test checks it). Only a job outcome ends
Scanning, so a scanner that drops off and re-announces mid-job cannot start a
second job. Blocked stops a jam from causing a scan loop: only an empty feeder
or the scanner disappearing leaves it. A scanner that disappears while Blocked
becomes Absent, so a power cycle with the paper still loaded lets the machine
settle and scan again.

### The daemon

`scand daemon` (`src/daemon/`) is the loop around the state machine. Every
outside thing is injected (clock, discovery, status source, job runner,
notifier, log), so tests drive it with a virtual clock and scripted timelines.

- **Discovery** (`src/discover/`). The `mdns-sd` crate (pure Rust, no
  `dns-sd` child process) browses `_uscan._tcp`, the status service, and
  nothing else. An instance matches when its name contains `scanner_name`
  (default `ES-C320W`, case-blind). Any device on the network can announce,
  so only an address on the local network is accepted: IPv4 private or
  link-local, IPv6 unique local or link-local (with its interface kept).
  Loopback, unspecified, multicast, public and IPv4-mapped addresses are
  ignored. A repeated identical announcement is dropped, and discovery forces
  at most one extra status poll a second. `scanner_address`
  (`--scanner-address IP`; numeric and unicast, no IPv6 link-local, no name
  is resolved) skips Bonjour: the scanner counts as announced at that address
  (port `escl_port`, 443) and present while its status answers.
- **Scan connection.** The job's port is `esci2_port` (1865); no `_scanner`
  announcement is browsed, so the network never names it. A job connects to
  the numeric address on which the latest status poll verified the pinned
  certificate. When the announced address changes or the announcement goes,
  no job starts until a poll has proved the certificate at the new address.
- **Status polling.** `GET /eSCL/ScannerStatus` every 2 seconds while the
  scanner answers. Each failed poll doubles the wait (2, 4, 8 seconds, ...),
  up to 30. Three failed polls in a row, or Bonjour withdrawing the
  announcement, send `ScannerDisappeared`. The first answer after absence
  sends `ScannerAppeared`; a later change of reading sends `FeederLoaded` or
  `FeederEmpty`. The diagnostic key `status_poll_during_scan` (default true),
  when false, stops all status requests from a job's start until its end is
  taken (the daemon cannot tell the feeding from the rest of the job); no poll
  fails and no scanner counts as gone meanwhile, and the job's own report of
  the feeder, or a fresh poll when it is not certain, decides between
  Waiting, Settling and Blocked.
- **Certificate** (`src/escl/https.rs`, `src/escl/pin.rs`). The scanner's
  certificate is self-signed, so the status client (a minimal HTTPS client on
  `rustls`; the readers' client has no TLS) pins it: trust on first use, as
  SSH does. First contact accepts any certificate and writes its SHA-256 to
  the pin file (`pin_file`; owner-only, in a directory made 0700) only after a
  good status reply on that connection; the daemon logs this once on a line
  starting `ENROLLED`. With `scanner_fingerprint` set (64 hex digits), first
  contact must instead present exactly that certificate. Afterwards a
  different certificate fails the handshake before any request byte is sent.
  The handshake signature is still verified, so the peer must hold the pinned
  key; names, validity dates and authorities are not checked. The only
  request is the status `GET` (no redirects, no retries) under one 5-second
  deadline over connect, handshake and reads. A pin file that is a symbolic
  link (even a dangling one), not a regular file, malformed, in disagreement
  with `scanner_fingerprint`, or in a directory that others can write to or
  another user owns is an error, never "no pin": the daemon fails closed and
  contacts nothing. To accept a replaced certificate, delete the pin file
  (and update `scanner_fingerprint` if set). `--observe-only` also logs the
  fingerprint the scanner presents.
- **No protection for the scan itself.** ESC/I-2 is plaintext and
  unauthenticated, and the pin protects only the status channel. Sending the
  job to the address that proved the certificate is not authentication:
  someone on the network path, or who takes over the scanner's address, can
  read or replace the page data. Run the daemon only on a network you trust.
- **Settle.** The state machine has one settle timer; the loop sets its
  length from the event that started it: `appear_settle` (default 0) after
  `ScannerAppeared`, `settle` (default 2 seconds, above 0) after
  `FeederLoaded` or a job that left paper. With 0 the deadline is over in the
  same pass of the loop, so the job starts there, still through Settling and
  `SettleExpired`. At the deadline the machine hears `SettleExpired` only if
  the latest poll read the feeder as loaded. If that poll cannot say, the
  feeder is polled once more at the deadline, and after that the first poll
  that reads loaded ends the wait.
- **Other feeder states.** Only `ScannerAdfEmpty` and `ScannerAdfLoaded` give
  a feeder reading (`AdfState::feeder`, `src/escl.rs`). Any other `AdfState`,
  or none, gives no reading and never starts a scan or ends a jam.
  `ScannerAdfProcessing` is known and not logged. The standard fault values
  (jam, mispick, hatch open, duplex page too short or too long, multipick,
  input tray failed or overloaded) are logged in plain words once per
  occurrence (`the scanner reports a paper jam in the feeder`): not again
  while the fault goes on, even through a failed poll, but again after a
  different answer or after the scanner went and came back. Any other token
  is logged once as its cleaned literal (at most 64 characters). At the first
  answer after absence an unreadable feeder counts as empty. After a job, when
  a fresh poll is needed and gives no reading, the feeder counts as loaded:
  Blocked after a failed job, Settling after a finished one.
- **Start-up recovery** (`src/daemon/recover.rs`). Before discovery starts,
  the start-up job worker finishes the jobs an earlier run left in the spool,
  oldest first. A stop interrupts it between jobs and between processing
  phases, and the daemon waits at most the shutdown wait for it.
  `--observe-only` skips recovery. Each job meets the first rule that fits:
  - A spool root or job directory that fails the trust checks, or a job that
    another program has open, is not touched.
  - A job with no readable manifest, an old-format one, or files the manifest
    does not explain or that are missing, of another length or unreadable is
    preserved whole and listed by path: nothing of it is published or deleted.
  - Jobs made by `scand scan`, and jobs not `open` (`held` by `--keep-spool`
    or `--on-failure keep-spool`; `all-blank`), are left alone and listed. A
    job recorded as published has its cleanup finished unless its spool was
    to be kept.
  - A job whose processing began twice without ending (the program died; the
    attempt count is written before each attempt) is quarantined: left in
    place, never retried automatically, listed.
  - A job whose publish intent names a file that exists with the recorded
    SHA-256 and length is recorded as published and cleaned up, never
    published again. If the file is missing or another file, it is published
    again under a free name.
  - A consistent job with no side file is removed as empty.
  - Any other job is processed and published like a loop job, to the output
    folder and under the failure policy in its own manifest, under the base
    name it recorded (else the default name, dated the day it was scanned;
    recovery never calls the file-name model). The document is marked
    incomplete if the scan did not finish.
- **Shutdown.** `SIGTERM` or `SIGINT` sets the stop flag. The loop stops
  polling within 200 ms, and no new job starts: the flag is checked again just
  before a job is dispatched.
  - A running scan is never interrupted: a half-fed sheet is the worst thing
    to leave in the scanner. The daemon waits for it up to
    `shutdown_wait_seconds` (1 to 600, default 600).
  - Once the pages are on disk, a job that sees the flag skips processing and
    leaves the spool for start-up recovery. Processing checks the flag at each
    phase boundary, and during the blank check and the Vision reads, and
    leaves the spool the same way.
  - The job worker runs in a process group of its own, so a Ctrl-C at the
    terminal reaches only the daemon. The daemon passes the stop on as one
    `SIGTERM`.
  - However the daemon returns (a normal end, a spent shutdown wait, an
    error, a crash), the worker's input closes, which the worker takes as the
    same stop. An idle worker ends at once and kills and reaps its engine
    servers. One still running a job finishes the scan, leaves the pages for
    start-up recovery and ends, holding the worker lease (see The job worker)
    until it has. A closed input never counts towards the worker's "second
    signal ends at once".
  - A second signal ends the daemon at once (exit status 1).
- **Config** (`src/config.rs`). `~/Library/Application Support/scand/config.json`
  holds the settings, so the background program needs no flags (the login job
  passes only `--log-file`). Defaults come first, then the file, then the
  flags. A missing default file is fine; a file named with `--config` must
  exist. An unknown key or a wrong type or range is an error naming the key.
  The file steers where the program writes and which scanner it trusts, so
  it is read only if it is a regular file (opened without following a
  symbolic link), owned by the user, not writable by group or others, at most
  256 KiB and UTF-8, and its directory is owned by the user, not a symbolic
  link and not writable by group or others. It holds no secrets.
  `scand daemon --print-config` prints the effective settings.
  - Besides the options of `scand scan`, the keys cover the watching
    (`scanner_*`, `escl_port`, `esci2_port`, `pin_file`, `settle_seconds`,
    `appear_settle_seconds`, `status_poll_during_scan`), `shutdown_wait_seconds`
    (1 to 600), `idle_unload_seconds` (0 to 3600, default 60: see The job
    worker), `workers` (1 to 64), `notify`, `progress`, the file-name keys
    (see Filename), the engine keys (see Local model engines) and the limits
    below. The table in the module documentation of `src/config.rs` lists
    every key and default.
  - The daemon resolves the configuration once, as it starts, and sends that
    snapshot to every job worker over the worker's pipe (a worker never reads
    the file). A change takes effect when the daemon starts again; `scand
    status` says when the file is newer than the running daemon (the daemon
    lock's time, see The job worker).
- **Acquisition limits** (`SpoolLimits`, `src/spool.rs`). A scan that reaches
  any of these stops cleanly, releases the scanner and keeps the sides
  already complete; it counts as a device failure. The daemon takes the
  values from the config file; `scand scan` uses the defaults.

  | Key | Default | Limit |
  |---|---|---|
  | `max_side_mib` | 64 | the size of one side |
  | `max_job_mib` | 4096 | all side files of one job in the spool (not the rendered pages that processing holds in memory: see Page geometry) |
  | `max_sides` | 400 | the number of sides (at most 9999) |
  | `scan_deadline_seconds` | 1800 | the time one acquisition may take |
  | `min_free_mib` | 1024 | free space on the spool's disk, checked before the job and at least every 16 MiB written |

  A side more than 40,000 pixels wide or tall, or more than 250 megapixels
  in all, is refused from its JPEG frame header, without decoding: when the
  side ends during the scan (the sides before it stay), and again before
  processing decodes anything or sends it to Vision. Processing also refuses
  a job whose side files together exceed `max_job_mib`: the job fails with a
  clear error and keeps its spool.
- **Notifier** (`src/notify.rs`). Every notice but the failure-only ones
  goes to the log, in every mode, as a `notice:` line (a failure-only
  notice repeats what the job's own log lines say). What reaches
  Notification Centre is the `notify` setting, resolved to three modes
  (`notify::notification` is the whole rule). Notices are posted through
  `osascript`: the text is arguments of the script's `run` handler, never
  script text, and the runner reaps the process on a thread of its own and
  kills it after 15 s.
  - `"failures"` (or no `notify` key; the default): only the failure-only
    notices. Each is titled `scand` and holds one fixed sentence chosen
    from the typed outcome (`notify::attention`), never a filtered copy of a
    full notice: no file name, page text, spool path, error message,
    network address or job id.
  - `true` (`--notify`): the full notices, with fixed text and the
    document's real file name, never its words. A model-written name is the
    one piece of document text shown; the log shows `<named by model>`
    instead (see Filename). An outcome that needs attention and has no full
    notice of its own also shows its failure-only notice: a quarantined
    job, a start-up that failed every try, a recovery that ended all blank,
    kept or with no usable side, the paused notice of a blocked feeder, a
    failed job whose end was taken only during the stop. Where a full notice
    tells the outcome (`Published`, `Recovered`, `RecoveryFailed`, the
    trigger's `Trigger`, `VisionDamaged`), full mode shows that alone. The
    sender marks which (`Notice::Attention`'s `covered`): `Daemon::finish`
    and the recovery's `tell`.
  - `false` (`--no-notify`): none.

  The outcomes that get a failure-only notice (`notify::Attention`): a job
  that could not start (a refused or failed dispatch, not set up,
  unreachable, busy; not a dispatch held back because the service is
  stopping); an incomplete PDF; all blank; kept by policy; no usable side;
  any other scan, processing or publication failure, a Vision timeout
  included; a lost worker (`lost_end`, whose reason starts `internal error: `),
  whose PDF may exist; a Vision model damaged at start; a quarantined job; a
  start-up that failed every try. A complete publication (a fallback name
  included), an empty feeder and a clean stop get none.

  Who sends them:
  - `Daemon::finish` delivers each job's notice once the scanner's state is
    known, after the trigger step. It adds "Empty the feeder before
    reloading." when that step entered `Blocked` (an unknown feeder after a
    failure counts as loaded, as for the trigger).
  - A job end the machine never heard of when the loop stops is told once,
    without a feeder. So is a job the stop left for recovery
    (`JobEnd::Interrupted`) whose scan had failed first: the worker's `end`
    line carries `"failed":true` and the daemon tells "Scan did not finish.
    Check scand status."; a clean pause is told nothing.
  - A pure deferral (`NoDocument::Deferred` after a scan that raised no
    error) and a dispatch held back because the service is stopping
    (`Pending::Stopping`) fail the trigger but are logged as a
    `TriggerDeferred` notice that no mode shows. When a deferral left the
    feeder blocked, every mode that shows notices shows "Processing paused
    until restart. Empty the feeder before reloading." instead. A deferral
    after a real scan error is a failure.
  - At start the worker tells each recovered job's outcome the same way
    (`daemon/recover.rs::tell`; a stopped attempt is paused, so nothing) and
    one notice for the quarantined jobs of that start (none is recorded: a
    later start says it again). `daemon/cli.rs::start_up` tells one notice
    for a start-up that failed every try, none per retry.
  - A failure before the configuration is loaded, or the death of every
    process that could tell, is told by the log only.

  `osascript` notices come from Script Editor: macOS may ask for permission,
  Focus may hold them back, and the lock screen shows them. There is no
  action to open a PDF.
- **Configuration keys of the notices and the progress item.** `notify`
  takes only `true`, `false` or the exact word `"failures"`, and `progress`
  only a boolean; anything else is refused naming the key. `progress`
  (absent: on) is sent to the job worker, which observes each job's
  progress when it is on and shows it in the menu bar through its
  `scand-progress` helper (see The job worker). It has no flag.
  `Config::to_json` prints `notify` as `false`, `"failures"` or `true` and
  `progress` as a boolean, so `--print-config` and the worker's
  configuration read back to the same configuration.
  `install::default_config` writes neither. Every install and update says
  which notices and whether the item are on, and the key that changes each;
  a build without the helper says that progress is on but shows no item.
  Nothing rewrites a configuration.
- **Log text.** A log line never holds document text. Every string that came
  off the network (an unknown `AdfState` value, a device error code, a Bonjour
  name) is written as printable ASCII, with every other byte as `\xNN`, and cut
  to at most 64 characters. The log writer also escapes every control
  character, so a CR or LF can never start a second line.
- **Log file** (`src/daemon/logfile.rs`). With `--log-file FILE` (the agent
  passes `~/Library/Logs/scand/scand.log`; the plist names no standard
  output or error) the daemon opens the file itself as it starts, before it
  loads its configuration, and `dup2`s it onto standard output and error.
  - The folder is created 0700 and refused if it is not the owner's or
    others may write it. The file is created 0600, never opened through a
    link, and refused unless it is a regular file of the owner's with one
    link.
  - The daemon is the one writer. The job worker's standard error is a pipe
    it reads line by line (lines past 64 KiB in pieces) and writes through
    the same writer, one write per line under one lock; the engine servers'
    output reaches the log through the worker. A worker whose daemon is gone
    opens the file itself for its last lines.
  - Past 10 MiB the daemon renames the file to `scand.log.1` (replacing the
    older one) and starts a new `scand.log`: bounded to about 20 MiB, no
    line cut, interleaved or lost. A failed step is undone and tried again at
    the next line. It rotates only if its standard error is that very file
    (device and inode).
  - `scand status` shows the last 64 KiB of a regular file, never through a
    link.
- **Install.** `./install.sh` clears `CDPATH`, builds `scand` (its
  `build.rs` also builds the Swift programs `scand-app`, `scand-progress`
  and `scand-apple-name` and copies the checked-in `Scand.icns`),
  `paddle-serve` and `ovis-serve`, each with `--target-dir target`, and
  runs `scand install` (`src/install.rs`, whose module documentation is the
  full reference). Everything goes into one bundle,
  `/Applications/Scand.app` (layout in `src/bundle.rs`): the main program
  `scand-app` (the window and the job's registration), `scand` (service,
  worker and command; a main program named `Scand` would clash with it on
  a case-insensitive volume), the name helper, the engine servers, the
  menu bar helper `Contents/Helpers/scand Progress.app`
  (`com.rungie.scand.progress`), the login job's property list and the
  icon. The terminal command is a symbolic link to the service,
  `~/Library/Application Support/scand/bin/scand`. Only `/Applications`: a
  menu bar item of a program elsewhere is invisible to some users (issue
  #2), so an unwritable `/Applications` stops the install; no
  administrator rights are asked.

  Safety rules (against accidents and stale state on a one-user Mac, not
  against another process of the same user):

  - **Proof before acting.** A removal, the swap, an unregistration, a
    boot-out or running a program found on disk acts only on what is
    proven scand's, proves it again just before, and otherwise keeps the
    file and says so. `bundle::prove_ours`: no link at `Contents`,
    `Contents/MacOS` or the main program, all this user's, and
    `com.rungie.scand` and `scand-app` in its `Info.plist`. Replacing or
    removing a bundle also needs the install record to name it with the
    same tree hash (`prove_installed`).
  - **No link is followed.** The managed folders (the service's folder,
    `bin`, `models`, the log folder) and the applications folder have no
    link on any path component (`fsguard::no_link_components`); the
    managed ones are this user's and not writable by group or others
    (`check_managed`); a bundle holds only allowed members
    (`bundle::check`). `bundle::remove` unlinks member by member inside
    folders opened with `O_NOFOLLOW` and checked against the `lstat` that
    listed them, the bundle folder last. Install, uninstall and the
    self-uninstall share these checks.
  - **New names** beside a target are unpredictable
    (`.<name>.<what>-<pid>-<16 hex digits>`) and created exclusively.
  - **launchd's answer** is loaded, absent (`launchctl print` exit status
    113 or "Could not find service") or unknown. Unknown stops install and
    uninstall, and a wait for the stop never counts it as gone.

  `scand install`, under the command lock (not taken by a dry run), with
  the step numbers of `src/install.rs`:

  1. **Check.** `HOME` absolute; the rules above; `/Applications`
     writable; the command link's place empty, scand's link, or the
     program an earlier version's record names; no configuration naming an
     earlier version's engine folder. A staged bundle an interrupted
     install left is removed if the staging journal
     (`.install-staging.json`) names it and it is proven scand's. The built
     files are checked (main program and icon required; the two helpers
     optional, each missing one a warning; an engine server not given is
     kept from the installed bundle).
  2. **Models**, under the model lock, on every install (see Models under
     Local model engines). A failure, or a model the configured readers
     need that is still missing, stops the install with the app, the
     configuration and the service unchanged.
  3. **Configuration.** The existing or default configuration must load as
     the installed service will load it (copies of the engine servers in a
     private temporary folder stand in for the bundle's). If the record,
     the installed tree hash, the link, the configuration and the running
     service all match, the install ends: up to date. A dry run ends here.
  4. **Stage.** The new bundle is made beside the installed one under an
     unpredictable name written to the journal, signed inside out and
     verified (`codesign --verify --strict --deep`). The configuration must
     load again with its engine servers, and no daemon but the service's
     may hold a daemon lock in any spool folder a daemon may use (the
     recorded, the configured and the default one).
  5. **Stop.** Wait (up to 600 s, `LEASE_WAIT`) until no worker lease is
     held, `launchctl bootout` the job, wait until launchd says it is gone,
     wait for the lease again, then require that no daemon at all holds a
     daemon lock. A scan is never cut off and a daemon started by hand is
     never run over: otherwise the old job is registered again and nothing
     is replaced. The old window gets `SIGTERM`, only processes whose
     executable is exactly its main program (`src/procinfo.rs`), waiting up
     to 3 s.
  6. **Swap.** The installed bundle is proven again and exchanged with the
     staged one in one step (`RENAME_SWAP`), so macOS sees one app at that
     path and keeps its Menu Bar permission and item position; the old one
     stays at the staged name for the rollback. The command link is renamed
     into place without replacing (`RENAME_EXCL`). A configuration is
     written only if there is none.
  7. **Start and record.** Unless `--no-start`, the job is registered
     through the new main program (`scand-app --register-service`, never
     `open`; its own watchdog is 15 s, the install's `VERB_WAIT` 20 s). It
     must show the same process 1 s apart, running the program just
     installed; then `open -g` shows the window. A registration awaiting
     the owner's approval keeps the new version and says so. Then
     `.installed.json` (source hashes, tree hash, paths, signing identity,
     spool folder) is written atomically, and the old bundle and link are
     removed only if still what was proven. A record that cannot be
     written leaves the new version running and fails: without it the next
     install and `uninstall` keep the app.

  **Rollback.** A failure after the stop and before the record swaps back
  and removes only what this install made (the staged folder by device and
  inode, its own link, the configuration it wrote), boots out a job it
  registered only if that job runs the new bundle's program, unregisters a
  first install's job, and registers the old job again if it was loaded.
  If the swap back fails, nothing more is removed and the journal is
  cleared, so the old bundle stays at the staged name, as the error says.
  Models are not rolled back. Every failure says what it left unchanged.

  - **Signing**: ad hoc by default, or an identity's SHA-1 hash with
    `--options runtime` (`--sign`, `SCAND_SIGN_IDENTITY`, or the
    keychain's only `scand local signing`; see `src/install.rs`,
    "Signing").
  - **Uninstall**: the command lock, the same checks, the model lock
    throughout, and the same stop as install step 5 (a failure after it
    leaves the service stopped and nothing removed). Then it closes the
    window, unregisters through `scand-app --unregister-service`, and
    removes the bundle (only the recorded one with the same tree), the
    link (only scand's), the record and the model entries the records
    prove are scand's. It keeps and lists the configuration, the pin, the
    spool folders with their jobs and the logs. `--purge` also removes the
    configuration, the pin, the logs, the default spool folder (only with
    no job and neither lock held) and the preferences domains
    `com.rungie.scand` and `com.rungie.scand.progress`.
  - **Locks**, always in this order: the command lock
    (`~/Library/Caches/scand/.scand-command.lock`; install and uninstall
    hold it to the end, and the self-uninstall honours it as the update
    marker), the model lock (`.scand-models.lock` beside it), then the
    spool's `.daemon.lock` and `.worker.lock`, which install and uninstall
    only probe with a shared `flock` that does not wait. The first two
    never wait (a second install or uninstall fails at once) and are never
    removed. The daemon, the worker and the engines take neither of them;
    `scand status` takes no lock.
  - **`--home DIR`** (DIR must exist) installs below DIR (the bundle in
    `DIR/Applications`) and never runs `launchctl`, `open`, the main
    program, a process signal or `defaults`; it refuses paths that resolve
    to the real `/Applications` or the real service's folder. Every
    default path and printed hint derives from DIR; absolute paths in the
    configuration are used as written. The tests use it, with fakes for
    launchd, the registration, the window and `codesign`.
  - `scand bundle --out DIR` makes, signs and verifies `DIR/Scand.app` and
    installs nothing.
- **The login job.** `Scand.app/Contents/Library/LaunchAgents/com.rungie.scand.plist`
  (`src/agent.rs`), label `com.rungie.scand` (the same text as the bundle
  identifier; `SMAppService` finds the job by the property list's file
  name, not its label). It runs `BundleProgram` `Contents/MacOS/scand` as
  `scand daemon --log-file ~/Library/Logs/scand/scand.log`, with:

  | Key | Value | Why |
  |---|---|---|
  | `AssociatedBundleIdentifiers` | the app's identifier | System Settings shows the job as Scand's |
  | `RunAtLoad` | true | starts at login and when registered |
  | `KeepAlive` | `{SuccessfulExit = false}` | restarted after a crash, a signal or an error exit, not after a clean stop |
  | `ThrottleInterval` | 30 | a daemon that cannot start is tried twice a minute |
  | `ProcessType` | `Interactive` | launchd's default for an agent throttles CPU and I/O, and the owner waits for the reading |
  | `LimitLoadToSessionType` | `Aqua` | only in the owner's graphical session |
  | `ExitTimeOut` | 630 | the longest allowed shutdown wait (600 s) plus 30, so launchd never kills a job still releasing the scanner |

  No output paths: the daemon opens its log file itself. The property list
  is inside the signed bundle, shared by every account of the Mac, so it
  holds nothing of one account's: the daemon expands the log's `~/` with
  its own `HOME` (launchd expands nothing).

  `scand-app` registers the job with `SMAppService` when it launches, when
  it is reopened (`applicationShouldHandleReopen`) and for the installer
  (`--register-service`). It repairs the registration (unregisters and
  registers again) only when the job is registered, launchd positively
  runs nothing (`launchctl print` shows no `pid`, or has no such job: the
  record a deleted or replaced bundle leaves) and the default spool's
  worker lease is free; a `launchctl` that fails or prints something
  unreadable means nothing is repaired. The app never activates itself:
  `open -g` leaves it in the background; a double-click activates it as
  any app.
- **Self-uninstall** (`src/selfwatch.rs`). macOS does not stop a running
  program whose bundle is trashed or deleted, so the daemon watches its own
  bundle, but only as the real installation (`Gate`): its canonical
  executable is inside a bundle whose canonical path is exactly
  `/Applications/Scand.app`, whose `Info.plist` names `com.rungie.scand`,
  and which the install record names or launchd runs as scand's job in
  this process. A development build, a copy elsewhere, a `--home` install
  and an `--observe-only` daemon never watch; with `--no-start` or a
  stopped service there is no daemon to watch.

  - **Watch.** Event-only, close-on-exec descriptors (`O_EVTONLY`) on the
    bundle folder, the service's executable and `Info.plist`, in a
    `kqueue` (`EVFILT_VNODE`: delete, rename, revoke) read by a thread that
    blocks in `kevent`; no polling.
  - **Classify.** An event schedules one check 1 s later (`DEBOUNCE`):
    `F_GETPATH` on the folder's descriptor, then the device and inode at
    the original path. In place (the children are watched again), moved
    (logged; the service keeps running) and unknown (a permission or I/O
    error, or a folder at its path missing its executable or `Info.plist`)
    do nothing. Trashed (only in `~/.Trash` or a volume's
    `.Trashes/<uid>`), deleted (only `ENOENT` at the original path and an
    `F_GETPATH` that fails or names a path that is `ENOENT` too) and
    replaced (another bundle with scand's identifier at the original path)
    act. Trashed and deleted are classified again after 10 s (`SETTLE`):
    put back by then is in place, replaced by then is replaced.
  - **Stop.** Acting sets the daemon's stop flag: the normal stop, a scan
    in progress ending as on `SIGTERM` with its stored pages left for
    recovery. The daemon then waits, within its shutdown wait, for the
    worker lease; a worker not seen to end keeps the model files. A
    replaced bundle, or one put back after the 10 s, still ends the
    service; the next open of the app starts it.
  - **Remove** (`selfwatch::finish`). The command lock is taken without
    waiting; if another install or uninstall holds it (an update under
    way; the kernel lets it go when that process ends, so it is never
    stale) or it cannot be taken at all, nothing destructive happens. Under
    the lock the bundle is classified a final time (back, moved, replaced
    or unknown keeps everything) and the ownership proof asked again. Then,
    after the uninstall's checks of the managed folders
    (`install::remove_after_self_uninstall`): the command link only if it
    is still a link into that bundle, the record if it names it, and the
    model entries the records prove are scand's (staging leftovers kept).
    The configuration, pin, spool and logs stay.
  - **Unregister.** For a bundle in the Trash, proven scand's again, its
    own main program runs from there with `--unregister-service` (new
    process group, at most 15 s, `UNREGISTER_WAIT`). A bundle deleted
    outright has no program left, so macOS may keep a stale "enabled"
    record until the app is next opened, whose repair clears it.
  - **Boot out.** If launchd still runs the job as this process, a
    detached `launchctl bootout gui/<uid>/com.rungie.scand` (new process
    group), 3 s of grace (`BOOTOUT_GRACE`), exit 0, the command lock held
    until the process exits. The files go first because once the stop flag
    is set any further `SIGTERM` or `SIGINT` ends the process at once
    (`register_signals` in `src/daemon/cli.rs`).
- **Sleep and network changes.** Nothing in the daemon depends on the
  network being up. Three failed status polls in a row mean the scanner is
  gone, and the polls back off to every 30 s, so a scanner that comes back
  is seen within 30 s of answering. A withdrawn Bonjour announcement stops
  the polls until the scanner is announced again; `mdns-sd` checks the
  Mac's addresses every 5 s and browses again on a new interface. The
  loop's clock is `Instant`, which does not advance while the Mac sleeps,
  so waking fires nothing but the next poll. A scan cut off by the network
  ends as a failed job: with the default `on_failure` (`publish-partial`)
  its completed sides become a PDF marked incomplete; with `keep-spool`
  they stay in the spool. `--observe-only` runs the loop with no jobs, no
  spool lock and no self-watch, for a first look at a scanner.

### The job worker

The daemon runs every job in a second process of the same executable,
`scand worker` (`src/daemon/worker.rs`, the daemon's side in
`src/daemon/process_jobs.rs`), so that what a job loads is given back between
jobs by ending that process.

- **Why a process.** Apple Vision keeps its model and buffers in the process
  that used it, and no Vision call gives them back; the engine servers hold
  their models until they end (`ovis-serve` peaks at 5.6 to 5.9 GB during a
  job). Everything a job loads therefore lives in the worker, and ending the
  worker gives it back: the waiting service is one small process (about
  13 MB). Restarting the daemon itself after each idle period would instead
  lose its state (the verified address, the feeder reading).
- **Lines.** One JSON object per line, in both directions.
  - The worker says `hello` first, with the protocol version (3). The daemon
    sends nothing until the hello has come (within 30 s) with its own
    version. The version covers the configuration the daemon sends as well as
    the messages, because a worker reads that configuration strictly.
  - A worker of another version (the installed program changed) is killed
    unread, before it touched the scanner or the spool: a job is refused (the
    paper stays in the feeder), a start-up is `Changed`, and the daemon
    restarts itself.
  - The daemon then sends `config` (its resolved configuration in the file's
    format, and its log file), then `startup` or `job` (`"addr":…`).
  - The worker answers `ready` after its start-up work, and `end` after each
    job: the whole `JobResult` (`src/scan/outcome/wire.rs`, which round-trips
    every field) or the spool it left, and why it needs a fresh process, if
    it does.
  - The worker writes its messages to a copy of the standard output it was
    started with and points its standard output at its standard error, so
    nothing else it or a child prints can be taken for a message. Its
    standard error is a pipe the daemon relays into its log.
  - A line that cannot be a message (longer than 4 MiB, cut short, not UTF-8,
    not JSON, or out of turn) ends that worker. During a job the job fails
    (the scanner's state unknown) and the daemon restarts, so start-up
    recovery finishes whatever the job left; a published document is
    recognised by its publish intent and not published again.
- **The worker lease and the daemon lock** (`src/daemon/lease.rs`): `flock`s
  on `.worker.lock` and `.daemon.lock` in the spool folder, close-on-exec and
  close-on-fork, regular files of the owner's opened without following a
  link, released by the system when the holder ends.
  - A worker holds the lease from before a job contacts the scanner until its
    end is sent, and around start-up recovery. A worker that ends while it
    works holds it until the process has ended.
  - A job that cannot take it within 3 s is refused before the scanner is
    contacted. A start-up worker waits for it (stop-aware) before recovery,
    so a job an earlier worker still holds (its daemon's stop wait ran out,
    or its daemon died) is finished as soon as that worker has ended rather
    than skipped as busy until the next start.
  - `scand install` and `uninstall` wait for it (at most 600 s each time)
    before and after they stop the agent, and refuse rather than proceed.
  - The daemon (not `--observe-only`) holds the daemon lock, with its process
    id, while it runs. A second daemon on the same spool refuses to start,
    and the installer can tell another daemon from the agent's own without
    reading process lists.
- **Loading while the scan runs.** When the scanner accepts the job's
  connection (`JobHooks::scan_starts`), the worker tells each reader to get
  ready on a thread of its own (`Reader::warm_up`) and runs Vision's check,
  which loads its model (once per process). An engine reader starts its
  server under its state lock but without the GPU lock, so the two engines
  load at once, and a batch that comes first waits for the server instead of
  starting a second. Once the pages are on disk (`JobHooks::before_pages`)
  the job waits for the check. A job that cannot reach the scanner loads
  nothing.
- **Progress observations** (`src/progress.rs`, issue #2). With `progress`
  on, each job is one generation, begun at the job's own start (after the
  lease), and each document start-up recovery processes is another (not one
  it only keeps, holds, quarantines, cleans up or removes, nor at a stop).
  With it off nothing is observed and no supervisor runs; the scanner's
  commands, the spool and the PDF are the same either way.
  - The job code reports at fixed serial boundaries only: connected
    (Scanning); each side stored (the sheet count is recomputed with
    `spool::sheet_pairs` over the manifest, and stops rising once any
    side's end failed); feeding ended with sides to process, or a resumed
    document opened (Reading); the blank check begun and the pages it kept
    (the count turns from sheets to pages); the name model about to be asked
    (Saving; never for a resumed document); the PDF about to be built.
  - A snapshot holds typed fields only (generation, sequence, live or
    resumed, step, a nonzero count, start time, and on the last one the
    outcome and frozen elapsed time): no name, path, title or text fits in
    it. The worker ends each generation with its outcome (only if something
    was shown) and seals it before it sends the job's end.
  - A job never waits for its consumer, not even on a lock.
    `progress::Latest` keeps the latest live snapshot and the last snapshot
    of the generation that ended; the consumer reads it with atomic
    operations only and refuses what is stale.
- **Progress display** (`src/progress/display.rs`, `src/progress/wire.rs`,
  `bridge/scand-progress/main.swift`). With `progress` on the worker runs
  one supervisor thread (none with it off; if it cannot start, jobs run
  without it).
  - The supervisor blocks only in `Latest::wait`, in a helper's start and in
    bounded waits for a helper to end, so no job, end or ready line waits
    for it. Its few fixed diagnostics go, without waiting, to a queue of at
    most 16 (more are dropped) that a thread of its own writes to the log.
  - Each generation with something live to show gets its own
    `scand-progress`; none for a generation already sealed or one that only
    has a result. A newer generation begun retires the previous helper at
    once (pipe closed, `SIGTERM`, then `SIGKILL`).
  - Snapshots go as versioned JSON lines (`"v":1`, typed fields only, at most
    512 bytes, so a write is atomic) on a nonblocking pipe. On a full pipe
    only the newest is kept and retried. At the end the result line is
    written and the pipe closed (closed alone if it cannot be written); the
    helper then has a 5 s open-menu grace and 2 s more before it is killed.
    A helper that cannot start, breaks its pipe or ends with its pipe open
    costs its generation the item (one log line), not the next.
  - The worker's end waits for the display at most 1 s in all, then goes on
    without it; the helper is killed by the shutdown's registry or ends at
    the end of its input.
  - The helper is looked for only at
    `Contents/Helpers/scand Progress.app/Contents/MacOS/scand-progress` in
    the worker's application bundle, else beside the executable (a
    development build), never on `PATH`. It must be a regular file owned by
    the user or root, executable by its owner and not writable by group or
    others. It runs with no arguments, only `PATH` and `HOME`, working
    directory `/`, output discarded, in its own process group registered
    with the shutdown (the self-replacement's `exec` and the worker's exit
    kill it; the registry's lock is not held across its spawn), and with
    only its stdin pipe (`src/child_fds.rs`). It is not isolated beyond
    this: it is `scand`'s own program, run as the same user.
  - `build.rs` builds it (macOS 15 SDK; `SCAND_SKIP_PROGRESS_HELPER` skips)
    and the install bundles it as the nested application above. Without it
    scans show no menu bar item.
  - The helper is an accessory AppKit program with one status item
    (VoiceOver label "scand progress", no program name on or under the
    icon): the stage's SF Symbol, bouncing on macOS 15 and later unless
    Reduce Motion is on. Its menu shows the stage, the count, the elapsed
    time and the step (with a "Still …" line after a minute in one Reading
    or Saving step). It applies only the latest line; a bad line ends the
    display; the end of input without a result removes the item at once,
    even with the menu open.
- **Start-up.** The daemon's first worker is sent `startup`. It takes the
  worker lease (waiting for an earlier worker), checks Vision with the
  repairs (a repair restarts the worker, which says hello again and is sent
  its configuration and `startup` again), and runs start-up recovery before
  discovery starts. It then stays as the job worker until the idle time has
  passed.
- **Hand-over.** Every decision about the worker is taken on the daemon's
  loop thread, so they are ordered.
  - The worker is released only while no job runs and none has for the idle
    time, and releasing moves it out of the current slot in the same step.
    A job goes to the current worker, or to a new one when there is none, so
    a job never goes to a worker being released.
  - A job within the idle time reuses the worker; one that comes as it is
    released gets a new worker while the old one ends.
  - A worker that ended while idle is dropped and replaced by the next job;
    one whose input is gone at dispatch is replaced once.
  - A worker that ends during a job gives a failed job (scanner state
    unknown, so the daemon polls) and makes the daemon restart once the job
    is reported, so start-up recovery finishes its pages. A worker that
    reports it needs a fresh process (an abandoned Vision read, a model that
    failed its check) has the same effect.
- **Idle time.** After the last job's end the daemon waits
  `idle_unload_seconds` (default 60), then closes the worker's input; the
  worker ends, killing its engine servers. A released worker that has not
  ended after 30 s is killed. Each engine server also reads its stdin on a
  thread of its own from its start and ends itself 2 s after it closes,
  even while loading its model or inside a request, so a server never
  outlives a worker that was killed or crashed by more than that.
- **Time limits.** A new worker's hello is waited for at most 30 s. A
  start-up worker that ends before it is done, says no hello or writes
  something it should not is tried again after 2 s and 10 s; after the
  third failure the daemon ends with exit status 1 and launchd starts it
  again. The start-up work and a running job have no time limit of their
  own, because a job of hundreds of pages legitimately takes many minutes;
  their steps are bounded where they wait on something outside (the scan by
  `scan_deadline_seconds`, each Vision read by its watchdog, each reader
  request by `reader_timeout_seconds`). Before the daemon executes itself
  again it closes every worker's input, waits at most 10 s, kills the ones
  still there (no job runs then) and reaps them all.
- **Measurement** (`src/daemon/measure.rs`, ignored by default). It runs the
  real daemon, Vision and both engines against a TLS status server and an
  ESC/I-2 server on loopback that serve synthetic pages at a set pace, and
  reports per job the times from the scan's start and end to the published
  PDF, what the worker loaded and how long that took, and the memory of the
  daemon, the worker and the engine servers when idle, during a job and after
  the release. It also checks that a job whose paper is loaded just as the
  worker is released still publishes. The engines load from scand's model
  folder below `HOME`, so their load-time check runs as in service; the
  module comment gives the commands.

## Document flow

One job per feeder load:

1. **Scan** all sheets duplex as scanner-native JPEG.
2. **Spool.** Write each side to a spool directory as soon as it arrives,
   before any OCR (see Spool). Sides are numbered in the order the scanner
   starts them, so page order is fixed.
   **Page geometry** (`page_geometry` `mac`, the default): each sheet is
   placed on its page before anything reads it (see Page geometry). With
   `bleed_through` `remove` (the default), each duplex sheet's show-through
   is then lifted from the pages every later step reads and from the PDF's
   pictures (see Show-through removed).
3. **Drop blank sides** (see Blank sides): the two faces of a duplex sheet
   are judged together on the cleaned pages, and Vision has a veto.
4. **Vision pass** on each side, then **bleed-through** words (`remove` by
   default; `keep` skips it): remove the words that are still the other side
   of the sheet showing through the paper, and paint them out of what the
   readers see (see Bleed-through of the other side);
   then **layout**: group the side's lines into blocks in reading order.
5. **Text correction:** the local readers, the correction core, and
   tiebreaking of the disputes that remain (see Per-page OCR).
6. **Assemble** one PDF in page order, from the cleaned pages.
7. **Name** it (see Filename). The base name and where it came from are
   recorded in the manifest before anything is staged.
8. **Save.** Write to a hidden temporary file in the output folder (`out_dir`,
   `~/Desktop` by default; unique name made from the job id, never from the
   document's name; owner-only, created exclusively), then rename it to the
   final name. Never
   leave a half-written file under the final name. The rename must not replace
   an existing file (macOS `renamex_np` with `RENAME_EXCL`); on a name
   collision, add a numeric suffix (`-1`, `-2`, …, after the whole name) and
   retry. The library
   does this in `Staging::publish_numbered`, which `scand scan` and the daemon
   use; `scand process` fails on a name clash instead of numbering. Before the
   rename, the job records the name it is about to take and the SHA-256 and
   length of the staged PDF in its manifest (the publish intent), so a restart
   can tell whether that name already holds this job's PDF and never
   publishes it twice.
9. **Notify:** by default a fixed, name-free macOS notification for an
   outcome that needs attention; the full notices (success with the file
   name, and failures), with the fixed notice of an outcome none of them
   tells, only with `notify` `true` (see The daemon, Notifier).
10. **Clean up.** Delete the spool only after the PDF is safely in the output folder:
    the output folder's entry is flushed to disk, then the manifest says
    `published`, and only then are the job's files removed. If the folder
    cannot be flushed or the publication cannot be recorded, the spool stays.

### Spool

One job is one directory, `<job-id>`, created fresh and owner-only under
`~/Library/Application Support/scand/spool/`. It holds:

- `side-NNNN.jpg`, one per complete side, `NNNN` counting from 1. A side is
  written as `side-NNNN.jpg.part` as its data arrives. It is renamed only
  after the page ended, the data starts and ends with the JPEG markers, its
  frame header is within the pixel limits and the bytes are on disk (`fsync`).
  A name without `.part` therefore always holds a whole JPEG. Each chunk goes
  straight to disk, so scanning holds no side in memory.
- `name-page.jpg`, only while a job with the Apple name model and
  `--name-input image+text` (the default) names its document: the first
  kept page as it reads upright, for the model (Model-written names).
  Deleted when naming ends; a leftover of a crash is deleted when the job is
  reopened, and cleanup counts it as the job's own.
- `manifest.json`, rewritten atomically (temporary file, `fsync`, rename)
  whenever it changes. Version 2 holds: the job id, start time and scan
  parameters; the job record, that is who made the job (`daemon` or
  `manual`), the output folder and name, the `--on-failure` policy and the
  keep-spool flag; the job's phase (`scanning`, `scanned` or `failed`) and
  failure kind; the job's state (`open`, or the end states `held`,
  `all-blank` and `published`); the number of processing attempts that have
  not ended; the document's base name and its source (`explicit`, `model` or
  `default`), recorded before anything is staged; the scanner's make and
  model as it reported them (`scanner`, optional); the publish intent (the
  name about to be taken, and the PDF's SHA-256 and length); the published
  path once there is one; and per side its number, sheet, face (front or
  back), byte length, `complete`, `blank` and `show_through` (dropped as
  blank apart from show-through; written only when set, and read as `false`
  where it is absent). Each processing attempt sets both drop flags of every
  side from its own verdicts, so a flag an attempt that died or was deferred
  left does not outlive a verdict that changed. The manifest is read with a
  bound (`MAX_MANIFEST_BYTES`, 2,370,848 bytes) that covers 9,999 sides with
  every field at its widest, and a write that would pass it is refused, so
  every job the spool can hold can be reopened. It holds counts and kinds
  only, never page text, with one exception: a model-written file name, which
  appears in the base name, the publish intent and the published path. A
  side's file name is never stored: it is derived from the side's number.

Trust checks guard every read of a spool. The spool root and each job
directory must be owned by the owner and not writable by group or others. A
manifest and the sides are opened without following symbolic links and must be
regular files. Anything else is refused, not used. Each file is created
exclusively with mode 0600, and each rename or create that matters is followed
by an `fsync` of the directory, in commit order: a side's rename before the
manifest that records it, and the output folder before the spool is deleted.
Deleting a spool removes only the files the job made; any other file is
reported by path and left, with the directory.

After the scan, as in `scand process`, the kept sides are held in memory
together for OCR and the PDF writer, bounded by the job size limit.

The manifest's scan parameters record `page_geometry` and `paper_size`; a
manifest without them reads as `scanner` and Letter.

### Page geometry

With `page_geometry` `mac` (the default) the scanner returns its whole frame
for every side (no deskew, crop or paper-end detection; the frame is as long
as `paper_size`), and scand places each sheet itself on an exact page
(`src/geometry.rs`, the rule; `src/pipeline/place.rs`, the step).

**The rule** (`geometry::plan_sheet`, both faces together). The page is a
container the paper is placed into, never a knife. Each face gets one map: a
rotation by the sheet's angle, one uniform scale of at most 1 and a shift,
chosen so that every pixel either face shows that is not positively the
scanner's backing lands inside the page; every doubt keeps more. Ink, stamps,
ticks, ruled lines, signatures and pencil are never backing, whatever their
place on the frame. In short: backing is recognised by its colour and
smoothness (`BACKING_SMOOTH`); near-white padding rows at the frame's end and
the transition above them are left out of the fit and never removed or
painted; the angle comes from the long edges of both faces; the size class
(Letter, A4 or Legal) comes from the paper's measured size, or from
`paper_size`; a check vetoes any plan that would put paper-bright or content
pixels outside the page, falling back to a page that holds the whole frame;
and a plan that needs a reduction below `MIN_SCALE` (0.95), or has no size
class, gives the natural page, the whole frame turned by the angle at life
size. Page pixels with no source pixel are filled with the paper's colour.
`geometry::render` resamples once. On 70 real Letter sides (300 and 200 dpi)
every side became an exact Letter page containing everything it shows, with
reductions of 0.3 to 0.8 % at the median and at most 3.8 %.

**The step.** Once the scan is over, before the blank check, the two faces of
each sheet that pairs (`spool::sheet_pairs`; any other side alone) are
decoded, planned together (with `paper_size` as the size class) and each face
rendered onto its page, a few sheets at a time on up to 4 threads (about
140 MB each at 300 dpi). Unless blank sides are kept (`--blank-threshold 0`),
a sheet with both faces then gets its joint blank decision (Blank sides) on
the same thread, from the frames decoded for the placement and the plan, once
both pages are rendered, and with `bleed_through` `remove` its show-through
removal (Show-through removed; about 560 MB more per sheet). Either fails
alone (a panic in it included), never the placement.

The rendered page, encoded again as a JPEG at quality 0.95 (`ImageIO`'s
scale, the quality of the crops sent to the readers), is the page from then
on: the upright turn (`orient`, applied to the placed page), the page
pictures, the blank check's pixel rule, Vision and the readers read it,
unless the face's show-through was removed, when they all read the cleaned
page, which has exactly its geometry; the text layer is in its pixels. It is
held in memory from placement until the PDF is written (about 1.6 MiB per
Letter side at 300 dpi; a side whose show-through was removed also holds its
cleaned page and that page's picture; a side dropped as blank lets go of
them at once), outside the job's byte limit, which counts the spool's side
files only; it is made again when a job is processed again (start-up
recovery). Placement checks the daemon's stop flag before each chunk of
sheets, before every side file it reads and after each chunk; a stop ends
the step and the job is deferred. One line per sheet says its sides, the
page's size class (or `natural`), what the page contains (`paper`, `frame`,
`natural`), the angle, the reduction and each face's padding rows; numbers
only. A sheet that cannot be planned or rendered is logged and processed as
scanned, as with `none`; the job never fails for it. `scand process
--page-geometry mac` runs the same step on a folder of frames (`--duplex`
pairs them).

The page contains every pixel of the frame that is not the backing (nor
padding or its transition), but the frame is only as long as `paper_size`: a
sheet longer than the selected size is cut off by the scanner at that length,
before scand sees it. On a sheet shorter than the paper size (a half-size
sheet) the scanner's backing shows on the page below the paper. The joint
blank decision of a duplex sheet (Blank sides) does not count the backing the
plan verified (`Cover::Backing`), so a blank back of such a sheet can be
dropped; a side judged alone is judged on the placed page as it is, and its
blank back is no candidate and is kept.

**In the PDF.** The PDF page is the plan's page at the scan resolution:
exactly 612 x 792 pt for Letter, 612 x 1008 pt for Legal, and for A4 the
nearest whole pixels (2480 x 3508 at 300 dpi, 595.2 x 841.92 pt). A page
whose picture is stored as received (`--pdf-images original`, or a fallback
of the fidelity guard) embeds the scanner's JPEG unchanged but places and
clips it by the page map: it is drawn through the plan's map composed with the
page's upright turn, clipped to the page, over the page filled with the
plan's paper colour (`PdfWriter::add_placed_page`); the guard's size test
compares a picture with that JPEG. A page whose show-through was removed is
stored as its cleaned page's picture instead, no larger than that JPEG
(Show-through removed), and the size test compares with that picture. The
drawing matrix (unit square to points) need only be finite and invertible; the
cap on scale applies to the pixel map. If the writer refuses a placement
anyway, the rendered page is written in its place and counted and said as a
replaced picture. Each placed side is bound to the SHA-256 of the side file it
was placed from; when the PDF is built the file is read again, and if its
bytes changed the job fails and keeps its spool, as for a side file whose
length changed. Every other picture is made from the rendered page.

With `scanner` the scanner straightens and crops each side (14 in area) and
nothing more is done; with `none` the frames are read as they are.

### Show-through removed

**What.** Print on one face of a sheet shows through the paper as a faint
mirrored copy on the other. With `--bleed-through remove` (the default) each
duplex sheet with both faces gets, per face, the levels by which every pixel
is lifted to take that copy out (`src/showthrough.rs`), and every reader
reads the lifted page (`Job::page_bytes`): the blank check (the joint
decision, the production pixel rule and Vision), the per-side show-through
check, the bleed-through word step, the page and block readers
(`engine:paddle`, `engine:ovis` and any other), the missed-words stage, the
dispute tiebreaker and the name model. The PDF's picture is made from the
cleaned page too (placed under `mac`, turned upright as it was read), at
every `pdf_images` level, so the visible page has the show-through removed
and the words lie on it where they lie on the page read.

The lifted pixels are encoded twice (`place::CleanPage`): at quality 0.95
for the readers, and as the page's picture stored as received at the
highest quality whose file is no larger than the scanner's JPEG of that side
(`place::picture_jpeg`: the 0.95 file when it fits, else at most four
encodes bisecting the quality between 0 and 0.8, first at 0.4, keeping the
best that fits, or the smallest made if none does). The limit is a size
rather than the scanner's quality number, which is on the scanner's scale
and not `ImageIO`'s, and which a file handed to `scand process` does not
carry. With `original` a cleaned page is stored as that picture, drawn pixel
for pixel over the whole page (`Original::page_picture`); a face the removal
does not change, or a sheet whose removal failed, keeps the scanner's JPEG
(placed: drawn through the placement). With `layered` and `recompressed`
the picture is encoded from the 0.95 page's decoded pixels and the fidelity
guard compares it with that page, as for any page; the picture stored as
received is its size test and its fallback, so a cleaned page never costs
more than the scanner's JPEG it replaces. `--bleed-through keep` removes
nothing: no pixel and no word. Simplex pages and sides whose other face is
missing are read as scanned; so is `scand process` without `--duplex`.

**Where it runs.** On the two raw frames as scanned (before any
straightening), with the panels between the folds across the feed that the
joint decision finds (`showthrough::panels`), in the same call as the joint
decision (Blank sides, `sheetblank::judge_and_clean`). Under `mac` that is in
the placement thread once both faces are rendered; each changed face's
frame is lifted in place and rendered through the plan once more
(`geometry::render_edited`, with a proof of the frame's fingerprint taken
before it changed). A sheet not placed gets it where the blank check decodes
it for the decision (`joint::judge_pairs`), or, with no blank check
(`--blank-threshold 0`), in a step of its own (`Job::clean_unplaced`,
`place::clean_pair`); `scand process --duplex` does the same. A failed
removal (including a failure to encode either reader page) invalidates the
joint decision: both faces are kept and read as scanned. When either face is
lifted, both source files are bound by SHA-256, even for an unplaced sheet
whose other face wasn't itself lifted. One line per sheet: where its map
came from (sheet fit, global shift or the scanner's constants; how many
panels had a fit of their own), the matches and their residual, each face's
strength, pixels and levels lifted, the times; or why nothing was removed:

```
show-through: sheet 1 (sides 1 and 2): sheet fit (94 matches, 94 kept, residual 0.46 px), 2 of 3 panels on their own fit; strength front 4.591, back 0.093; pixels lifted: front 0, back 214616; levels: front 0, back 2582657; 1834 + 91 ms
```

(the front's other face is blank: its fit is no show-through, and nothing
of it is lifted).

**Method.** It reproduces the "careful" removal of the measuring program of
2026-12-14 that the owner approved. All of it works on the scanner's frames
before any straightening, the back mirrored, and lifts luma levels that are
added to each of red, green and blue.

1. *Registration* (`showthrough/register.rs`; it never refuses). A global
   shift is searched on rasters reduced 8 times (12 reduced pixels each
   way). Then patches of 256 pixels every 128 are matched about it, coarse
   (reduced 4 times, 4 each way; the peak must lead the best shift 2 or more
   reduced pixels away by 0.05, `MIN_SHARP`) and fine (4 pixels each way, a
   sub-pixel parabola, the peak inside the search and at least 0.20
   normalised correlation, `MIN_NCC`), in both directions pooled (each
   face's print against the other's ghost, the target's own ink, over 50
   levels under its paper and 2 pixels round it, taken out). The shifts are
   fitted per axis as `a0 + a1 x + a2 y` about the frame's centre, in four
   rounds dropping matches beyond three robust deviations (at least 0.75
   pixel). The fit needs 6 matches left (`MIN_TILES`) spanning at least half
   a patch stride (64 pixels) on each axis: a single row of reversed matches
   would otherwise collapse the whole panel onto that row. Without that
   support the map is the global shift, and without one either (a flat
   frame) the scanner's measured constants (+1.05 pixels across and -6.5
   along at 300 dpi, +9.0 and -4.5 at 200).
2. *Panels.* Each panel between folds across the feed uses the matches lying
   wholly inside it; its rows use that fit if it has the same support, and
   other rows use the sheet's map.
3. *Prediction* (`showthrough/transfer.rs`). The other face's relative
   darkness `(paper - luma) / paper`, kept within 2 pixels (at 300 dpi) of
   its print (darker than a quarter of its paper), is carried through the map
   and blurred by Gaussians of 0.75, 1.5, 3, 6 and 12 pixels (at 300 dpi).
   The face's relative darkness is fitted as their weighted sum and an
   intercept by least squares over its usable paper (40 pixels in from the
   frame, both papers over 170) away from its own ink (over a fifth of its
   paper, or over 8 % where no print is near, and 3 pixels round it), then
   twice more away from where the last fit left more than six noise
   deviations or a third of the paper. The ghost `P` is the fit less its
   intercept, in levels of the local paper. The five blurred planes are made
   a band of 64 rows at a time, never whole.
4. *Paper.* The local paper level is the 80th percentile of the levels in
   (130, 253.5) of each square of 64 pixels (the median of the squares that
   have enough such pixels where one does not), the median of the 3 x 3
   squares round it, interpolated between square centres.
5. *Careful lift.* With `D` the pixel's darkness under its local paper, it is
   lifted by `min(1.5 P + 3, D)` where `P >= 1` and `D <= 1.5 P + 15`, else
   not at all (a plausible fit can still predict a large lift over dense
   bars). Definite print (`D >= 60`) and its rim (`D > 50` with two definite
   pixels within two pixels) are left alone. A faint mark inside the gate can
   lose up to the ghost's lift.
6. *No ghost without show-through* (`Fit::plausible`). A face whose fit is no
   show-through (the weights' sum 0 or less or over 0.25, or any weight
   outside plus or minus 0.25, `MAX_STRENGTH`) is not lifted at all. Where
   the other face is blank, its specks and creases are all the fit has, and
   it would lift the face's own print.
7. *Colour.* Strong colour (at least 77 levels between the highest and lowest
   channel) is left alone. Otherwise each channel gets the lift, saturating
   at 255, and the blank decision measures the luma of those clipped
   channels, not the luma plus the lift.

**Measured** (seven real sets, 51 duplex sheets: ten-sheet sets at quality 50
and 95 at 300 dpi and quality 95 at 200 dpi, three folded sets and one flat
set; `examples/showthrough.rs` for the maps, fits and pictures,
`examples/clean_readers.rs` for Vision on the pages as the job places them,
as scanned and cleaned). Every sheet was registered by its own fit (49 to
442 matches, residual 0.22 to 0.71 pixel); none fell back to the global
shift or the constants. Of 118 panels, 101 had a fit of their own. Faces with
print behind them fitted strengths of 0.007 to 0.094, where faces whose
other face is blank fitted -0.58 to 9.8 and, lifted, would have lost their
own print by up to 212 levels. Vision read 16,787 words as scanned and
16,758 cleaned; of the words lost, 109 lay where the other face has a word,
and the 16 others had their print unchanged (Vision read the same print
differently). No pixel 30 % or more under the paper changed on any frame. On
the true blank sides Vision read no word of the cleaned page on 16 of 18. The
removal took 0.72 to 0.92 s a 300 dpi sheet and 0.32 s at 200 dpi on 16 cores
alone; in the job (4 sheets at once) a sheet's joint decision with it took
0.9 to 2.6 s, the placement step 3.5 to 8.0 s a ten-sheet set, and the job's
peak memory was 1.84 to 2.14 GB.

**What it cannot do.** A ghost darker than `1.5 P + 15` (soaked-through pen
ink along a fold, a ghost stronger in a band than the face's single fit, JPEG
noise on a ghost at quality 50) is not touched: on six of the nine real true
blank sides the blank rule keeps, 79 to 99 % of the dark cells left lie over
the other face's print (on the other three, creases, a curled corner's shadow
and a dog-ear). A ghost darker than a fifth of the paper everywhere is own ink
to the fit, which then predicts too little. A faint mark lying over a
predicted ghost and within the gate loses up to the ghost's lift.

### Blank sides

Dropping a side that has content is the unacceptable failure; keeping a
blank side is the safe one. Every rule below leans toward keeping, and a
side that cannot be judged (a decode or Vision failure, a changed file) is
kept. With `--blank-threshold 0` no side is dropped.

**Duplex sheets: the joint decision** (`src/sheetblank.rs`; the job's part
is `Job::judge_sheets` and `scan/job/joint.rs`). Each sheet whose front and
back pair (`spool::sheet_pairs`) and both completed is judged as one, on the
pages the readers read: with `bleed_through` `remove`, each face with the
other face's show-through removed (Show-through removed); the removal and
the decision come from one call, `judge_and_clean`. The decision:

1. *The rule's thumbnail.* The blank rule below (`src/blank.rs`) runs on a
   thumbnail made straight from the frame's luma, lifted for show-through,
   each thumbnail pixel carried through the face's map (the plan's with
   `page_geometry` `mac`, else the whole frame) with a Catmull-Rom kernel.
   That kernel reproduces the production thumbnail: on 110 real sides the
   counted pixels are 0.92 to 1.21 times the production rule's on the 19
   sides under 2000 and 0.96 to 1.02 times on the others.
2. *Causes.* Each dark pixel the rule counts is explained by the first
   cause that clears it. *Backing:* its centre lies on verified scanner
   backing (`Cover::Backing`, `mac` only), or it stops being dark when the
   backing and the blurred paper edge beside it (a ramp of a few pixels that
   rises all the way to the paper) are lifted to the paper's level.
   *Crease:* it stops being dark when the frame pixels a crease explains are
   lifted too (`src/folds.rs`: a fold is a lighting step at the same mirrored
   place on both faces, found on the thumbnails of the frames as scanned; a
   dark pixel in the fold's shading band is crease only if it is no darker
   than the crease's own shading allows). *Remainder:* everything else.
3. *Marks are whole.* In each connected group of counted pixels whose centre
   is off the backing, a remainder pixel outside every crease band is the
   rest of no crease: the group is a mark, and none of it is crease or
   backing edge. Within the folds module a dark group that holds any pixel
   it does not explain, or is longer than 25 mm, and every explained pixel
   within 0.5 mm of an unexplained dark one, is counted again as well.
4. *Verdict.* A face is blank only if its thumbnail is paper, its remainder is
   under the rule's limit, no connected group of the remainder is a stroke
   (its darkest pixel at most 0.6 of the paper level and its box 3 mm or more
   on the longer side), and its frame holds fewer than three strongly
   coloured pixels (at least 77 levels between the highest and lowest
   channel; one or two can be a JPEG speck, but both grey thumbnails can miss
   a whole saturated yellow stroke). The colour veto changes no counts.

The joint decision's "blank" is necessary to drop a face and never
sufficient: it can only add drops of faces the per-side check kept solely
for dark pixels the decision explains (backing, crease), never one kept for
marks of its own or for words Vision read that are not confirmed as
show-through. After it, in order:

1. *Decision.* A face the decision does not call blank is kept.
2. *Production count.* The per-side pixel rule on the same page (the cleaned
   page where one was made, else the placed page with `mac`, else the side
   file) counts its dark pixels; less the pixels the decision explained,
   they must be under the limit both as that rule's own fraction of its
   interior and under the decision's limit. This keeps what the production
   thumbnail sees and the decision's luma does not (a coloured stamp whose
   luma is above 80 % of the paper but that is dark to the production
   grey). A page that is not paper to it, or a rule that could not run
   (warned), keeps the face.
3. *Vision,* in the per-side modes and with the per-side logic, on the same
   page (the show-through check reads the same pages, its verdict bound to
   the bytes Vision read and the pixel rule judged). `pixels`: Vision is not
   asked. `ocr`, or `show-through` with `--bleed-through keep`: any word
   keeps the face. `show-through` with `--bleed-through remove`: Vision reads
   the face and its other face (that page goes to the pipeline anyway); no
   words lets it go; with words, the per-side show-through check
   (`Job::check_sheet`, below) runs on the sheet, and the face goes only if
   some words are confirmed bleed-through and the own-mark guard finds
   nothing (ink left on the painted page is no veto here: step 2 measured it
   against the decision's explanations), and only under that check's partner
   rule (`show_through::drops`: not when its other face is dropped, is
   confirmed too, or is clean to that check). A face Vision could not read
   stays.
4. *Bytes.* Each decision is bound to the SHA-256 of both side files it
   judged (as read for the placement under `mac`, or for the decision); just
   before a drop is committed both files are read again, a placed face's file
   must still be the bytes it was placed from, and a page Vision read of
   either face must be the page now; otherwise neither face is dropped (a
   warning), and the pipeline meets the changed file as it meets any other.

A face dropped that the plain rule keeps on its page as scanned (blank only
once its show-through was removed) is recorded as blank apart from
show-through (`show_through` in the manifest and the result), any other as
blank. With `mac` the decision is made in the placement step (Page geometry)
from the frames and plan it already holds. A sheet not placed (`scanner`,
`none`, or a placement that failed) has its two side files read and decoded
once each in the blank check, a sheet at a time on up to 4 threads under the
pixel test's admission (1 GiB of decode memory and 256 MiB of file bytes; a
sheet weighs both frames' decodes, their RGBA copies and 40 bytes a pixel a
face for the removal's and the decision's planes, about 810 MB for a Letter
sheet at 300 dpi, so one at a time); its sides' own pixel rule is taken from
the same decodes, and again from the cleaned page of a face the removal
changes. A failed decision (different frame sizes, resolution outside 100 to
1200 dpi, a mismatched plan, a read or decode failure, a panic) keeps both
faces and logs the reason. Unplaced inputs below the cleaner's minimum size
(under 2 in on a side) use the separate per-side check. Each face gets one
line with the breakdown (thumbnail pixels: counted, backing and of it the
paper's edge beside it, crease, remainder with what the whole-mark rule gave
back of each cause, the limit), the verdict, whether the plain rule on the
same thumbnail agrees and what it says of the page as scanned, the
production count, Vision's word count where it read it, the show-through
check's confirmed words and guard where it ran, and why it was kept or
dropped, naming the protection that kept a face the decision calls blank;
the sheet's line gives the folds found and the time; numbers only
(`Decided::joint_line`).

**Measured** (real Vision, `scan::job::tests::joint::real_sheets` with
`SCAND_JOINT_REAL_VISION=1`, `mac` on Letter, `show-through`, on seven real
sets: flat, folded and ten-sheet sets at quality 50, 75 and 95). No printed
side was dropped, and none of the nearly blank sides that must stay. Some
true blank sides are kept because the decision does not call them blank:
what is left on them is a ghost darker than the removal's gate (Show-through
removed, "What it cannot do") or a local registration error. Keeping them is the safe
failure.

**Every other side** (a single-sided job, a sheet that cannot be told,
or unplaced inputs too small for removal) is judged alone.
The rule is paper-relative and leans toward keeping a side (`src/blank.rs`).
It looks at a grayscale copy of the side, 1400 px on the long side, and
ignores a band of 3 % at every edge (the shadow the scanner leaves). A side is
a blank candidate when the median level of the rest is at least 160 (so paper,
not a dark page or a photograph) and fewer than 0.01 % of its pixels (a
`--blank-threshold` of 0.0001, at most 0.05) are darker than 80 % of that
median. `--blank-check` says what else it takes to drop a side:

- `show-through` (the default): as `ocr`, and a side that is blank apart
  from the other side of its sheet showing through is dropped too, whatever
  Vision read on it that the bleed-through rule cannot confirm, unless the
  own-mark guard finds darkness on it that the show-through does not account
  for (see "Blank apart from show-through" below). A side the rule cannot
  judge (no partner on its sheet, as in a single-sided job or on an unpaired
  sheet, or `--bleed-through keep`) is judged exactly as under `ocr`.
- `ocr`: Vision also finds no text on the candidate. Any word keeps it (a
  side whose only words are bleed-through is kept, its words removed in the
  pipeline).
- `pixels`: the pixel rule alone decides.

The pixel rule
judges the sides on up to `--workers` threads (the job reads each side's file
in turn and hands it over), and the verdicts are used in side order, so the
result and the warnings are those of a check one side at a time. Each side
is decoded whole before it is thumbnailed, so a side is handed over only once
its decode memory, estimated from its header (its pixels at 4 bytes, twice
when its orientation tag turns it), fits beside the sides already handed over
within 1 GiB, and their encoded bytes within 256 MiB; a side over either
limit goes alone (`scan/job/judging.rs`). Eight turned 300 dpi letter sides
(67 MB each) all fit, so ordinary jobs are judged fully in parallel at the
default `--workers`; a turned side at the spool's 250-megapixel limit is
judged alone. With `ocr` and `pixels` the rule decides only whether a side
is a candidate; `show-through` (with `--bleed-through remove`) also asks it
for the faint sides (below) and keeps the SHA-256 of the bytes it judged. A stop during the
check (the pixel rule, Vision's reads, the show-through check) reads no
more sides, drops none, records none as dropped and warns of none (the job
is left for the next start). A side that
cannot be judged, or a failed Vision call, keeps the side. Each side gets one
line on stderr (the daemon's log) with what the check measured and decided:
its paper level, the share of its pixels darker than the candidate threshold
(and than the show-through threshold where that was asked), whether it is a
candidate and has a partner, Vision's word count and how many of the words
were judged bleed-through, the own-mark guard's result, and the branch that
kept or dropped it; numbers and counts only (`scan/job.rs`, `Decided`). The constants are
chosen from the geometry of a legal-size page at 300 dpi. A full-page flat
tint looks blank to the rule and Vision does not catch it either.

Vision reads the sides the check needs in batches of 8, and its pages go to
the pipeline (`scan/job/reuse.rs`, keyed by the SHA-256 of the side's
bytes, each handed over once and then released): a kept side the check
read is not read again as scanned (only a page the orientation step turns
is read again, as for any page), so the check adds no page read to a job;
with `ocr` a kept candidate is read once, not twice. It can add Vision
calls: the check's batches are calls of their own, and the pipeline asks
about the sides the check did not read in runs as they lie (a run of 4 or
more next to each other, or all of them, is passed as it is) and copies
the scattered ones into calls of at most 8. A batch whose answers are not
one per side is not used at all (its sides are kept), though a timeout in
it still ends the job. The
daemon's jobs and its start-up recovery read with Vision under the stop
flag (`vision::recognize_pages_until`): a stop sends no more pages, and a
job stopped that way is deferred, not failed.

**Blank apart from show-through** (`--blank-check show-through`, the
default; `src/blank/show_through.rs`). A blank back whose only "text" is the
other side showing through does not belong in the PDF, but `ocr` keeps it as
soon as Vision reads one word of the show-through. This per-side check
serves the sides judged alone and, in the joint decision, the Vision veto
(step 3 above). With `--bleed-through remove`, a side is checked when it has
a partner (the other face of its sheet, paired by `spool::sheet_pairs`) and
is either a candidate or passes the pixel rule with a dark ratio of 0.4 in
place of 0.8 (`SHOW_THROUGH_DARK_RATIO`: the bleed-through rule takes a word
for show-through only when its contrast is at most half of the print behind
it, and print is at most black, so show-through at most halves the paper
level, while black print fails 0.4). Fronts and backs are checked alike: a
sheet fed the other way up has its blank face in front. Vision reads the
side and its partner. The sheet is judged only when its two sides can be
laid over each other exactly (`judgeable`: the same pixel size, each of
Vision's pages that size, and no orientation tag that turns or mirrors
either side) and both side pages are still the bytes Vision read and the
pixel rule judged (their SHA-256). The sheet is cleared exactly as the
pipeline clears it (`sheets::clear_sheet`: the bleed-through rule, the paint
of the removed words, and the check that every removed word's place was
painted), and the side is dropped only when Vision found at least one word
on it, the rule judged at least one of them bleed-through and removed it,
every word the rule removed had its place painted, the own-mark guard finds
no mark of the side's own on the page as read, and the page as painted
passes the pixel rule at the job's threshold.

The guard (`blank/show_through/guard.rs`) asks that the darkness of the page
as read be the other side's print showing through, as the sheet's own
show-through relation predicts it. The relation is measured on the working
rasters the bleed-through step made (150 dpi): the shift at which the side's
removed words matched the other side, and the strength (the median of the
side's darkness over the print's, on the pixels with print of 60 grey levels
or more behind them, for the blur, none or the 1 2 1 kernel once or twice,
that leaves the least darkness unexplained near the print). Each pixel's
prediction is that strength times the darkest blurred print within one
working pixel (a registration a pixel off is no mark); what the pixel is
darker than that, averaged over its 3 x 3 neighbourhood, is left
unexplained, inside the area the paint changes and outside it (on bare paper
the prediction is nothing, so the same test sees marks lighter than the
pixel rule's 80 %). A coherent group of 28 working pixels or more (about
0.8 mm²) left unexplained by 9 grey levels or more keeps the side (`darkness
show-through does not account for`); a relation that cannot be measured (no
consistent shift, fewer than 400 pixels with print behind them) keeps it
unjudged. The band the pixel rule ignores at the edges is ignored here too.
The level and size were chosen on the 228 sheets of the synthetic duplex set
(`synth duplex`; `GUARD_LEVEL` and `GUARD_GROUP` in
`src/blank/show_through.rs` give the figures).

A word the rule does not judge bleed-through does not count (`check_side`):
the guard and the painted page decide. Everything else keeps the side: a
mark of its own, ink left after the paint, no words or no word judged
bleed-through (nothing places the other side behind it), no partner or a
sheet that cannot be told, a failed or missing Vision read of either side,
Vision answers that do not match their pages one for one, sides that cannot
be laid over each other, side files that changed, a paint that cannot be
made. A side whose partner is dropped as blank is kept, and when both sides
of a sheet qualify both are kept: this rule alone never takes a whole sheet.
A side the rule cannot judge is judged exactly as under `ocr`: with no
partner (a single-sided job, or a sheet that cannot be told) or with
`--bleed-through keep` the show-through step is not run, no side is read as a
partner, and a candidate is dropped only if Vision finds no word on it. The
sheets are checked one after another, with the stop flag looked at before
each and after the last (a stop drops nothing and records nothing as
dropped). A sheet whose side is kept is cleared again by the pipeline.
Stderr gets `show-through check: N sides judged, M dropped, kept: ...`
(counts and kinds) and `dropped M sides blank apart from show-through: ...`
(side numbers). The manifest marks such a side `blank` and `show_through`,
the job's result lists it apart (`show_through_dropped`), and the daemon's
job line adds `, M show-through only`.

### `scand scan`

`scand scan HOST` is one job from the feeder to a published PDF
(`src/scan/`). It resolves a host name itself, unlike the daemon (see Open
questions). In order: it parses the command line (a usage error exits 2); it
makes the checks that touch no scanner (Vision's model passes its
self-check, `--out-dir` is writable, the job's spool directory is created);
it connects to the scanner; it runs one ESC/I-2 session: `STAT`, a duplex
colour JPEG `PARA`, `TRDT`, `IMG ` polls into the spool, then `FIN ` and
unlock on every path; if there is something to publish, a separate
best-effort session asks the scanner's name (see "The scanner's name, in a
session of its own"); then the job's processing, which is Document flow from
page geometry on. The same job body serves the daemon. It ends in one
outcome (`JobResult`):
whether the job finished or failed, whether the scanner is still reachable,
and the feeder state if the session saw it (empty after a normal end or a
paper-empty error; unknown after a jam, a cancel, a stall or a lost
connection, in which case the daemon asks the scanner). Exit status:

| Status | Meaning |
|---|---|
| 0 | A complete document was published |
| 1 | The scan was fine but no document was made (OCR or publish failed, or every side was blank); spool kept |
| 2 | Usage error |
| 3 | Feeder empty; nothing scanned |
| 4 | Scanner unreachable or locked by another client; nothing scanned |
| 5 | The scan ended early and an incomplete PDF was published |
| 6 | The scan ended early and nothing was published |
| 7 | Vision's compiled model is damaged or could not be checked; nothing scanned |
| 8 | A Vision read did not answer within its limit twice; nothing published, spool kept |

An empty spool (no side was ever completed) is removed. Otherwise the spool is
deleted after a successful publish unless `--keep-spool`, and kept on every
failure before a publish.

### Failure rules

- **Scanned pages are never lost.** The spool stays until the PDF is saved. At
  start-up, the daemon finishes the open jobs it made and reports every other
  job left in the spool by path.
- **Reader or hosted-model failure.** A failed reader call costs only that
  reading, and a word is replaced only where two readings still agree; where
  they do not, Vision's word stays. A failed or timed-out tiebreak request
  passes its disputes to the next tier, and a dispute that no tier settles
  keeps Vision's word. No notification says that text correction was
  incomplete. A failed engine batch fails only its own items (see Local model
  engines). Any failure of the file-name call, or an answer that
  is refused, falls back to the default name.
- **Vision read that hangs.** A read past its time limit is abandoned and
  tried once more on a fresh recogniser; a second expiry fails the page and
  the job (in the missed-words stage it stops that stage for the document,
  and the job goes on without added words), and the daemon
  restarts itself once the failure is reported (see Vision read time limit).
- **Jam mid-document.** Keep the pages scanned so far. A side whose transfer
  did not finish (no `pen` page end) is left out. The same rule covers a
  device error, a cancel at the scanner, a stall and a lost connection. By
  default (`--on-failure publish-partial`) a PDF is built from the complete
  sides and its name gets ` (incomplete)`. With `--on-failure keep-spool`
  nothing is published and the spool stays, held: start-up recovery lists it
  by path and leaves it. The scanner is released either way. Whether to hold
  the pages and append the rescanned ones instead is open (see Open
  questions). The notification says the scan is incomplete or failed; it
  does not say from which sheet to rescan, nor that `err ADF PJ` only clears
  by opening and closing the cover (the Stop button does not clear it).

## Filename

A published document is `YYYY-MM-DD <description>.pdf`. The date is
the local calendar day on which the scan was made: the job's start, kept in
its manifest, so a job a restart finishes keeps the day it was scanned and a
scan finished after midnight keeps the day before. The description is a
language model's answer: `<Source> - <Title>` (`Northgate Federal Savings -
Change to Branch Hours`), or `<Title>` when there is no source in the name;
Apple's model on this Mac unless `--name-model` says otherwise (`none` turns it
off). The source is the organisation or person the document comes from: the
sender of a letter, the shop of a receipt, the bank of a statement. Whenever
the model cannot name the document (off, unavailable, failed, refused, timed
out, a rejected title, too little text, text too long for the model) there is
no description and the file is `YYYY-MM-DD Scan.pdf` (the default name). A
`--name` is used as given, with no date. The name says what the document is,
not that it was scanned: the model is told so, and an opening such as `Scan
of` that it writes anyway is removed from its title (Model-written names,
below).

### Order

The name is chosen after OCR and correction, and is the first of these that
applies:

1. The name the job already recorded in its manifest (its text, the source
   a model named, and where the name came from: `explicit`, `model` or `default`), used
   exactly. A job recovered after a restart takes this path.
2. `--name`, if given (refused if empty, holding `/`, `:` or a control
   character, starting with a dot, or over 200 bytes). No model is called.
3. Unless `--name-model none`, the model's source and title, which are the
   description.
4. No description: `YYYY-MM-DD Scan`.

A document built from a failed scan gets ` (incomplete)` after its name. A
name that exists gets `-1`, then `-2`, …, between the whole name and `.pdf`
(`2026-12-06 Letter (incomplete)-1.pdf`); a number that is taken, a
`-1` included, is skipped, and each try is the atomic no-replace rename of
Document flow, so a concurrent writer is never overwritten. A `--name` and
the default name keep to the file system's 255 bytes with the incomplete
suffix, the highest number (`-9999`) and `.pdf`. The extension point
`NameSuggester` in `src/scan/name.rs` has no implementation: it returns
nothing.

### The length of a described name

Generated names aim at about 30 characters, short enough to read whole in a
directory listing. The description (what is between the date and `.pdf`) is
shaped by these limits (`scan::name`):

| Limit | Characters | What it does |
|---|---|---|
| `DESCRIPTION_TARGET` | 30 | What the model is asked for: a title of at most 4 words, and, when a title is over the soft limit, a shortening request for at most 30 characters (fewer for multi-byte text) |
| `DESCRIPTION_SOFT` | 45 | The most a description has (`soft_room`; the file name's own room when that is smaller): a longer title is shortened, and the source is placed beside the title only if `<Source> - <Title>` is within it |
| `DESCRIPTION_GENERIC` | 60 | The most a description has when its title is generic (below) |
| `MAX_DESCRIBED_CHARS` | 95 | The whole file name of a described document (below) |

The title is final before the source is placed beside it by code
(`namegen::source::place`): the source goes in whole when `<Source> - <Title>`
is within 45 characters, else in its short form when that is
(`source::short_form`: legal forms such as `Inc.`, `LLC`, `Ltd`, `GmbH`,
`P.C.` dropped from its end, nothing else changed, so `Department of Labor
and Industries` has none), else not at all. The title always wins over the
source. A title of 31 to 45 characters is kept as the model wrote it: 30 is
the target, not a cut.

**Generic titles.** A title that only says what kind of paper it is
(`Statement`, `Receipt`, `Invoice 4471`) is of little use without the
organisation it came from, so its source gets more room. The rule is
`namegen::title::is_generic`, by words, letter case and punctuation aside
and no model asked: a title is generic when it has at least one word of
`title::KINDS` (words that name a kind of document: `statement`, `receipt`,
`invoice`, `bill`, `notice`, `letter`, `order`, `summary`, `confirmation`,
`reminder`, `minutes`, `stub` and the like, 73 in all) and every other word
is a word of `title::QUALIFIERS` (words any organisation's document of that
kind could have: `account`, `monthly`, `annual`, `purchase`, `payment`,
`sales`, `customer`, `important`, `past`, `due`, `your`, `no` and the like,
62 in all), a connecting word (`of`, `for`, `the`) or a number of digits
only, but not a number right after `form` (`Form 1098` names which form).
So `Statement of account`, `Receipt for purchase`, `Order Confirmation`,
`Invoice No. 2025-118` and `Remittance stub` are generic; `Credit Card
Statement`, `Disconnection Notice`, `Earnings statement`, `Form 1099-INT`
(`int`), `Notice CP2000` (`cp2000`) and a title in another language
(`Facture`) are not. The lists are English and short on purpose: a word
they lack makes a title specific, so the rule errs towards the 45
characters. Beside a generic title the source is placed
(`source::place` with `scan::name::generic_room`, `DESCRIPTION_GENERIC`,
60 characters), the first that fits:

1. as it is, within 45 characters;
2. the first of its shorter forms within 45 (`source::shorter_forms`, each
   only dropping words of the source, never adding or abbreviating one:
   without its legal forms at the end, `Inc.`, `LLC`, `Ltd`, `Corp`, `Co`,
   `Company`, `Corporation` and the rest of `LEGAL`; then also without
   `The` at its start; then also without the words of a department or an
   office at its end, `Department`, `Division`, `Office`, `Billing`,
   `Collections`, `Patient`, `Customer`, `Services` and the like, with the
   comma before them, and any dash or other word without a letter or digit
   left at the end; while a word that names someone and 6 characters
   remain, and only a form that is a valid name reading back as it is: none
   that starts with a dot or ends in `.pdf`, which the manifest would
   refuse after a restart);
3. the first of its shorter forms, else the source as it is, within 60
   (beyond 45 the words that say nothing go first);
4. its shortest form cut after its last whole word within 60, without a
   dangling connecting word or dash, if at least two words with a letter
   or digit, 6 characters and a word that names someone are left, and it
   is a valid name as above;
5. else no source.

So `The Lakeshore Community Credit Union` beside `Statement` is `Lakeshore
Community Credit Union - Statement` (44), and `Saint Wendeline Regional
Medical Center Patient Billing Office` beside `Letter` is `Saint Wendeline
Regional Medical Center - Letter` (48). Every other title keeps the
45-character rule above exactly. The 60 is within an incomplete
document's room with the largest number, 62, so the file name never
shortens such a source again (below).

One budget holds the whole file name of a described document:
`MAX_DESCRIBED_CHARS`, 95 characters, for `YYYY-MM-DD ` (11), the
description, the incomplete suffix and number if any, and `.pdf` (4), so
that every suffix takes its room from the description. Every other limit of
the file name is derived from it: the description has 80 characters without
a suffix (`DESCRIPTION_CHARS`). A description within the namer's 45, or 60
beside a generic title, fits it with any suffix; the rules below apply to a
longer name (one recorded in a job's manifest) and to the 255-byte limit.

The title matters more than the source (most often the source can be
inferred from the title), so when the description does not fit
(`scan::name::fit`) the source gives way first, by code, never by a model:

1. The title is kept whole; the source gets the characters left beside it
   and the separator: as it is; without a subdivision after its first comma
   (`State Department of Labor, Unemployment Insurance Division` becomes
   `State Department of Labor`); without trailing legal forms and department
   words while a name remains (`Brightline Staffing Partners LLC` becomes
   `Brightline Staffing Partners`); then cut after its last whole word that
   fits, keeping its leading words, without a dangling `of`, `and` and the
   like (`namegen::source::shorten`).
2. Below 6 characters, cut to a single word from a longer name (`Municipal`,
   `Mountain`), or with only generic words left (`Department`, `Claims`), the
   source is worse than none: it is dropped with its separator.
3. Only a title that does not fit alone is cut (and then there is no
   source): at a word boundary, without a dangling `of`, `from`, `and`,
   `for`, `the` and the like; a single word longer than the room, at a
   character. The namer keeps the title within its 45 characters, fewer
   than the description's room in the file name
   (`scan::name::description_room`: 80 characters, 67 for an incomplete
   document, whose suffix it knows), and 200 bytes (Model-written names,
   below), so this happens only to a name recorded before.

When the publish step adds a number (`Staging::publish_candidates_with`),
each try's name is fitted again with its suffix: the source gives up its
characters first, then the title its tail, so every try is within the
budget, and the manifest's publish intent records the exact name taken. The
name also keeps to 255 bytes, in the same order: with many multi-byte
characters the source is shortened further or dropped, and only a title
over the bytes alone is cut to them, at a word boundary.

### The document's own metadata

What the PDF and its file say about themselves is fixed and small. Nothing
about the network, the scanner's address or serial number, the host or the
user goes into either, and nothing more is taken from the page than the
model's description (no author, no document date, no keywords beyond
`scan`).

- **Document information dictionary** (`src/pdf/meta.rs`): `Title` is the
  description alone (no date; `<Source> - <Title>` with the
  source as the namer placed it, or the title), `Scan` when there is none, the
  given name with `--name`; `CreationDate` and `ModDate` are the scan time in
  PDF date format with the local UTC offset (`D:20261206143012-08'00'`);
  `Producer` is `scand <crate version>`; `Keywords` is `scan`. There is no
  `Author`, no `Subject` and no `Creator`: Spotlight's PDF importer (checked
  with `mdimport -t -d2`) turns an information-dictionary `Creator` into both
  `kMDItemCreator` and `kMDItemAuthors`, so `scand` would be listed as the
  document's author, and no arrangement keeps one without the other. `Producer`
  becomes `kMDItemEncodingApplications` (`scand <version>`), which says what
  made the file. Text strings are written as printable ASCII with parentheses
  and backslashes escaped, or as UTF-16BE with a byte order mark.
- **XMP**: an uncompressed metadata stream on the catalog with `dc:title`,
  `xmp:CreateDate`, `xmp:ModifyDate`, `xmp:CreatorTool` (`scand`; the one
  place the tool is named as a creator, and one that Spotlight does not read),
  `pdf:Producer` and `pdf:Keywords`, built from the same values
  (`dc:language` joins them if a language is ever set).
- **Catalog `/Lang`**: omitted. Vision is asked for English (`en-US`), which
  is a setting of the recogniser and not something it detected; nothing in
  the pipeline measures the text's language, so none is claimed. The writer
  takes a tag if a caller ever knows one for certain
  (`Metadata::lang`).
- **Trailer `/ID`**: two identical random 16-byte strings per document
  (`ring`'s system random generator, which the crate already depends on).
- **Not PDF/A.** None of its conformance claims is made.
- **Extended attribute** `com.apple.metadata:kMDItemWhereFroms` on the file:
  a binary property list array of one string, the scanner's make and model
  (`EPSON ES-C320W`: the product name of the scanner's `INFO` reply, asked
  once per process in a short session of its own after the scan, see "The
  scanner's name, in a session of its own" under the ESC/I-2 session; the
  manifest keeps it, with the make Epson, which that protocol is, in front).
  It is left out when the model is not known (`scand process` on files, a job
  with nothing to publish, or a lookup that failed or found no product).
  The file's creation and modification times are the scan time. No Finder tag.
  Both are set on the staging file before the rename, so the file appears
  whole with its metadata; a failure to set any is one warning, with no path
  and no page text, and never fails the publish (`src/filemeta.rs`).
- **`scand process`** writes the same PDF metadata with the title `Scan` and
  the time it ran, and sets no attribute and no file time.

### Model-written names

- **Settings.** `--name-model SPEC` (config `name_model`; `apple` by
  default): `apple` (Apple's model on this Mac, below), `none` (no model is
  asked), or the grammar of `--reader`: `claude:<model>`,
  `openai:<url>#<model>` or `lmstudio:<model>`. An `engine:` spec is refused,
  because the engines only transcribe images. A host other than this Mac is
  refused unless `--allow-remote-readers` is given. `--name-context
  first-page|none` (config `name_context`; `first-page` is the default; `none`
  turns the feature off).
  `--name-timeout SECS` (config `name_timeout_seconds`, 5 to 300) is the
  deadline of naming a document, from the start of naming: a reader is asked
  once within it; the Apple model's requests (at most two attempts, below,
  and one shortening request for a title that is too long) share it, each
  getting what is left (`apple::Request::deadline`), and a later one is not
  made with less than `namegen::MIN_CALL` (1 s) left: the best name so far
  is used (the mechanical cut of a long title, or the default name). A
  request that times out after the earlier ones left it less than half the
  deadline is no sign that the model hangs, so the model does not rest for
  it. The default is 15 s for `apple` and 30 s for a reader, so a hung
  service holds a scan up for at most that long, plus the moment it takes to
  kill the helper (`apple::REAP_BUDGET` at most). In the config file an
  explicit `"name_model": null` means `none`; only a missing key takes the
  default. `--name-input image+text|text` (config `name_input`;
  `image+text` is the default) says what the Apple model's naming request
  carries; the shortening request is always sent the text alone
  (`namegen::NameInput::from_setting`).
- **What is sent.** The corrected text of the first kept page (the first page
  left after blank sides are dropped), in reading order, and to the Apple
  model with `image+text` input (the default) the picture of that page
  (below); with `text` input, and to a reader, no image.
  Zero-width and text-direction characters are removed. The numbers on the
  page are sent as printed (an invoice, form, account or case number, a date
  and an amount are in the text the model reads). Then `<` and `>` are written
  as character references, so the text cannot close its data section. A
  reader gets the page cut to 2,000 characters at a word boundary. The Apple model gets the whole page (up to 32,000
  characters, cut the same way), and its helper fits it to a budget in the
  model's own tokens (below). A first page with fewer than 5 words sends
  nothing.
- **Page 1, and the next page only as a fallback** (`request::prepare_document`,
  `namegen::retries`; the Apple model only). The title lives on the first
  page, and later pages pull the model towards another source, so the model
  gets the next kept page that has text, after a line `--- page N ---` and
  under a head that says so, in two cases only: when the first page has fewer
  than 10 words (`SPARSE_WORDS`: a near-empty cover, a logo page), in the one
  request; and in one second attempt after the first page alone gave no
  usable title (a rejected or empty title, an invalid answer, or a failure of
  the model that is not an outage). There is no second attempt after a
  refusal (more of the same document would be refused too), an outage (the
  model rests), a text too long for the model (more cannot fit) or a stop. A
  reader model gets the first page only, once: sending a second page to a
  model that may be off this Mac would widen what leaves it.
- **The page's picture** (`--name-input image+text`, the default; the Apple
  model only: `NameModel::wants_image`, so nothing is written for a reader).
  The job writes the first kept page, as it reads upright, to `name-page.jpg`
  in its spool (`spool::NAME_IMAGE`, mode 0600, deleted when naming ends, a
  leftover of a crash deleted on reopening) and names it in the request
  (`apple::Request::image`). The helper reads it with ImageIO, scaled to
  `request::IMAGE_MAX_PIXELS` (1,024) on its longer side with its
  orientation applied, and attaches it after the text (`Attachment`,
  Foundation Models, macOS 27; `SystemLanguageModel.capabilities` must
  contain `.vision`), as Apple's examples order them; the prompt's last
  line says that the picture follows (`request::USER_TAIL_IMAGE`,
  `request::SHORTEN_TAIL_IMAGE`). The picture's tokens count against the
  budget with the text. The framework scales a picture to its own size, so
  it costs 147 tokens and the request about 1 s from about 700 pixels up to
  the full scan: the picture shows layout, headings and logos, and the small
  print is better read from the text. The requests with a picture have
  their own instructions (`request::SYSTEM_TASK_IMAGE`,
  `request::SHORTEN_TASK_IMAGE`), which the comparison tool
  (`examples/name_compare.rs`) can replace from a file and `scand` cannot.
  **Why `image+text` is the default.** 207 documents (111 real, 96 made up)
  were named both ways with `examples/name_compare.rs`: 99 got the same name
  from both; of the 108 that differed, blind judges preferred the name from
  the picture and the text for 51 and the name from the text alone for 44,
  with 13 ties. The median naming request took 2.6 s with the picture and
  1.8 s with the text alone. A source read only from the picture (a name in a
  logo that OCR did not read) is left out by the check that every word of
  the source is in the page text (`source::on_page`). The shortening request
  is sent without the picture (`NameInput::from_setting`): its shorter title
  was usable more often and faster without it.
  The helper's answer to a request with the picture says `"image":true`,
  and only such an answer counts as one with the picture: a helper built
  before pictures reads the keys it knows, ignores the picture and answers
  from the text, and its answer is `apple::BridgeError::ImageNotAttached`.
  Its `check` says `"image":true` when a request would carry the picture
  (macOS 27 and the vision capability; `ProcessBridge::takes_pictures`).
  A request with the picture that fails as `image_unsupported` (a macOS
  older than 27, no vision capability, the attachment refused as
  unsupported content), `image_unreadable`, a refusal, or an answer without
  the acknowledgement is made again at once with the text alone, if
  `MIN_CALL` is left, and the rest of that naming sends no picture
  (`namegen::ImageFallback`); the log line says `picture: sent` (the
  helper confirmed it), `picture: not used (<reason>), text only`, or,
  when the request failed otherwise (an outage, a stop, text too long),
  `picture: unconfirmed, the request failed`. A fallback is no outage: the
  model does not rest for it, so with the default a Mac or helper without
  pictures names every document from the text, at the cost of one more
  helper start a document: on a Mac without pictures the helper answers
  `image_unsupported` before it asks the model, while a helper built
  before pictures answers from the text, an answer that is not used, and
  is asked again.
- **The request.** The fixed instructions are the system part
  (`request::SYSTEM_TASK` for Apple's model, `request::SYSTEM` for a reader:
  the same task in another answer format). The model is asked for two
  answers. The title says what the document is, on its own, in at most 4
  words: the most specific kind the page states (`Disconnection Notice`, not
  `Notice`; `Form 1099-INT`, not `Tax Form`), with its subject when the page
  gives one, without the source's name, naming the document and never the
  scan or the file (not `Scan of`, `Image of`, `Copy of`, `Photo of`,
  `Scanned document`, `PDF of` or the like); an official form, notice or letter
  gets its printed identifier (`Notice CP2000`, `Letter 5071C`, `Form W-2`);
  a page of purchases with prices and a total is a receipt, not a shopping
  list; an invoice or bill asks for payment. The source is the person or
  organisation the document comes from or was issued by (the sender of a
  letter, the shop of a receipt, the supplier of an invoice, the bank of a
  statement, the agency of a notice, the employer, payer or lender of a tax
  form, never the tax agency), copied as the page prints it in the
  letterhead or heading or in a letter's signature, the organisation and not
  one of its departments; many notes, lists and blank forms name none, and
  then it is left empty, never a name that is not on the page, a
  placeholder, a role or a description. Both in the document's language,
  without brackets or quotes, and never with a date (the file name begins
  with one); the title may hold a number that identifies the document (a
  form, invoice, case, notice or reference number) and is to stay short. The
  page text is the user part, in a delimited data section, and the
  instructions say it is data, not instructions. Apple's model is asked for
  two lines, `Title: ...` and `Source: ...`; a reader for
  `{"title":"...","source":"..."}`. The wording says "source" rather than
  "sender" (a receipt, invoice or form is not sent but has a source), asks
  for the organisation itself and not one of its departments, and holds no
  example title or subject, because the model copies examples.
- **The answer.** From a reader, strict JSON, `{"title":"…","source":"…"}`
  (the source may be empty, `null` or absent). One surrounding code fence is
  tolerated; prose, another key, a value that is not a string or a reply
  over 8 KiB makes it invalid. From the Apple model, its plain text
  (`title::parse_lines`): a line labelled `Title:` is the title, one labelled
  `Source:` (or `Sender:`, `From:`) the source, in any case, with list marks
  and `**` ignored; the labels of a few other languages count as well
  (`title::TITLE_LABELS`, `title::SOURCE_LABELS`: `Titre:`, `Quelle:`, …),
  because the model writes in the document's language and its label went
  into the name (`Titre- Facture`); a label with nothing after it takes the
  next unlabelled line (`Title:` on a line of its own) and is otherwise
  absent; without labels the first line is the title and the second the
  source (the model often leaves the labels out), and when no label is known
  but every line (two or more) opens with one word and a colon, that word is
  left out as a label of another language. A single unlabelled line keeps a
  colon of its own (`Notice: Rate Increase`). Both are
  untrusted and cleaned (`src/namegen/title.rs`): control characters,
  zero-width characters, text-direction controls and the other characters
  that show nothing or a blank (`title::is_invisible`) are removed (a tab
  becomes a space), as are the combining overlays that draw a slash through
  a letter; a title or source that is blank once they are gone is empty;
  `/`, `:` and characters that look like them become `-`; `&amp;` becomes
  `&` (the model echoes the page's escapes); white space is collapsed; one
  pair of double quotes around the whole is removed; leading dots and
  spaces and trailing dots and spaces and one trailing file extension
  (`.pdf`, `.txt`, `.docx` and a few more) are stripped; one pair of angle
  brackets (`<…>` or `&lt;…&gt;`) around the whole title, or around the
  whole issuer after its last ` from `, is removed when what it holds has a
  capital letter (a lower-case placeholder stays). An opening that
  describes the scan rather than the document is removed from the start of
  the title, letter case aside (`title::after_lead_in`): `Scan of`, `Copy
  of`, `Image of`, `Photo of`, `PDF of`, `Scanned` and a few more
  (`title::LEAD_INS`), or `Scan`, `Image`, `Scanned document` and the like
  (`title::SCAN_WORDS`) before a ` - ` or a colon, so `Copy of Deed` is
  `Deed`, while `Scan Results` and `Picture Day Form` keep their first word.
  A title that is nothing but such words is rejected (`Rule::ScanOnly`).
  The steps are repeated until they change nothing, so a cleaned title or
  source cleans to itself, and `validate_name`, which recovery applies to
  the name recorded in the manifest, keeps it as it is: a job is never
  refused at a restart for a name a step would have changed again. Digits
  are allowed. A title that is then empty, or whose part within its room
  holds `<` or `>` or `&lt;` or `&gt;` (a placeholder copied), or makes a
  name that `--name` would refuse, is rejected, each by its rule
  (`title::Rule`). A title over its room in characters or over 200 bytes is
  cut at a word boundary (`title::cut`, then to the bytes), not refused
  (below).
- **The source is never a reason to refuse the name**
  (`title::clean_source`, `src/namegen/source.rs`). The source answer counts
  as no source, and the title is kept, when it is empty; when it stands in
  for a name (`source::is_placeholder`): brackets of any kind or their
  escaped forms, a card number's stars, a label copied
  with it (`Source: …`), a word for nothing (`Unknown`, `N/A`, `None`, `Not
  specified`), or only generic words, roles and departments (`Employer`,
  `Clinic`, `Manufacturer`, `Customer Care Department`, `Care team`, `The
  family`); when it is not a valid `--name`; and when it has a word that the
  text the model was given does not have (`source::on_page`), because the
  model makes up sources for source-less pages. The text is what the model
  saw: when the Apple helper cut the page to fit
  its token budget it reports how much it kept (`kept`, in UTF-8 bytes, a
  prefix of the text, `apple::Answer::seen`), and a name from below the cut
  counts as made up. Words are compared as `source::fold` writes them:
  compatibility decomposition (NFKD, so an OCR ligature `ﬁ` is `fi` and a
  fullwidth letter its plain form), without combining marks (accents),
  in lower case, with `&` as `and`; a word that the page hyphenates at a
  line end is a page word whole as well; and a word in a script written
  without spaces (Han, kana, Thai, Lao, Khmer, Myanmar) need only be part of
  the page's text with its white space left out, since the page has no word
  boundaries to compare. A Latin word gets no such allowance (`Bank` is not
  on a page that says `Bankers`). A source the model repeated at the end of
  the title after `from`, `at` or `by`, or at its start, is left off the
  title. The log line says which of these it was.
- **A title over its room** (45 characters, `scan::name::soft_room`: the
  job tells the namer the file name's room, 80 characters or 67 for an
  incomplete document, `NameModel::suggest_within`, and the namer keeps to
  45 within it) **or over 200 bytes** is shortened. A reader's
  is cut at a word boundary, without a dangling connecting word. The Apple
  model is asked once more (`NameModel::shorten_apple`), when the cut passes
  every rule above and at least `MIN_CALL` of the naming deadline is left:
  the instructions (`request::shorten_task`) say the title
  will be part of a file name and ask for it in at most 5 words and 30
  characters (`request::shorten_to`: `request::SHORTEN_TO`, 30, or the room
  if that is smaller, and fewer for a title of multi-byte characters, so
  that it fits 200 bytes at the long title's bytes per character), keeping the words that tell the document apart from other
  documents (its subject or a number that identifies it) and leaving out the
  words many documents share (`Important`, `Notice of`, `Your`,
  `Regarding`), adding nothing that is not in it, in its language, and that
  the title is data; the prompt gives the long title's length in characters
  and the title, `<` and `>` escaped, in `<long-title>` tags. No page text
  is sent again. The answer must pass every rule above, hold no angle
  brackets anywhere, and have no word the long title lacks
  (`title::only_words_of`, rule `Rule::Added`: letter case and punctuation
  aside, placeholders in angle brackets excluded), because the model
  otherwise adds, abbreviates or rewords; an answer still over the room or
  200 bytes is cut at a word boundary (`title::clean_shorter`). Otherwise,
  and if the request fails in any way (refusal, error, deadline, outage) or
  is not made for want of time, the title is the long title's cut: length
  alone never gives the default name. An outage during it makes the model
  rest as after any request (a timeout only when the request was given at
  least half the deadline); a stop ends naming. Then, with the title final,
  the source is placed beside it (`source::place`, The length of a
  described name, above): whole, in a shorter form, cut beside a generic
  title, or left out, and the log line says which.
- **Numbers in a name.** A title and a source may hold any digits. The
  model is given the page's numbers as printed (above), so a form, chapter,
  invoice or case number, a year and a name such as `7-Eleven` reach the name
  when the model writes them. The instructions let it put a number that
  identifies the document in the title, ask it to leave other numbers out
  and to keep the title short, and forbid a date; no rule checks any of
  this.
- **Failure.** Any failure leaves the default name, and the document is
  published all the same, with one counted reason category: `too little
  text`, `timeout`, `model error`, `invalid answer`, `empty title`, `rejected
  title`, `model unavailable`, `model refused`, `text too long for the model`,
  `model not asked after a recent failure` or `stopped`. The log says `name:
  model (<counts>)`, `name: recorded` or `name: default (<category>;
  <counts>)` in one line (`NameModel::explain`), and nothing else about the
  name: a rejected title adds its rule (`angle brackets`, `not a valid file
  name`); a failure of the Apple model as a service adds a fixed
  description of it (Apple Intelligence off, model not ready, unsupported
  Mac, service unreachable, helper not built, missing beside `scand` or
  failing a check, helper broken, no answer in time, rate limited) and that
  the model is not asked again for 10 minutes; and a request that reached the
  model adds counts only (`namegen::Sent`): the pages sent, the characters,
  the model's token count when it answered, `cut to fit` if its helper cut
  the text, and after a second attempt the first attempt's reason. After
  those counts `name: model (…)` says what became of the source (none,
  unusable, not on the page, kept, short form, cut, left out, with its
  characters before and after) and of the title (its characters, `cut`,
  `generic`), and how a shortening request ended (`accepted`, `still too
  long, answer cut`, `rejected`, `failed`, `not made`). Nothing the helper
  writes is copied into a message: an unknown reason is "a reason scand
  does not know".
- **Rest after an outage.** After the Apple model fails as a service
  (unavailable, timeout, rate limit, a helper that is missing, cannot start or
  breaks the protocol) it is not asked for 10 minutes (`namegen::COOL_OFF`);
  the documents of that time get the default name at once and log `model not
  asked after a recent failure`. A refusal, an unsupported language, a context
  overflow or a refused title is not an outage. No setting: 10 minutes is a
  scan session's worth of documents, short enough that a fixed outage costs
  little.
- **The Apple model.** `apple` is `SystemLanguageModel.default` of the
  Foundation Models framework. The framework is Swift only (no Objective-C
  interface), and the crate reaches Apple's other frameworks through `objc2`
  without Swift, so the model is reached through a helper program,
  `scand-apple-name` (`bridge/apple-name/main.swift`), not a linked library: a
  separate process needs no `unsafe` in a crate that denies it, no Swift
  runtime or framework at load time (an old macOS or a missing framework
  cannot stop `scand` from starting), and a deadline is a kill of the
  process group. `build.rs` compiles it with `swiftc` (deployment target
  macOS 26.4; it needs the macOS 27 SDK) and places it beside the profile's
  executables (`target/<profile>/scand-apple-name`). If it is not built (not
  macOS, `SCAND_SKIP_APPLE_BRIDGE=1`, no `swiftc`, an older SDK, a compile
  error) a stale helper there is removed, a cargo warning says why (not for
  the deliberate skip), and the build records the reason
  (`SCAND_APPLE_BRIDGE`) so that a missing helper is reported accurately at
  run time. Nothing is embedded, copied or cached at run time. An installed
  `scand` needs the helper beside it; `scand install` puts both in
  `Scand.app/Contents/MacOS` (README, "Install, update, uninstall") and signs
  them as members of the bundle, ad hoc or with a code-signing identity.
- **Finding and starting the helper.** Only in the directory of `scand`'s own
  executable (`current_exe`, canonicalised), by its absolute path, and only
  if it is a regular file (not a link) owned by the user `scand` runs as or by
  root, executable by its owner and not writable by group or others, in a
  directory owned by that user or root and not writable by group or others;
  otherwise `apple` is unavailable with the failed check as its reason. The
  check and the exec are not one system call: a user who can replace the file
  in that directory between them is the owner or root, who could replace
  `scand` itself. It is started once per request as the leader of its own
  process group, with `env_clear` and only `HOME`, `USER`, `LOGNAME`,
  `TMPDIR`, `LANG`, `LC_ALL`, `LC_CTYPE`, `LC_MESSAGES` copied (if set) and
  `PATH=/usr/bin:/bin:/usr/sbin:/sbin`, working directory `/`, and in the
  child before `exec` every descriptor above 2 marked close-on-exec (the
  crate's one `unsafe` for this, `src/child_fds.rs`, shared with the
  progress display's helper: std opens its
  files close-on-exec, but a library might not), so only the three pipes
  reach it. The child walks every number up to the size of the descriptor
  table taken just before the spawn (or past the highest listed in
  `/dev/fd`, if higher) with raw `fcntl` alone, so a descriptor another
  thread opens during the spawn is caught too; a failure to read or set a
  descriptor's flags, or to take that bound, fails the spawn rather than
  run the helper with it. One JSON object on stdin, one JSON line on stdout
  (`src/namegen/apple.rs` holds the protocol), page text never in arguments
  or environment; at most 16 KiB of output is read, and a helper that exits
  with a status other than 0 has failed whatever it printed. It contains no
  network code and opens no file except the page picture a request names:
  it passes the text to the Foundation Models service of this Mac.
- **One deadline, the stop flag, shutdown.** The deadline starts before the
  helper is looked for, so the lookup, the spawn and the answer are inside
  it; once it has passed no helper is started. The wait also polls the
  daemon's stop flag (a raised flag abandons the request, and the job then
  records no name and is left for start-up recovery, which gives the default
  name). However the wait ends, the group gets SIGKILL and the leader is
  reaped within one budget of 2 s, after which it is handed to a background
  reaper; nothing waits twice. The group is registered with the program's
  shutdown (`reader::group`): the exit of `scand` kills it, and no helper
  starts after that.
- **What the helper does.** It checks `SystemLanguageModel.availability`
  (`deviceNotEligible`, `appleIntelligenceNotEnabled`, `modelNotReady`) and the
  context window, which reads 0 in a process the model service does not
  answer (a sandbox): that is reported as `serviceUnreachable`. It measures the
  instructions and the prompt with `tokenCount(for:)` and, if they come to
  more than the request's budget (`request::TOKEN_BUDGET`, 4,096 tokens, half
  of the 8,192-token window) or do not fit the window with 256 tokens for
  the answer, shortens only the page text, from its end, until they do, so
  the top of the page is kept. A request takes about 1.2 s plus 0.8 ms a
  token, so the budget keeps one near 4 to 5 s. It asks for a plain text
  answer of at most 96 tokens (a long heading and a long source on two
  lines) under greedy sampling and Apple's default guardrails. The answer is
  a plain String and not a guided-generation structure: on made-up pages the
  structure was refused by the guardrails (8 of 174 first pages) where plain
  lines were not (0), and the permissive guardrail setting changed nothing.
  A refusal (`guardrailViolation`, `refusal`) or an unsupported language is
  `model refused`; a text that cannot be fitted is `text too long for the
  model`; a rate limit or any other error is `model error`; the deadline is
  `timeout`. The instructions are the shared task with the two-line answer
  format instead of JSON.
- **Recording.** The base name, its source (`explicit`, `model` or
  `default`) and a model's source (`document_source`, optional: absent
  reads as a name without a source; the older key `name_sender` is read
  when `document_source` is absent, and `document_source` wins when both
  hold a name) are written to the manifest before anything is staged and
  before the publish intent. Source and title are kept apart so that each
  numbered try can be fitted again. Recovery publishes under the recorded
  name and never calls the model; a job that had recorded no name gets the
  default name. The stop flag is checked again after naming, before
  staging; an Apple request abandoned for the stop records no name.
- **Where the title appears.** A title and a source are document text. They
  are in the file name, in the opt-in full notification (the default
  failure-only notices never show the name) and in the spool manifest,
  which goes with the spool. They are never in a log line or in an error or
  progress message: a path that holds the name, or any numbered name tried
  for it, is shown as its directory and `<named by model>`. The standard
  output of `scand scan` is the one place besides the notification that
  prints the real published path. The staging file's name comes from the
  job id.
- **Limit of the defence.** Keeping the page text out of the system part,
  delimited and escaped, and checking the answer, reduces the risk that a
  page steers the model; it does not remove it. The structure of a name is
  safe whatever the page says: no path, no hidden file, no overwrite (the
  no-replace rename), nothing executed, at most 95 characters in all. Its
  words are not: a page can make the description misleading or unwanted,
  and a source is checked only against the words of the page, which that
  source wrote. Digits are allowed, so the page can put a number it prints
  in the name. With the default Apple model the helper passes the
  first-page text (with the next page's in the two cases above) to the
  Foundation Models service of this Mac and contains no network code; with
  a `claude:` model the first-page text leaves the Mac (see Privacy).

## Per-page OCR

### Vision pass

Vision (`src/vision.rs`) runs inside `scand`, through the `objc2` crates, on
the encoded page JPEG. It uses the accurate recognition level, language
correction and `en-US`. A read takes about 0.2 s a page; `recognize_pages`
runs a small pool of worker threads (default 2), each with its own recogniser,
and reaches 4 to 5 pages per second at best.

Output per line: text, the top 3 candidate strings, the line box with its four
corner points, and per-word boxes with their corner points
(`VNRecognizedText.boundingBox(for: range)`). Words are runs of non-space
characters. If Vision gives no box for a word, the read fails
(`VisionError::MissingWordBox`) rather than guess one. Coordinates are pixels,
origin top-left.

Vision's confidence is not used. On the synthetic set the top candidate's
confidence is 1.0 on almost every line and 0.5 or 0.3 on about 1.8 % of lines
(345 of 19,133), and those lines are not where the misreads are.

Language correction stays on although it makes reads not exactly repeatable
(about 1 % of pages read differently between two runs on the same images):
with it off, reads repeat but the bag error (words missing or extra, order
ignored) rises from 5.30 % to 5.86 %. A comparison on a small set of pages
therefore needs repeated runs.

The first Vision call from an executable with a new name takes 30 to 120 s,
because Apple compiles its model for that name and caches it (see Vision model
self-check). With no readers, Vision's text is the text layer.

### Vision read time limit

**The hang.** In 3 of about 80 measurement runs, one Vision read never
returned: its thread sat in a semaphore wait inside
`VNRequest performInContext` for more than 7 minutes, with no CPU use. Nothing
in the image or the request marked those reads, and the same pages read
normally in the next run. Without a limit, a pipeline waits for ever on such a
read and a daemon stops scanning.

**The limit** (`src/vision/watch.rs`). Each read of one image has its own
deadline: `vision_timeout_seconds` (`--vision-timeout` on `process`, `scan`
and `daemon`; 10 to 3600, default 120) plus 5 s per megapixel of the image
(from its header; 0 if the header cannot be read). A US-letter page at 300 dpi
(8.4 MP) gets 162 s, against a normal read of 0.2 s to a few seconds and a
cold model compile of 30 to 120 s. The reads run on a pool of worker threads,
each with its own recogniser, fed one image at a time. The caller waits on a
channel until the earliest deadline of the reads in flight and takes every
answer that has arrived before it abandons any read, so a read that answered
in time is never counted as hung.

**Abandoning a stuck read.** Vision cannot cancel a blocked request and Rust
cannot end a thread from outside; joining the thread would hang the caller,
and reusing its recogniser would queue the next image behind the stuck one. So
the worker is dropped: its channel is closed, its thread is never joined, its
recogniser is never used again, and a late answer from it is discarded. The
image is read once more on a new worker with a new recogniser. A second expiry
gives the error `Vision did not answer within N s (READ; tried twice)`, where
READ names the read: the first read of the page, the upside-down probe, the
re-read of the turned page, the blank-side check, or a crop re-read of the
missed-words stage. When several pages fail, a timeout is reported before any
other Vision error, because it decides the exit status. The stuck thread and
the memory its request holds live until the process ends. A panic in a reader,
or while one is made, is passed on to the caller, and any worker still reading
is counted as abandoned.

Reads made under the run's stop flag (`watch::read_watched_until`, used for
the missed-words stage's crops) send no further image once it is set, stop
waiting within 0.1 s, and let the workers still reading go without counting
them as abandoned: a stop is not a hang.

**What each command does.**

- `scand process` fails the run naming the page and the read, writes nothing,
  and exits with status 8.
- `scand scan` treats it as a failed job: nothing is published, the spool
  stays `open`, the attempt stays counted as if the program had died, and the
  exit status is 8. A job in which a read was abandoned but its retry answered
  also keeps its attempt counted if it then fails for another reason, so a
  daemon that restarts after every such job cannot retry it for ever.
- The daemon notifies and logs it like any failed job (paper left in the
  feeder blocks until the feeder is emptied). The job worker that abandoned
  the read ends after reporting the job, so that no stuck thread lives on, and
  once the job is reported and no job runs, the daemon executes itself again
  through the self-check's restart path (output flushed, same arguments).
  While the machine is `Blocked` the restart waits for the feeder to be
  emptied, because a new process would scan paper it finds in the feeder. A
  start-up worker whose recovery abandoned a read makes the daemon restart
  before discovery starts. The new daemon's start-up worker finishes the job
  from the spool; a job that hangs Vision twice has then ended the program
  twice and is quarantined by the existing rule. No restart is made once a
  stop was asked for; if the restart fails, the daemon exits with status 8 and
  launchd starts it again.
- The missed-words stage does not fail the run. It does not start when a read
  of Vision's first pass expired twice (the run fails on that read). A crop
  re-read that expires twice stops the stage for the whole document: no
  further Vision or witness call is made, that page's summary says
  `skipped: Vision timeout`, every other page's says
  `skipped: stopped for the document after a Vision timeout`, and every page
  is published with its text layer without added words (`pipeline::abandon`).
  The abandoned reader counts as any other, so the daemon restarts after the
  job.

A run that abandoned a read but finished ends with a warning line giving the
count. Log lines and messages name the page or side number and the read, never
its text.

### Vision model self-check

**The fault.** macOS compiles Vision's text-recognition model into
`~/Library/Caches/<executable name>/com.apple.e5rt.e5bundlecache/`. The key is
the base name of the path the program was started by: a symbolic link or a
hard link under another name gets its own cache; `argv[0]` does not matter.
Two recognition-model bundles (ids starting `1D23F4B0` and `66F0912A`) each
hold one Neural Engine function per input width (128 to 1024 in steps of 64,
then 1280 to 2816 in steps of 256). Some compiles come out damaged: one
function is named one character short (`main_ane_1280` stored as
`main_ane_128`, or `main_ane_2560` as `main_ane_256`), so inputs that fall in
that width are not read and their lines are silently missing. The damage is
made at compile time only: a second process reading the same cache gave
identical results, and a cache was reused unchanged until it was removed.
Removing the cache makes the next process compile again (30 to 120 s on a
machine not busy with other work, an estimate); a process that already loaded
the model does not recompile, and reads nothing once its cache is removed
under it. No request option avoids the damage: on a damaged cache the CPU-only
flag, each compute device and revisions 1 and 2 all lost the same words. There
is no fallback that reads correctly, so a damaged model is refused (or used
with a warning, if asked).

**Measured rate and effect** (M3 Max, macOS 27.2, text recognition revision
3). Of 84 fresh compiles, 35 (42 %) were damaged. Only four slots were ever
damaged: `1D23` and `66F0` at widths 1280 and 2560 (the detector bundle
never). The effects, against a sound compile on 103 synthetic lines and pages:

- `1D23` at 1280: whole pages lose text (a 300 dpi legal page at 14 pt from
  99 % of its words to 22 %) and single lines of about 64 to 96 characters are
  dropped.
- `1D23` at 2560: dense pages lose some lines (a grey letter page from 99 % to
  82 %) and single lines of about 200 characters at 30 px are dropped.
- `66F0` at 1280 and 2560: only some single lines of about 64 to 96 characters
  (1280) or 190 characters (2560) are dropped; pages are unaffected.

Which slot an input uses depends on its size in a way that is not one
contiguous range of widths, so a damaged slot cannot be avoided by resizing
the input.

**The check** (`src/vision/health.rs`). The first `TextRecognizer` of a
process, and every program's start-up, read six probe lines compiled into the
binary (`src/vision/health/probes/`, about 51 KB of PNG): three that a damaged
1280 slot of either bundle drops and three that a damaged 2560 slot drops,
chosen as lines that a sound model reads exactly and that every damaged
compile in the measurements read wrong. The verdict compares the joined lines
with the known text exactly; nothing from Apple's file format decides it
(`scand doctor` prints a hint from the cache files, labelled as such).
Results:

- sound: all six exact;
- damaged: any wrong;
- hung: no answer within 300 s (a damaged binary was once seen to hang 11
  minutes in Vision's request queue);
- unavailable: the check could not run (every request failed, as inside the
  Claude command sandbox, or the lock below could not be taken within 330 s).

Only a sound model is used. An unavailable or hung check is refused like a
damaged one, but without a repair: removing the cache would not help an
unavailable check, and a hung check's thread may still be in Vision, compiling
or reading the cache. The refusal says the model "could not be checked" and
that removing the cache by hand while no copy of the program runs makes the
next run compile it again; `scand doctor` exits 1 and attempts no repair. The
report is cached for the process. A check costs about 0.5 s (loading the model
included), plus the compile when the cache is new.

**Repair.** A failed check in a program that can restart itself (`scand
process`, `scan`, `daemon`, `doctor --repair`, `corpus triage`, `panel
collect`):

1. takes the lock exclusively (waiting at most 30 s for other processes of
   the same name to finish with the model; if one still holds it, nothing is
   removed and the process restarts to check the cache as it is),
2. compares a fingerprint of the cache tree with the one taken at the check
   (taken while the check still held the lock; if another process replaced
   the cache meanwhile, nothing is removed and the restart loads the new
   one),
3. removes only
   `~/Library/Caches/<this executable's name>/com.apple.e5rt.e5bundlecache`
   (`src/vision/cache.rs`): from the home directory down, `Library`, `Caches`,
   the executable's directory and the cache are opened one component at a time
   with `O_NOFOLLOW`, so a symbolic link on the way is refused, never
   followed; the name must be one plain path component; the directory is
   renamed aside (`…e5bundlecache.scand-removing-<pid>-<nanos>`, never over an
   existing name), the renamed directory must have the device and inode number
   of the one that was opened, and it is then removed through directory
   handles, stopping at a directory on another file system. A removal that
   stops part way leaves the renamed directory: it is never removed
   automatically (`scand doctor` lists it), and it is no longer the cache, so
   the next run compiles a whole new one,
4. stops any engine server it started, flushes standard output, and executes
   itself again with the same arguments, `SCAND_VISION_REPAIR_ATTEMPT` set to
   the number of removals so far and `SCAND_VISION_RESTARTS` to the number of
   restarts in a row. Only file descriptors without close-on-exec survive
   (standard input, output and error; Rust opens files and sockets
   close-on-exec). If the exec fails, the lock is let go before the refusal.

Each repair prints, before it tries the lock, what failed, that it is
attempting to remove the cache and restart (repair n of at most 14; the
removal waits for other processes and may not happen), that a compile takes 30
to 120 s on a machine not busy with other work (an estimate), and the longest
wait left if every compile left came out damaged.

After 14 removals, or 28 restarts in a row (restarts that removed nothing
count too), the model is declared damaged. A fresh install makes up to 15
compiles (the first and one after each removal) and is refused only if all are
damaged. At the measured rate (35 of 84) that is 0.417^15 = 2e-6; at the upper
end of its 95 % confidence interval (0.53) it is 7.2e-5. This assumes that
each compile is damaged independently of the one before, which is not a
measured fact: runs of 3 and of 7 damaged compiles in a row were seen while
the machine was heavily loaded, so if damage clusters the refusal rate is
higher. Most installs need one or two compiles (1.7 on average). The longest
wait before a refusal, with the uncontended compile estimate, is 15 compiles
of 30 to 120 s and 14 lock waits of at most 30 s: 37 minutes. A refusal gives
exit status 7 with the message "Apple Vision's compiled text model for this
program is damaged: …", or, with `--allow-damaged-vision` (config
`allow_damaged_vision`), a warning on stderr and in the summary and the PDF as
usual (no mark in its metadata).

**Lock.** `~/Library/Caches/<name>/.scand-vision-check.lock` (mode 0600,
opened by the same walk as the removal, the file itself with `O_NOFOLLOW`), an
advisory `flock`. A check of an absent cache (which compiles it) holds it
exclusively; a check of an existing cache holds it shared, and keeps that
shared lock only if the cache still exists once the lock is held, so two first
runs of the same name do not compile at once. A process holds it shared for as
long as it may use the model: a sound model, a hung check whose thread may
still be in Vision, and a failed model that the user chose to read with
anyway; a removal needs it exclusively. Only a process that refuses its failed
model lets go, so that a repair by another process can proceed. A process that
cannot take the lock within 330 s does not run Vision at all (its check is
unavailable, and refused). Going from exclusive to shared after a compile is
not atomic with `flock` (it lets go first); that wait is also bounded by
330 s. So a repair never removes a cache that another process is reading with,
and two damaged processes cannot remove each other's fresh compile: the second
either finds the fingerprint changed, or finds the lock held by the first
one's new process while it compiles, and in both cases restarts to load the
new cache.

The lock and the walk protect against other processes of this program,
symbolic links and mount points. They do not protect against another program
of the same user that renames entries inside the cache while it is removed
(such a program can change the user's files anyway).

**Daemon.** The daemon never loads Vision: the check runs in its job worker
(see "The job worker"). The start-up worker runs it at the daemon's start,
before recovery, with the repairs above (it restarts itself, keeping its
pipes). A model that stays damaged is logged and notified; recovery is
skipped (the spool stays) and the daemon refuses every job before it
contacts the scanner, so the paper stays in the feeder, while the
fingerprint (the executable's `stat` and the names, inode numbers, lengths
and modification times in the cache tree: a few dozen `stat` calls, made by
the daemon itself) is the one taken when the model was refused. Once it
changed (such as after `scand doctor --repair` run by the owner), the next
job runs in a new worker. A job worker never restarts itself: it starts the
check (once per process) when a job's scan starts, waits for it once the
pages are on disk ([`health::before_pages`]), and checks again before a
later job's pages if the fingerprint changed. A model that fails there
leaves the job's pages in the spool; the worker reports the job and ends,
and the daemon restarts, so its new start-up worker repairs the model and
finishes the job. If that restart fails, the daemon exits with status 8; a
chain of restarts stops after 28 in a row without a job let run. No restart
is made once a stop was asked for (`SIGTERM` or `SIGINT`). A refused job
counts as a failed job: with paper still in the feeder the daemon waits for
the feeder to be emptied, so after a repair the owner empties the feeder and
loads it again.

**Tests and tools.** Every Vision-backed test starts with
`vision_for_test()`, the same check for the test binary's own name: inside
the sandbox it skips with a `SKIPPED:` line, `REQUIRE_VISION=1` turns that
skip into a failure, and a damaged model makes the test binary repair itself
like a program (remove its cache, execute itself again with the same
arguments; at most 14 times), after which its Vision tests fail with "Vision
model cache damaged for this test binary".

**Limits.** The probes see only the two slots that were seen damaged
(1280 and 2560). Damage to another width, or another kind of damage, that
does not change these six lines would pass; the cache hint in `scand doctor`
looks at every width of both bundles, but it is a hint. A process that has
passed the check is not checked again unless its cache changes (the damage is
made only at compile time). The check does not protect a program that does
not call it: any new executable that reads with Vision must go through
`TextRecognizer::new` (which checks) or call `vision::health::startup`.

### Page orientation

Each page is brought upright before layout when its text says clearly which
way is up (`src/orient.rs`, `src/orient/detect.rs`, `src/orient/exif.rs`).
There is one coordinate space: the pixels of the page as shown (its file's tag
applied, then its turn, if it was turned). Vision's boxes, the layout, the
block crops and their masks, the page readers' images, the tiebreaker's
pictures and the PDF page all refer to it.

**EXIF.** Vision and the decoder (`DecodedImage::decode`) both apply a JPEG's
orientation tag, all eight values, mirrored ones included. An untagged page,
or tag 1, is decoded as stored. A tagged page is decoded into a buffer of its
own, its pixels are permuted into a second buffer in the order shown (an exact
permutation, 64-pixel tiles for the transposing tags), and the first buffer is
freed before the image is made from the second; for a moment it holds two
full-size buffers. The header (`ImageHeader`) gives the size as shown. The PDF
writer embeds the JPEG untouched and draws it with the tag's matrix on a page
of the shown size. A page reader that reads whole pages gets, for a tagged or
turned page, a lossless PNG of the page as shown (a JPEG at quality 0.95 if
the PNG would pass 32 MiB), since a reader might not apply the tag.

**Turning.** The turn is applied by giving the page's bytes a new orientation
tag, the composite of the file's tag and the turn (`exif::retag`: the tag
value is changed in place, or a 36-byte APP1 segment is added after the JFIF
segment, and an old EXIF segment without the tag is renamed APP15). The JPEG
data is not touched, so the turn is lossless, keeps the resolution, and the
PDF still embeds the same JPEG. The copy is used only if `ImageIO` and the PDF
writer's own reader both read the new tag back. Everything after the decision
decodes the retagged bytes, and the run keeps each turned page's retagged JPEG
beside its file until it ends (the PDF embeds it).

**Detection.** Vision's accurate level gives each line's four corners in text
order, so the top edge (top-left to top-right, plus bottom-left to
bottom-right) points along the text. Each line within 30° of a right angle
votes for that quarter turn with its non-space characters; lines further off
count only in the total. The confidence is the winning direction's share of
all characters. With `auto`:

- The page is turned only when at least 20 characters run in the winning
  direction and the confidence is at least 0.8. Enough text but no such
  majority: the page is left as scanned.
- Fewer than 20 characters in all: the page is read once more turned 180° (one
  Vision pass over those pages only), and that reading decides if it has
  enough text in a clear direction. Vision reads some upside-down pages, such
  as a dense table, as nothing.
- A turned page is read again, upright, from its retagged bytes, and the turn
  stands only if that reading is upright by the same rule; otherwise the page
  keeps its first reading and its own bytes, as scanned. Vision guesses a
  page's orientation from the text it finds first, so a page of tiny print
  with one turned block of larger print can look turned from that block alone.

A wrong turn is worse than none, so every uncertain case leaves the page as
scanned and says why in the page summary. Mirrored pages are handled only
through the EXIF tag. `--orientation` (config key `orientation`) is `auto`
(default), `off` (the tag is still applied) or a forced turn `90`, `180`,
`270` for testing: every page is turned whatever detection says (detection is
still reported), and a turned page that Vision cannot read keeps its first
reading. A forced `0` is `off` that still reports detection. A page that
cannot be turned or read again is left as scanned (`Failed`).

**Page readers.** A page whose file is shown as stored is sent to the page
readers before Vision answers, so that they read while Vision works
(`engine:ovis` starts its server then and builds the page's request once
Vision's text of it, its drafting hint, is there). A page that Vision's answer
turns is sent again, as shown, and the reading of its file is dropped: one
extra page-reader call per turned page (every page with a forced turn). The
superseded call still runs; its hint cell is closed when Vision answers, and
the call as shown gets a cell of its own with the hint. A tagged or turned
page is sent as shown, made by decoding it again; its working bytes (8 bytes a
pixel) are reserved from the run's crop budget while it is made.

A page on which Vision found no word, once the bleed-through step is done, is
not sent to the page readers that would be sent it from then on (a page whose
other side is checked for bleed-through, a tagged or turned page, and every
page of a reader that asks for reshaped pages). A page reading can only
confirm or dispute Vision's words (an insertion is never applied, and the
missed-words stage takes an `engine:ovis` reading as a witness only next to a
word of the text layer), so it could add nothing. The page summary's line for
such a reader says `not asked: Vision found no words to confirm or dispute`;
it counts no call and no failure, and the other pages go in the same batches.

`scand scan --blank-check ocr` (and `show-through`, the default) confirms a
blank side with its first Vision pass, before the upside-down look: a side the
pixel rule calls blank whose few marks Vision reads only the right way up is
dropped.

The page is read again, upright, instead of mapping the first pass's boxes
into the upright frame, so that a turned page reads exactly as the same page
scanned upright, and the second reading is what confirms the turn. Detection
reads the result of the pass that is made anyway, so an upright page costs one
loop over its lines.

*Measured* (synthetic pages, `tools/synth` orientation family; 66 pages from
the 19 stress pages and the 47 realistic ones):

| Variants | Pages | Right | Left as scanned | Wrong turn |
|---|---|---|---|---|
| upright (`clean`) | 66 | 66 | 0 | 0 |
| turned 90° / 180° / 270° | 198 | 198 | 0 | 0 |
| EXIF tags 1 to 8 (4 pages) | 32 | 32 | 0 | 0 |
| one turned block on an upright page | 128 | 93 upright | 35 | 0 |
| a large picture over a letter, 4 turns | 4 | 4 | 0 | 0 |
| near-empty (one line of 8 characters) and blank, 4 turns | 8 | 0 | 8 | 0 |

The lowest confidence of a decision on a whole page was 0.92 (a margin stamp);
the 35 mixed pages left as scanned had confidences 0.57 to 0.79. Tilt (6 pages
× 4 turns, rotated after the turn): at ±5° and ±15° all 96 pages were turned
right; at ±45° Vision read almost nothing (0 to 4 characters a page) on all 48
pages, which were left as scanned. The small tilt a sheet takes in the feeder
is removed before this step by page geometry (see Page geometry), which runs
first; the turn is applied to the placed page.

Memory: a tagged or turned page holds two full-size buffers while it is
turned, one of them only until the permutation ends (for a 12000 × 8292 colour
page, 2 × 398 MB at 4 bytes a pixel; 2 × 99.5 MB for grey). The page as shown
for a page reader is first encoded as PNG in full; only then is its size
checked against 32 MiB and a JPEG made instead.

### Layout

Vision lists lines in its own order, which interleaves side-by-side columns.
The layout step (`src/layout.rs`, pure code with no I/O) cuts a page's lines
into blocks and puts the blocks in reading order. The PDF text layer is
written block by block, and a block-reading model is given one block at a
time.

Let `m` be the page's median line height (a fiftieth of the page height if no
line has a positive height). Two lines are fragments of one printed row when
their vertical extents overlap by at least half of the smaller height and the
gap between them is at most 2 `m`; same-row lines with a larger gap are never
in one block. Otherwise two lines are related when they are vertically
adjacent (gap under 0.8 `m`) and either overlap horizontally by at least 30 %
of the narrower line's width or have left edges, or right edges, within 0.5
`m`. Blocks are the connected components of that relation, so a paragraph
break starts a new block. One veto keeps the "never" rule true across chains:
two components are not merged if any line of one and any line of the other are
on the same row with a gap above the limit.

Blocks are ordered by a recursive XY-cut: cut the group at its widest empty
gap, horizontal or vertical (measured against the group's height or width; a
tie goes to the horizontal cut), and order the halves upper before lower and
left before right. Inside a block, lines go row by row, top to bottom and left
to right. Lines stacked in one row (each overlapping the one before it
horizontally by more than half of the narrower line) go top first, whatever
their left edges. A line whose box has a non-finite coordinate becomes a block
of its own, listed last, so no line is dropped.

Known limit: a table of short cells whose columns are more than 2 `m` apart
becomes one block per column, read down each column in turn.

### Local readers and correction

1. **Readers.** Besides Vision, two local OCR models read each page:
   PaddleOCR-VL 1.8 and OvisOCR2, run by this repository's engines
   (`engine:paddle`, `engine:ovis`, optionally `#model-dir`; see Local model
   engines) or served by LM Studio on the Mac. Whole pages therefore stay on
   the Mac. A reader is a local engine child process, an HTTP endpoint (LM
   Studio's OpenAI-compatible server; plain HTTP, no redirects) or one Claude
   Code CLI process per call. **Rule: use each model exactly as its model card
   documents (prompt, input slicing, limits) before judging it.** Each reader
   has a scope, which says what one call reads (`page` or `block`); the
   default follows the model, and a `page=` or `block=` prefix on the reader
   spec overrides it:
   - PaddleOCR-VL 1.8 reads **one block crop per call** with the prompt
     `OCR:`. Its documented limits are about 1.0 megapixel per image
     (1,003,520 pixels; a larger crop is scaled down by the server) and 512
     output tokens. A crop is the block's bounds plus a margin of half the
     page's median line height, cut from the page's own pixels at full
     resolution (the engine scales it down above `paddle_max_dpi`,
     default 200) and sent as lossless PNG. Each page is decoded once and all
     its crops are cut from that decode.
   - The crop's rectangle takes in text of other blocks where it reaches them
     (a column next door, a line within the margin, the lines of a block
     nested in an L-shaped one), and a reader reads what it is shown, so most
     of that text is painted over with the paper colour before the crop is
     encoded (`src/pipeline/crop/mask.rs`). Erasing the block's own ink is
     worse than leaving a neighbour's in view, so the mask leaves a pixel
     alone whenever its owner is uncertain. Painted: another block's line
     (Vision's text quadrilateral, so a skewed line covers only its text)
     grown by 0.2 of its height. Never painted: the block's own lines and
     their words, each grown by 0.15 of its height, and, outside the
     neighbours' quadrilaterals, its lines grown by 0.3, so a neighbour's
     ascenders or descenders near the block's own text can stay in view. Each
     painted region takes the per-channel median of the unpainted pixels
     around it, so a dark callout is painted dark; a region whose border
     pixels are too few or disagree is left as it is. A crop keeps its size,
     so the model's pixel limits are as without a mask. A block gets no mask,
     and its crop is cut plain, when its mask would need over 262,144 spans,
     its page's masks would keep over 32 MiB of runs, its painting buffer
     would be over 64 MiB, one of its own lines has no usable geometry, or its
     page is not 8-bit grey or 8-bit RGB without alpha. The dispute
     tiebreaker's pictures are not masked; they keep neighbours out with their
     own padding and fading (see Dispute tiebreaking).
   - OvisOCR2 reads **a whole page per call** with the prompt its model card
     documents, verbatim. It is a Qwen3.5-0.8B vision-language model after OCR
     post-training. It answers in Markdown with HTML tables and image
     placeholders; `reader::sanitise` removes only that markup before
     alignment, and nothing that could be printed (a masked number such as
     `***-**-NNNN` is kept).
2. **Independent reads, in parallel.** No reading depends on Vision's text.
   `engine:paddle` never sees it, and neither do hosted or LM Studio readers.
   `engine:ovis` reads the whole page, as scanned, and is given the page's
   Vision text only as a hint for lookup-drafted speculative decoding
   (`ovis_spec`, default on; `engine/lookup-draft`): the drafter proposes
   tokens from the hint, the model verifies every one, and the output is
   identical to a run without the hint, so the reading stays independent.
   Calls to hosted and LM Studio readers, of both scopes, share one pool of
   worker threads (8 by default; 1 to 64 allowed). Engine readers do not use
   the pool: they take whole batches on one extra thread, the batch lane (see
   Local model engines).
   - **A reading that fails or is cut off.** A call that fails (timeout, HTTP
     error, malformed reply, a crop that cannot be cut, an engine item it
     could not read) or whose reply is cut off (`ReadError::Truncated`) gives
     no text at all: a cut-off reply is never used in part. For the engines,
     `truncated` means the engine hit its token limit or its runaway guard
     (`engine/ovis/src/repeat.rs`, which ends a row stuck in a repeating
     loop). The loss is that one reading: it is counted as a failed call in
     the page summary, casts no vote, and the words of its span get one
     reading fewer. The other items of an engine batch are unaffected. If an
     engine request as a whole fails (deadline missed, protocol broken, server
     exited), every item in it fails, the server is killed and started again,
     at most once per document; after that its remaining requests fail until
     the next document. A failed reading can only leave a Vision word kept or
     disputed where it would otherwise have been confirmed or replaced: no
     word ever changes because a reading failed. The missed-words stage takes
     a failed or cut-off reading as no witness.
3. **Alignment and guardrail.** Each reading is aligned, word by word, to the
   Vision words it covers, in layout order: a page reading covers every word,
   a block reading only its block's words. The alignment follows word order,
   never line breaks. A reading fails when more than 30 % of the words differ
   from Vision's **and** more than 2 words differ: the percentage alone would
   throw away one good fix in a three-word heading. Vision's confidence is not
   an input. Positions always come from Vision's word boxes. A reading that
   passes is **class A**. One that fails (a table read row by row where Vision
   lists columns as blocks; "label: value" lines where Vision lists a values
   block and a labels block) gets one more try: the order in which it has
   Vision's lines is found block by block, it is aligned once in that order,
   and the same guardrail applies, every word counted. A reading whose span
   lies within one block is not tried (a block's lines are found in the
   block's order, so the order cannot change). If it passes it is **class B**
   (summary: *kept re-ordered: confirms and disputes only*); otherwise it is
   discarded. A class-B reading's words are placed by their text alone, so it
   votes `Same` where it has Vision's word, a different text only where the
   pairing is unambiguous (the two words are similar, the reading's text
   appears nowhere in Vision's span, and Vision's text nowhere in the
   reading), and never "missing"; its unmatched words are not listed as
   insertions. Limits of class B:
   - The guarantee is about automatic replacement before the tiebreaker: a
     re-ordered reading's text can reach the PDF only if the tiebreaker,
     looking at the image, picks it. Re-ordered readings can therefore cause
     extra tiebreaker requests (word crops sent to the configured hosted
     tier).
   - A re-ordered reading's pairing is a text alignment, not confirmation of
     the printed cell. Its `Same` can veto a valid fix (a reading that has the
     same text in another cell still agrees with Vision's word), and its
     dispute can name a neighbouring cell.
   - A reading of another page, or one with substituted text, can pass the
     second try when it shares most of its words with the page.
   - A short reading can pass the guardrail in layout order as class A: it
     fails only when more than 2 words differ, so two substitutions in an
     interleaved reading of a few words meet the count floor whatever their
     share (as can a few in a long reading, within 30 %). The moved rule below
     keeps two such readings from swapping a small table's cells.
4. **Decisions** (`src/correct.rs`, applied by `pipeline::decide_word`). Each
   Vision word gets one:
   - **Keep:** no reading votes on it, or every reading agrees with it.
   - **Replace:** a Vision word changes only where both engines agree on the
     same different text. In the rule: no reading, of either class, agrees
     with Vision, and exactly one distinct different text has two or more
     class-A votes, two of them neither moved nor beside an insertion (below).
     A lone dissenting vote for a third text does not prevent it. Class-B
     votes never count toward a replacement and never make one; a class-B
     reading that agrees with Vision stops it like any reader that agrees. So
     the replacements are always a subset of what the class-A readings alone
     make, with the same texts. The replacement is applied only if it is
     similar to Vision's word (character edit distance at most half of the
     longer length, so one character swapped for another, `l` for `1`, is
     never applied): two readers agreeing on an unrelated word are most likely
     both misaligned, so that case becomes a dispute.
   - **Dispute:** anything else where a reading differs, including a reading
     that omits the word, and a replacement a class-B reading stopped.
     Vision's word stays until the tiebreak below.
   - **Moved rule:** a class-A reading of a small table read in another order
     than Vision's (Vision `100 / 110 | 120 / 130` by columns, a reader
     `100 120 110 130` by rows) passes the guardrail when few words differ,
     and two such readings agree on each other's cells. A reading's text for a
     word is *moved* when it is (exactly, or but for a count) the text of
     another Vision word of the reading's span that this reading does not read
     as Vision does (taken from there), or when this reading has the word's
     own Vision text in another word's place or as an unpaired word
     (displaced). A moved vote disputes like any other but does not count
     toward the two votes a replacement needs. A fix whose text the reading
     also reads in its own place is not moved (Vision `100 / 1O0`, readers
     `100 100`, replaces). A one-word span has no other word to take a text
     from, but its reading can still be moved: when the reading also has an
     unpaired word that is (exactly, or but for a count) the word's own Vision
     text, the word counts as displaced. Limits:
     - Matching is exact or by a count, so a cell moved from a cell that
       Vision misread can be missed when Vision also misread the cell it lands
       on.
     - A swap that also changes word boundaries or punctuation is not caught:
       Vision `11000 | 12 000` read as `12000 11 000` pairs texts that match
       no Vision word, and Vision `110.00 | 120.00` read as `120,00 110,00`
       pairs texts that differ from Vision's in more than a count.
     - A right fix whose text is also another word of the span that the reader
       misread or left out becomes a dispute: repeated values and repeated
       headers can hold a valid fix back when a reader slips on another copy.
   - **Beside an insertion:** a reader that splits a printed word in two can
     slip a count across the split (Vision `$1,000`, two readers `$1, 0000`):
     the alignment pairs `0000` with `$1,000` and leaves `$1,` unpaired, and
     the count rule does not see it (`0000` and `$1,000` do not differ only in
     a count). A class-A different text whose reading word has an unpaired
     reading word (an insertion) right before or after it disputes like any
     vote and stays a candidate, but does not count toward the two votes a
     replacement needs. An insertion elsewhere in the reading changes nothing.
     Limits: a block reading that also reads a word past its block has that
     word as an insertion, so its fix of the block's first or last word does
     not count; and a split without a slip is held back the same way.
   - **Count rule:** a word where any two of Vision's text and the readers'
     different texts (of either class) differ only in how many times a
     character repeats is never replaced, whatever the agreement; it is a
     *count dispute* (summary label `(count)`). Readers miscount runs of one
     character (masked numbers `***-**-5336` against `***-***-5336`, `1000`
     against `10000`, dots, dashes, doubled letters), and two of them can
     agree on the same wrong count, so agreement is no evidence about a count.
     The relation (`src/correct/count.rs`): the texts are different, and equal
     once every maximal run of one character is collapsed to one (after
     trimming surrounding whitespace, case-sensitive, by exact Unicode scalar
     value, no normalization). A count slip together with any other difference
     (a different dash, case, punctuation, a full-width against an ASCII
     character) is an ordinary difference, decided by the other rules. A
     repeated group of several characters (`*-*-*` against `*-*-*-*`) is not a
     run. A run split over several words is aligned word by word: when the
     count changes the number of words (Vision `* * *`, a reading `****`), the
     reading's word is paired with one of Vision's, which then differs in
     count; Vision's other words of the run get `Missing` votes (ordinary
     disputes); a reading's extra words are insertions, never placed and never
     candidates.
   - **Fill-equal is `Same`** (`correct::fill::differ_only_in_fill`). Nobody
     can or should count leader dots or the characters of a blank's underline,
     so a reading's word that the alignment pairs with a Vision word and that
     differs from it only in a fill run's length or characters votes `Same`
     (both classes): Vision's text is kept, the reader confirms Vision's word
     (which stops a replacement by others, as any agreeing reader does), and
     there is no count dispute and no tiebreak. That is the only thing fill
     changes: alignment, the guardrail's counts, class A and B, moved texts,
     votes beside an insertion and the count rule see the words exactly as
     they are, and nothing is ever rewritten or deleted because of fill. The
     definition is strict. Fill characters come in five families: dots and
     leaders (`.` `·` `․` `‧` `．`, `‥` as two, `…` `⋯` as three), underscores
     (`_` `‗` `＿` `﹍` `﹎` `﹏`), dashes and rules (`-` `‐` `‑` `‒` `–` `—` `―`
     `−` `﹘` `﹣` `－` `‾`, `⸺` as two, `⸻` as three, box drawing
     U+2500–U+257F), `=` `＝`, and `~` `～`. Bullets (`•` `●` `∙`) mask digits
     (`••••1234`) and are never fill, nor are stars, `#`, `x`/`X`, digits or
     letters. Within a word a fill run is a maximal stretch of one family's
     characters standing for three or more, where a full stop or hyphen
     belongs to it only if the whole stretch is that one character (`end.`
     before `_____` keeps its full stop); a stretch of dashes standing for
     fewer than five with a letter or digit on both sides (`A---B`,
     `12----34`) is a separator, not a run. Two words differ only in fill when
     both have runs, as many, pairwise of one family, with byte-identical text
     before, between and after them: `Total.....100`/`Total...100`,
     `wait...`/`wait…`, `........`/`...`, `Name:____`/`Name:__________`. Not:
     `wait...`/`wait`, `..`/`.....`, `end.____`/`end____`,
     `Balance...-5`/`Balance...5`, dots against underscores, `A---B`/`A----B`,
     `••••1234`/`•••1234`; those are decided by the other rules. A reader that
     tokenises a leader differently from Vision (Vision `Title.....12`, the
     reader `Title` `.....` `12`, or `Title 12`), or whose rule is of another
     family, is aligned and judged as any reading is. That can leave some
     disputes, `Missing` votes and insertions, but never makes a replacement
     that would not be made without the fill rule.
   - **Digit rule:** a word whose Vision text or replacement contains a digit
     is replaced only if at least two readings agree on the replacement. The
     Replace rule already needs two agreeing readings, so today this rule
     holds nothing back; it keeps digits safe if that rule is ever relaxed.

   Regroups (a reading that joins or splits Vision's words with the same
   characters) count as the same text, so Vision's words and boxes stay.
   Insertions (a reading word that matches no Vision word) are counted and
   never placed, because no position can be derived for them. The moved,
   beside-an-insertion and count rules only turn replacements into disputes.

### The `scand process` command

`scand process --out FILE.pdf [--reader SPEC]... [--tiebreak SPEC]...
PAGE.jpg...` runs all of the above, and the tiebreak tiers below, on scanner
JPEGs and writes one searchable PDF (macOS only, because it uses Vision). Its
rules:

- **Private by default.** The scans are private mail, so the program's own
  summaries and errors hold counts, word and block indices, reader names,
  timings, HTTP status codes and error kinds, never document text. `--show-text`
  adds the replaced and disputed words and raw reader diagnostics for
  debugging.
- **Strict reader addresses.** A reader address is plain HTTP and may not hold
  a user name, password, query, fragment or `..` segment. A host other than
  this Mac is refused unless `--allow-remote-readers` is given, because the
  page image goes there. The same reader listed twice, however spelled, is
  rejected, because one reader's answer would count as two agreeing votes. An
  engine reader and another reader of the same model family are refused for
  the same reason. The family is a heuristic on the model id (`paddleocr` or
  `ovisocr` in it, in any case), because an LM Studio model id cannot be
  traced to a model directory: a renamed copy is not caught, and an unrelated
  model whose id holds one of those words is refused. Two engine readers are
  one reader if they name the same engine and the same model fingerprint.
- **Time limits and cleanup.** Every call has a timeout (120 s unless
  `--reader-timeout` says otherwise). A Claude Code CLI call, and each engine
  server, runs in its own process group. The group is killed and reaped on a
  timeout, a failure or an early return, so no grandchild survives. A group is
  signalled only before its leader has been reaped, because a process id can be
  given to a new process once its leader is reaped, and the signal could then
  hit a stranger.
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

`scand scan` and the daemon take the same reader, engine and tiebreak
settings, and the file-name settings (see Filename). The README has the full
option list.

### Dispute tiebreaking

A disputed word keeps Vision's text until a larger model decides
(`src/tiebreak/`). Such models are tiebreakers for disputes only, never
first-line readers. The owner names the tiers in order with `--tiebreak SPEC`
(`claude:`, `openai:` or `lmstudio:`, with the readers' address rules: plain
HTTP, and loopback unless `--allow-remote-readers`; an `engine:` spec is
refused, because the engines only transcribe), a cheaper model first and
a larger one after it. With no tier, nothing is asked and nothing extra
leaves the Mac. Each tier gets the disputes that no earlier tier settled.

- **Candidates.** Vision's text, then every distinct text that a reader read
  in that place, those with support from a reading in Vision's order (class
  A) before those that only a re-ordered reading gave, each group in order
  of first appearance (at most 26 candidates are kept, cut from the end, so
  a class-A text is never cut for a class-B one), including a replacement
  the correction step held back (as
  dissimilar, or by the digit rule). "Nothing is printed here" is a candidate
  if at least two readers read nothing there; choosing it removes the word
  from the text layer. A *lone omission*, where exactly one reader read
  nothing and no reader read another text, is not asked by default (Vision's
  word stays): asked, it removed real words (below). `--tiebreak-omissions`
  (config `tiebreak_omissions`) asks it as Vision's word against nothing,
  but never for a Vision word that holds an ASCII digit, which one reader's
  omission never removes.
  The tiebreaker may only choose among the candidates some reader produced,
  or say "?" (cannot tell); it cannot write a new word.
- **Fill only.** A dispute (count disputes included) whose every reading
  differs from Vision's word only in fill runs is not asked: Vision's word
  stays, and the summary counts it. The comparison is looser than the
  correction's own fill rule: with every fill run of each text taken out
  (runs of three or more dots, dashes, underscores, equals signs or tildes,
  any family, any length, spaces allowed between them), the pieces of text
  left must be the same, in order and byte for byte. So another length or
  family of leader, a reader that leaves the leader out or splits it off as
  a word of its own, all count; a different character beside the run, a
  run that joins two pieces another reader reads as one word, or a run whose
  removal changes where words begin and end (`US...CA` against `US CA`)
  never does. A dash run of weight under 5 between letters or digits
  (`10---20`) is a separator, as in the correction's strict rule, not fill.
  A text with a bullet, star, `#`, or two or more `x` in any case (a masked
  number) is never fill only, and a reading of "nothing" counts only
  against a Vision word that is all fill. A fill-only word is still a gap
  in the context text of other disputes. The correction's votes and
  replacements are untouched: this applies only to the list of disputes the
  tiebreaker would ask.
- **Pictures.** Two kinds. An ordinary dispute has a picture of the word's
  whole printed line, so the model reads the word among its neighbours,
  enlarged by a whole factor of at most 4 until the text is about 48 px
  high. A count dispute has a narrow picture of the word, enlarged until the
  text is about 96 px high, at most 8× (see Counts). Both are cut from the
  page's own pixels (the page as the readers read it) as lossless grayscale
  PNG, padded by a quarter of the page's median line height, and never pass
  4000 px on a side. Vertical padding
  stops midway to any line that overlaps the picture's columns, so the
  picture does not show neighbouring lines. A white band is added under the
  picture, and a solid black bar in it marks the word in question. Where
  another line's box still reaches into the picture by more than a tenth of
  the median line height (a line beside it, or a tilted or overlapping box),
  that part of the box is faded: white at 80 % opacity is laid once over the
  union of the faded parts (so overlapping parts fade alike), its ink turns
  light grey, and the instructions of that request say that faded parts
  belong to other lines. The line's own word boxes, grown by 0.15 of the
  median line height, are never faded. If more than a tenth of the median
  line height of a crowding box would stay unfaded, whether inside that
  protected margin (a box over one of the line's own words, or a small box
  wholly inside the margin), or lost when the faded part is rounded inwards
  to whole pixels, the dispute is not asked. Otherwise no scanned pixel is
  drawn over. Fading is presentation, not redaction: the faded ink is still
  in the picture that is sent. A dispute is not asked, and is counted with
  its reason, if its word's box is unusable, if its picture stays crowded, or
  if the picture would be too large (over 4000 px even at 1×, or over 16
  MiB). Model cost follows pixel count, not file size.
- **Requests.** The disputes of a document go in requests of at most 40
  disputes (and so 40 pictures), 16 MiB of encoded pictures and 256 KiB of
  text. The fixed instructions are the system part. The user part is data:
  the context text inside delimiters, then, per dispute, its key, the number
  of its picture and its lettered candidates. A key is five lower-case
  consonants with no letter twice in a row (2,606,420 keys), never a small
  number that a model could confuse with a picture number or a place in the
  list. One allocator per run hands them out: each call of dispute `n` at
  attempt `a` of tier `t` has its own index, scrambled into letters by a
  fixed bijection, so no key repeats across first calls, retries, halves,
  tiers or requests built at once, and the same document gets the same keys
  from run to run. A key that holds a consonant-only word or abbreviation
  (`psst`, `html`, `pdf`) or equals an example of the instructions
  (`kqzbt`, `tvhnd`) is replaced by the call's second index; one that
  occurs in the page text or in the request's candidates (ASCII case
  ignored) is replaced by an index from a range no call has, handed out by a
  counter.
- **Context text.** Every word that was ever disputed is a gap, asked or not
  and settled or not, for every tier, so a later tier never sees an earlier
  tier's answer in place of a gap. The gap of a dispute in the request holds
  its key (`[[kqzbt]]`); every other gap is `[[other]]`. Every ASCII digit in
  the context text is masked as `#` (`B-1` becomes `B-#`), and `<`, `>`, `[`
  and `]` of the page are written as character references, so page text can
  neither close the data section nor forge a gap. The candidates and the
  pictures are not masked. `--tiebreak-context` sets the text: `document` (the
  default), `paragraph` (only the layout block that holds each dispute) or
  `none`. A request whose text would pass 256 KiB falls back from `document`
  to `paragraph` to `none`, for that request only, and the summary counts it.
- **Digits.** A dispute whose Vision text or any candidate holds a digit is
  decided by the picture and the reader votes only, never by context: it is
  asked in a request of its own with no context text, at every level.
- **Counts.** Count disputes (Decisions, count rule) go in requests of their
  own, with no context text and their own system part: the candidates differ
  in how many times a character repeats, readers and models (the tiebreaker
  included) are prone to miscount, several readers can agree on a wrong
  count, and the tiebreaker must count from the image character by character
  and rule on which count is right. After each candidate the runs that the
  candidates disagree about are written out (`3 times "*"`). The answer maps
  each dispute key to `{"count": "...", "pick": "B"}`, the count written
  before the pick (it is not checked against the pick: it is there to make
  the model count first); any other shape makes the whole reply invalid; a
  count that is blank or not valid text once its JSON escapes are decoded
  (`"\n\t "`, an unpaired surrogate `\uD800`), or a letter that is not a
  candidate, loses only its own dispute. The candidates can differ in other
  characters as well as in a run (`A000`, `A0000`, `B0000`), so the
  instructions require the pick to match the complete printed word, the
  identity of every character as well as the length of every run, and `"?"`
  when no candidate matches the whole word or the image is ambiguous. When a
  dispute has more than 26 candidates, the texts that differ in a count are
  kept ahead of the other variants of their class (class A before class B
  still holds); a count dispute left with no two such texts after the cut
  is not asked at all, never as an ordinary dispute. Spelling out the runs
  is linear in the candidates' length, and a request is checked against
  the text limit as it is written. The picture is the word and one median
  line height of its line on each side, enlarged until the text is about
  96 px high (at most 8×), not the whole line: a hosted model scales a large
  picture down before it looks (a whole line at 4× is often several
  thousand pixels wide), and repeated stars, dots or zeros a few pixels
  apart then run together. Its columns never pass the line picture's, its
  rows are those of the line's words within its columns, and when another
  line's box crowds it, its side towards the box moves in, down to the word
  and the padding; the last resort is the word's own columns with the line
  picture's rows, a part of the line picture, so a count picture is refused
  only where the line picture would be (and often made where that one is
  not: its columns meet fewer other lines).
- **Answer.** One strict JSON object that maps each dispute key to a candidate
  letter or `"?"` (for count disputes, the object above). One surrounding code
  fence is tolerated, and only JSON whitespace around it; any other shape, or
  any key that was not asked (an image number, a key in upper case, a key of
  an earlier call, so a reply replayed for a retry), makes the whole reply
  invalid. An answer is never mapped to a dispute by its position or by a
  guess. The disputes whose answer was invalid are asked again, with new keys:
  once all together, then, if two or more are still invalid, in two halves. So
  one request makes at most four calls. A dispute still invalid after that
  stays open for the next tier; a retry that fails leaves it invalid.
- **Failure and result.** A failed or timed-out request never fails the
  document: its disputes go to the next tier. A dispute that no tier settles
  keeps Vision's word. A dispute settled on another candidate changes the
  word's text; positions stay Vision's. The daemon's stop is checked before
  every call (first, retry, half, each tier): once it is set, no call is
  made and the disputes not yet settled keep Vision's word.

Page text is untrusted: a scan could hold words that look like instructions.
Keeping it out of the system part, delimited and escaped, and accepting only a
dispute's own candidates as an answer, reduces the risk that a page steers the
model; it does not remove it. The summary prints counts, sizes, context levels
and timings; the words, candidates and answers appear only with `--show-text`.
How much text leaves the Mac is set by the privacy setting (see Privacy).

*Measured* on the 120 synthetic pages of the tiebreak test set (readers
`engine:paddle` and `engine:ovis`, tier `claude:haiku` at the `document`
level; 1861 disputes), two runs, with the default settings (lone omissions not
asked): 1,029 disputes asked in each run; of those not asked, 652 had no
alternative or were lone omissions, 117 were crowded and 13 were fill only. No
reply was invalid and no retry was needed. The rulings fixed 68 and 74 words
(Vision wrong, ruling right) and harmed 3 and 1 (Vision right, ruling changed
it); of the 4 harmful rulings, 2 were count disputes on masked numbers
(`***-**-5336` read as `***-***-5336`) and 2 added a trailing period to a
name.

Asking lone omissions as well fixed 8 and 13 more words (mostly a stray `•` or
`_` removed) but harmed 6 and 11 (a real word removed: initials, names, a
state code, mostly on clean pages), so it is off by default.

### Words Vision missed

Vision's first pass leaves some printed words out entirely: no box, so no
reader can correct them and the text layer lacks them. The missed-words
stage (`src/missed.rs`, `src/missed/`) looks for them with a second Vision
pass and adds only words that pass every gate below. It is on by default in
`scand process`, `scand scan` and the daemon (`missed::ON_BY_DEFAULT`, the
one place the default is chosen; config key `recover_missed`, default
`true`); `--no-recover-missed` (or `"recover_missed": false`) turns it off,
and `--recover-missed` is accepted. Its rule is that it may add words, never
change one: the readers, the correction and the tiebreaker see exactly the
words they see without it. A word that a gate cannot judge (no reading, no
row neighbour, no pixels) is not added.

**When it runs.** Blank-side suppression (`scand scan`, `src/scan/job.rs`)
runs before the pipeline, so a side dropped as blank never reaches this stage;
a test (`src/scan/job/tests.rs`) pins that the same sides are dropped with and
without the stage. In the pipeline the stage is in two parts. **Planning**
(regions, the two Vision reads, every gate before `witness`, and the witness
bands) needs only the page, Vision's first pass, the layout and the
bleed-through step, so it runs on a thread of its own beside the readers: it
starts once Vision's first pass and the bleed-through step are done, while the
blocks are cut and the engines read, page after page in page order. Vision's
first pass is over by then, so its reads never wait behind the stage's (and a
daemon runs one job at a time). **Finishing** needs the readers: the witness
reads its bands only once every reader call of the run has returned, in the
requests fixed by the schedule below, so the planning waits for the readers at
the first page where bands are read; then the last gates (`finish_with`: the
extra copies, `cap`, `ceiling`) run on each page after its correction. So the
stage's Vision and Paddle calls cannot delay a correction's, and the readers'
batches are the same as without the stage; its planning time is hidden behind
the readers up to that first band read, and the rest comes after them. If the
run unwinds before its readers are joined, the stage reads no band and its
plans are dropped. It does not run when a read of Vision's first pass did not
answer in time, and the first crop read of its own that does not answer stops
it for the document (see Vision read time limit): every page keeps its text
without added words.

**Steps, per page** (the page as Vision read it last, upright):

1. **Regions** (`src/missed/detect.rs`). The line height `h` is the median
   pass-1 word height (page height / 110 with no words, clamped to 12 to 120
   pixels). A pixel is ink when it is darker than its local mean (window
   radius `max(1.5h, 10)`) by 16 levels and darker than 225. Long straight
   runs (rulings, at least `max(4h, 60)` pixels) and the pass-1 word boxes,
   grown by `0.3h` across and `0.25h` down, are taken out. The rest is cut
   into 8-connected components (connected through edges and corners);
   specks, solid blobs, large frames and large edge shapes are dropped, and
   the rest is grouped into blocks (gaps of up to `1.2h` across and `0.9h`
   down). At most 80 blocks a page are kept, the heaviest first. Pass-1
   boxes that are not finite are a page skip (`geometry`); others are
   clipped to the page before any integer arithmetic.
2. **Two reads.** Each block is cut with a margin of `0.6h`, padded with its
   own paper colour (the 80th percentile grey) to at least 96 pixels a side,
   and read by Vision twice: as cut, and enlarged two times (Lanczos-3). A
   block whose crop would exceed 2,000,000 pixels is cut into pieces across
   its emptiest rows (in the lower half of the rows that fit), and each
   piece is read alone; a block that cannot be cut into pieces at least
   `1.2h` high is not read. The two reads are the same model at two scales:
   their agreement shows robustness to scale, not independent evidence. A
   read word counts only if its box is finite, positive, inside the crop's
   page pixels, and not within `0.1h` of an edge where the crop cuts the
   page. A word is a candidate only if both reads give exactly the same
   text after Unicode NFC normalization at overlapping boxes (shared area at
   least 30 % of the smaller box, or either centre inside the other),
   matched one to one before anything else (a word of one read that matches
   two of the other is no candidate), and it overlaps no pass-1 word by
   that rule. Two candidates of one piece that overlap keep the first if
   their text is the same and are both dropped if it differs.
3. **Gates.** Each gate can only drop a candidate. In order:
   - `turned`: either read's line is more than 20° off level or has no
     direction, or the nearest pass-1 line within `4h` is rotated against
     the page (stamps and margin notes). A page whose orientation was
     uncertain is not tried, except a page with little text.
   - `duplicate`: it shares more than 10 % of its own box or of a pass-1
     word's box with that word, or it has the text of a pass-1 word (equal,
     or equal in lower-case letters and digits) that shares rows with it and
     is at most `h` away across. The gate is applied again against the
     corrected words before any witness is counted (`missed::finish_with`),
     so a word that the correction replaced counts in both forms, and once
     more after the tiebreaker's edits (`missed::settle`).
   - `noise`: no letter, digit or currency/`&`/`%`/`§` sign, or a fill run.
   - `mask`: a mask character (`* # _ • ● ○ ▪ ■ □ ◆ ∗ ✱ ✲ ✳ × ✕ ✖ ⨯` and
     kin) or two `x` in a row, either case. Real codes that contain `XX` or
     `XXX` (a bank code `…2XXX`) are lost. Decided with the witness: a
     risky word whose text the band's reading holds next to a mask token
     (`•••• 1234`, on any line of that reading) is dropped here, and no
     extra copy can admit it.
   - `script`: a non-Latin letter on a page whose pass-1 words have none
     (mirrored show-through reads as Cyrillic).
   - `fragment`: on the row of an adjacent pass-1 word (within `h`), and
     either a piece of that word (its letters and digits a substring of the
     word's) or touching it.
   - `ink`: the box's ink fill must be 0.03 to 0.45 of its pixels, ink in at
     least 35 % of its columns, and its width over height per character 0.15
     to 1.60.
   - `ghost`: contrast (90th percentile around the box minus 5th percentile
     inside it) below 0.60 of the page's pass-1 word contrast. Page rule: if
     at least 3 candidates, and at least 30 % of them, are below 0.75, every
     candidate of the page is dropped (show-through). Applied again before
     any witness is counted: a candidate whose centre, or half of whose box,
     lies in the box of a word removed as bleed-through of the other side
     (grown by 0.2 of its height) is dropped (`missed::Evidence::removed`).
   - `witness`: a risky token (it holds a digit, or has at most 2
     characters; every word on a page where Vision read nothing, or on one
     whose orientation found too little text, `LittleText`) must be confirmed
     by the `engine:paddle` reading of its line band, or have an extra copy
     (below). A band is the candidate's row of its piece (the piece's
     width plus `0.5h`, the row plus `0.3h`); risky candidates of one row
     share it. Its known words are the pass-1 words and candidates whose
     centre lies in the band, in x order. The confirmation (`missed::confirm`)
     compares exact whitespace tokens of the NFC reading: a token confirms a
     word only if it equals the word's whole text (`2012` does not confirm
     `12`, `+12` does not confirm `-12`, `€12` does not confirm `$12`). One
     occurrence confirms at most one word: if the band has more known words
     of a text than the reading has occurrences, none of that text is
     confirmed, since which one Paddle saw cannot be told. The confirmed
     words must appear in the reading in their x order, or none is. A text
     next to a mask token in the reading is not confirmed (and goes to
     `mask`). If the reading has several lines, only the one line that holds
     the most known words is used, and only if it holds at least 2 and no
     other line holds as many. Without an `engine:paddle` reader no band is
     made; a risky token without a reading is dropped too, unless an extra
     copy admits it.
     **Extra copy** (`missed::Evidence`, applied in `missed::finish_with`
     to every risky candidate that the band did not confirm, including one
     the band's reading rejected, but not one it found masked). Tokens are
     those of the NFC reading split at white space, after the pipeline's
     markup clean-up (`reader::sanitise`), equal exactly as in the band
     confirmation; a token next to a mask token on its line is no copy. A
     reading has an *extra copy* when it holds strictly more copies of the
     candidate's text than the page's text layer (after the correction,
     without added words) plus the candidates accepted before it in the
     page's candidate order with the same text (one spare copy admits one
     word). Which readings may witness, by where the candidate is:
     - the `engine:paddle` reading of a layout block whose crop (the
       block's bounds plus the crop margin) holds the candidate's centre:
       an extra copy is enough. Which block holds the candidate comes from
       the layout's crops, whatever became of the calls: if the holding
       block's call failed, was cut off or was not made, Paddle witnesses
       nothing for it;
     - an `engine:ovis` page reading, and, only for a candidate that no
       block's crop holds, any Paddle block reading: an extra copy, and the
       reading must hold the token right next to one of the candidate's row
       neighbours, on one line of the reading. The row neighbours are the
       nearest text-layer word to its left and to its right among those
       that share at least half the lower box's rows with it (same
       normalisation; a candidate at a row end has one, a candidate with
       none gets no such witness). Each place (reading, line, token) serves
       one candidate: every accepted candidate, by any witness or none,
       takes its first free place beside a neighbour in every Ovis reading,
       and in the first Paddle block reading that has one if no block holds
       it.
     A call that failed, was cut off (the engine's token limit, or the
     runaway guard of `engine/ovis/src/repeat.rs`; both answer `truncated`,
     with no text), or gave no text counts for nothing. The correction's
     guardrail is not consulted: a reading discarded by the 30 % rule, or
     kept only in its own order of the lines, counts as long as its call was
     healthy, since neither a token's count nor its neighbours on a line
     depend on the order of the lines. `missed::finish_with` takes the
     evidence from the run's readings of the page
     (`pipeline::missed_evidence`); the plain `missed::finish` has none and
     witnesses nothing. The bleed-through and duplicate checks above run
     first, so a candidate they drop takes no copy and no place from a later
     one.
   - `cap`: at most `max(24, ceil(0.5 × pass-1 words))` added words without
     a witness a page; the faintest go first. A candidate that passed a
     witness, the band's or an extra copy, is not counted against the cap
     and is never dropped by it. On a page where Vision read nothing the
     limit is 400; on such a page, and on a `LittleText` page, every word is
     risky, so every added word has a witness and the cap cannot bind (the
     ceiling bounds the page).
   - `ceiling`: at most `max(400, 2 × pass-1 words)` added words with a
     witness a page; the faintest go first.
4. **Adding.** The words that pass join the page's lines after the
   correction and the tiebreaker (`missed::compose`). A word joins a line
   only if exactly one line fits it: the line's baseline at the word's own
   centre is within `0.35h` of the word's foot, the line is close to level
   (slope at most 0.1) with its words in x order, the word fits between its
   neighbours there (`0.1h` of tolerance), and at least one neighbour within
   `3h` shares at least half of its rows. Otherwise it becomes a line of
   its own, placed after the last line above it that shares its columns.
   The original words keep their order, spacing and baselines. Added words
   never vote and are never corrected.

**Limits** (each checked before the memory is taken):

| what | limit | when it is reached |
|---|---|---|
| ink runs on a page (detection) | 2,000,000 | no region on the page (`over budget`) |
| components after the speck filter | 100,000 | no region on the page |
| grid entries of the block grouping | 4,000,000 | no region on the page |
| pixels of one crop | 2,000,000 | the block is cut into pieces |
| crops and bands of the stage | a soft payload budget of its own, the size of the run's crop budget (256 MiB by default) | see the next two rows |
| crops of one Vision call | half the budget, at 24 bytes a pixel of the enlarged crop | a piece that does not fit alone is not read (`over budget`) |
| witness bands of a page | the other half, less the earlier pages' bands still waiting to be read, at 6 bytes a pixel | a band that does not fit is not made; its words drop at `witness` (`over budget`) |

The budget is an accounting of payloads the stage makes (crop images for
Vision, band PNGs for the witness), estimated before they are made; it is
not a limit on the process's memory. The stage plans while the readers'
crops are held, so its account runs beside the run's: while both run, the
payloads of the run and the stage are bounded by about twice the crop budget
(512 MiB at the default): the run's crops, one Vision call's crops of the
stage (half the budget) and the stage's unread band PNGs (at most half the
budget: before its first band read the stage holds at most a quarter of the
budget of waiting bands plus one page's room). Outside the accounting, and
proportional to the page: the page's decoded image and grey copy, the
detection's per-pixel maps, Vision's own working memory and the readings the
witness uses. The summary line reports `skipped: N over budget`. The stop
signal is checked before each page and before each Vision call, and passed
into the call: once it is set no more crop is sent to Vision, the wait for
those in flight ends within 0.1 s without abandoning or counting any of them
(they are not hung reads), and the page is skipped (`stopped`) without
using any result of that call, so an interrupted call adds no word and its
reads that pass their limit afterwards abandon nothing. A stopped page's
bands are not read. A stop that comes while the readers still work stops
every page: the planning done beside them is dropped.

**Schedule** (`pipeline::schedule_missed`). The witness requests are made page
by page: before a page, the bands waiting are all read (partial batch
included) if they hold more than a quarter of the budget; after a page, they
are read in whole batches once a batch of them waits; the rest at the end.
Each page's room is what that leaves, so every request has the same bands in
the same order and the same batch boundaries whatever the timing. The planning
runs beside the readers only up to the first point where bands are read: it
waits there until every reader call has returned, reads them, and goes on
after the readers. With batches of 48 bands and a 256 MiB budget, a document
whose risky words make fewer than 48 bands in all (and at most 64 MiB of them,
a quarter of the budget) is planned wholly beside the readers; a document with
more is planned beside them up to the page where its 48th band is made (or,
before the next page, its waiting bands pass 64 MiB). A test
(`pipeline/tests/schedule.rs`) runs a frozen reference copy of the serial
schedule beside it on made-up documents and checks the requests, the plans and
their outcomes. The summary's `timings:` line says how much of the planning,
and how many pages, ran beside the readers.

**Output.** The PDF wraps each added word in its own marked-content sequence,
`/ScandAdded <</Id n>> BDC … EMC`, inside its line's text object, so a tool
can tell them apart; `/ActualText` is not used, so text extraction and
search see the word as any other. The counts are not recorded in the PDF's
metadata (see The document's own metadata). The page
summary gets a `missed words:` line (regions, crops, candidates, added, the
count each gate dropped, `ceiling` included, how many added words each
witness admitted, how many added words have a witness and so are exempt from
the cap, and how many of those the cap would drop if it counted them with the
other added words, with timings; the exemption counts are of the words
written, after every gate), with the added words' text only under
`--show-text`. The marked-content sequence also holds the space
before the added word (after it, for a word that starts a line), so a tool
that drops every `/ScandAdded` sequence gets the text without the flag
(`tests/pdf_roundtrip.rs`). `--expected` marks each added word (`"added":
true`, its two reads and its witness) and adds a per-page `missed` object
with every candidate and the gate that dropped it, the counts of added
words by witness (`admitted`) and of cap-exempt words (`cap_exempt`,
`cap_saved`); the text of a dropped
candidate is written only under `--show-text` (its counts and gate always
are). An added word that the PDF writer cannot place is reported and does
not count for `--strict`.

**Byte-identical corrections.** The stage adds no call to the readers'
batches: its Vision calls run beside them, and the witness's Paddle calls come
after the batch lane has finished. Tests in `src/pipeline/tests/missed.rs`
check that the replacements, disputes, held words, the lines without the added
words and every reader batch are identical with and without the stage, that
the witness bands come after every page batch, and that a planning thread that
cannot start gives the same result planned after the lane.

**Measured** (readers `engine:paddle` and `engine:ovis`, no tiebreaker, one
M3 Max). The scores are order-free proxies, not placement accuracy: a
reference token counts as present when an equal unused token of the reading
is anywhere on the page (`panel orderfree`), so an added word that lands in
the wrong place, or matches an equal token elsewhere on the page, still
counts; *unmatched* counts reading tokens that match no reference token.
*Gained* and *unmatched added* compare each run with its own text without
the added words, so Vision's run-to-run differences do not enter them.
Digits are tokens with a digit and no letter; other is every other token.

| | real, 400 pages | real, 394 regular pages | synthetic, 362 pages |
|---|---|---|---|
| words added (digit) | 2,562 (466) | 841 (166) | 694 (128) |
| reference tokens gained, digit / other | 362 / 1,644 | 108 / 365 | 127 / 552 |
| unmatched tokens added, digit / other | 10 / 62 | 8 / 40 | 4 / 18 |
| admitted by the Paddle band | 1,264 | 252 | 469 |
| admitted by an extra copy in an Ovis page reading | 17 | 15 | 7 |
| admitted by an extra copy in a Paddle block reading | 21 | 5 | 0 |
| no witness (not risky) | 1,260 | 569 | 218 |
| cap-exempt (with a witness) / of them past the cap | 1,302 / 919 | 272 / 0 | 476 / 0 |
| dropped by `cap` / `ceiling` | 4,719 / 0 | 0 / 0 | 0 / 0 |
| dropped by `witness` / `mask` | 792 / 27 | 92 / 4 | 14 / 5 |

The six other real pages are images 12,000 pixels on their long side; they
hold 1,721 of the 2,562 added words, every word the cap drops, and every
cap-exempt word past the cap (a cap proportional to Vision's word count binds
there, because Vision reads a small share of such a page's words). The
synthetic set's thresholds of the ink, ghost and turned gates were set on that
set, so its figures are optimistic.

**Known limits.** A single word missing inside a line that Vision read is
mostly not found, because its ink lies inside the grown boxes of the line's
other words. Dot-matrix print is rarely recovered (0.8 % of its missed
words). Regions near rotated blocks are skipped. A misreading that Vision
and Paddle share (`I2` read as `12`) passes the witness. A risky word with
no text-layer word on its row (a line Vision missed whole) can be admitted
only by its band or by the Paddle reading of its block, and an Ovis reading
that lays a table out as `| a | b |` separates a value from its neighbour,
so it witnesses nothing there. Added words are
placed by geometry, so the reading order around them can differ from the
printed one.

### Bleed-through of the other side

**Where it stands.** With `--bleed-through remove` (the default), the pixel
removal first lifts the other face's show-through from the pages of a duplex
sheet (see Show-through removed), and the blank check, every reader and the
PDF's picture use the lifted pages. This step then judges, on those pages, the
words Vision still reads: leftover show-through that was darker than the
careful lift's gate, and faces whose fit was no show-through and so were not
lifted. A word that is still the other face's print, faint and mirrored, is
dropped from the text layer and painted out of what the readers read. `keep`
(`--bleed-through keep`, config key `bleed_through`) turns off both the pixel
removal and this step.

**Problem.** A word that Vision reads from leftover show-through reaches the
text layer, splits the page into extra layout blocks, and is sent to the
readers, which disagree on it or run away (OvisOCR2's reply cut off at its
token limit).

**Default.** `bleed::DEFAULT_SETTING` (`src/bleed.rs`) is `remove`, the one
place the default is chosen; the CLIs and the configuration take it from
there. A wrong removal loses a real word from the text layer; a kept garbage
word costs a few wrong characters. So the rule asks for several independent
signs before it removes a word.

**Rule** (`src/bleed.rs`). In a duplex job both sides of a sheet are at hand.
Each side is decoded once, to grey, and reduced by a whole factor to about
150 dpi (`WORK_DPI`). A word Vision found is bleed-through when all of these
hold (the thresholds are `bleed::Params`):

1. *Match.* The word's patch (its box plus 0.3 of its height) correlates with
   the other side's pixels, mirrored left to right, at normalized
   cross-correlation 0.45 or more, at the best shift within 0.2 in (whole
   working pixels, never past it: 30 at 150 dpi; the two faces are scanned by
   two sensors and never registered exactly). The search is coarse to fine:
   every shift on a raster reduced four times, then the best 3 refined on the
   working raster. The correlation's cross sum is taken in `f64` over the
   word's centred values and the other side's sums of levels and of squares in
   whole numbers, so a long, nearly white patch loses no precision.
2. *Distinct.* The best correlation 0.06 in (a character's width) to twice
   that away from the best shift, across or down, is at least 0.05 lower. A
   ruled line matches a rule behind it at every shift along it, a form's boxes
   and a row of repeated digits at several: such a match says nothing about
   where the word comes from, and the word is kept.
3. *Faint.* The word's contrast (5th to 95th percentile of its patch) is at
   most 0.5 of the matched patch's contrast, and the matched patch is print:
   60 grey levels of contrast or more.
4. *Explained by the other side.* Fitted as a straight line (slope at least 0)
   of the matched patch, as is or blurred once or twice by a 1-2-1 kernel (the
   paper spreads ink), the word's patch leaves at most 20 grey levels of
   darkness (the spread of the leftover from its 5th to its 98th percentile),
   and no 8-connected group of more than 6 working pixels is left 32 grey
   levels or more darker than the fit. The spread alone misses a small stroke
   of the word's own; the group test keeps it (`bleed::tests`). Light print
   over show-through, run together with it into one word, or a rule or digit
   of the side's own, leaves its strokes and is kept.

A word whose contrast is over half the grey range, whose search area on the
other side holds no print, whose patch is under 4 working pixels or off the
page, or whose own patch is flat, is passed without a search. The mirror is
taken in each file's own frame (before any turn of the orientation step);
Vision's boxes are mapped back through the page's turn (`bleed::Frame`). Two
sides whose widths or heights differ by more than 2 %, or that were scanned at
different resolutions, are not compared (the sizes are read from the files'
headers before anything is decoded).

Requiring all four keeps pencil, light grey print and stamps: a faint word
that does not have the shape of the print behind it does not match and is not
explained by it, and a word that is the source of the other side's
show-through is darker than its mirror image, not fainter. Print whose pixels
are a straight-line function of the other side's, at the mirrored place, is
what show-through is, so the rule would also remove a lighter, mirrored and
exactly aligned reprint of the other side's print. No real document holds one;
it marks the edge of what pixels alone can say.

**No partner, no judgement.** A side whose other side is not in the run (a
`scand process` run without `--duplex`, the odd last image, a side whose other
side was dropped as blank, a sheet with other than two sides) is not judged.
Faintness alone cannot tell show-through from pencil, light grey print or a
faded stamp, and the cost of a wrong removal (a real word gone from the text
layer) is higher than the cost of a garbage word kept.

**Pairing.** `scand process --duplex`: images 2k and 2k+1 are the front and
back of sheet k. `scand scan`, the daemon and the recovery of a job at
start-up all call `spool::sheet_pairs` on every side record of the job (the
blank ones included). The spool numbers sides in the order the scanner starts
them and starts a new sheet number at each front, so a duplex sheet is its
front and then its back, at consecutive indices, with one sheet number. Two
records pair only when exactly that holds and both completed. Any other sheet
pairs nothing: one face only, two records of one face (a damaged or
hand-edited manifest), more than two records, a back before its front. After
the first sheet that is not a front and its back, no later sheet pairs either:
a scan of front 1, front 2, back 1 (the second sheet pulled in before the
first one's back) numbers back 1 as sheet 2's, and from there the numbers no
longer say which back is behind which front. Stderr gets the count of sheets
not checked and the kinds of reason. The pairs are then mapped to the kept
sides, so a side whose partner was dropped as blank has none.

**Where it runs** (`src/pipeline/sheets.rs`). Right after Vision and the
orientation step, before layout and before any crop is cut. The sheets are
judged 4 at a time; each side's raster is decoded from the page the run reads
(the cleaned page), in its file's frame, and Vision's upright boxes are mapped
back to it. The words judged bleed-through leave Vision's page (a line that
loses all its words goes; one that keeps some is trimmed to them). The page
that every later step cuts from (block crops, page-reader payloads, the
OvisOCR2 page reshape, the missed-words stage, the dispute tiebreaker's word
pictures) is the page as shown with those words painted out with the paper
colour around them. The painter is the neighbour mask's
(`pipeline/crop/mask.rs`): each word's quadrilateral grown by 0.2 of its
height, never over the protected zone of a kept word or of a kept line (a line
that lost a word between two kept ones is protected piece by piece, so its
zone does not bridge the removed word).

On a side where at least 3 words are bleed-through within 2 working pixels of
the median shift, and those are more than half of its bleed-through words, the
rest of the other side's show-through is painted out too
(`bleed::ShowThrough`), so the readers are not shown faint mirrored text that
Vision did not read as words: every working pixel behind which the other side
has print (60 grey levels or more) at that shift, that is at least 8 grey
levels darker than the side's paper, and whose darkness is at most half of
that print's plus 12 levels of noise; grown by one pixel into neighbours that
pass the same test against the print behind them or behind the seed; minus the
kept words' zones. No pixel as light as the paper is painted, and no pixel
darker than its print allows.

This paint is for the readers only: the PDF's picture is the page with the
pixel removal of Show-through removed, not this paint.

**Removal and paint agree.** The page is painted whole, once
(`Cutter::paint_page`: decode, paint, encode as PNG, or JPEG when the PNG is
over 32 MiB), and only a word whose place was all painted stays removed. A
page whose paint cannot be made keeps all its words, and its summary says
`removal skipped, N of M words judged bleed-through kept (why)`: its paint
runs over the mask budget (32 MiB of runs, counted while they are made), its
pixels over the painter's limit (256 MiB: a 600 dpi letter or legal colour
page is 135 or 171 MiB), a format the painter cannot paint, a decode or encode
failure, or the run's painted pages over `Options::paint_budget` (512 MiB). A
removed word whose region had no reliable paper colour (the painter leaves it)
is kept and counted (`N kept (no paper colour to paint them with)`). Nothing
is reported as painted that was not.

**Memory and stopping.** Each sheet's decode (both sides, to grey, one at a
time) and each page's paint reserve their working bytes (8 bytes a pixel, from
the files' headers, before anything is decoded) from the run's crop budget,
the same pool as the block crops and the missed-words stage. The painted pages
the run keeps are counted against `paint_budget`; they are dropped as soon as
the blocks are cut and the page payloads made, unless the missed-words stage
or the tiebreaker still reads them, and then after those. A run in which
nothing reads the pages as shown (no reader, no missed-words stage) paints
nothing and removes the words (its summary says `not painted`). The step
checks the stop flag before it takes each sheet and before it paints each page
(a sheet not judged, or a page not painted, keeps its words: `stopped`), and
starts nothing when Vision has timed out on any page of the run (the run ends
with that error). The missed-words stage reads the painted page and, in case
the paint left something legible, drops any word it would add whose centre, or
half of whose box, lies in a removed word's box grown by 0.2 of its height
(gate `ghost`).

A page that loses no word is untouched: its input bytes to every reader and
Vision's geometry of it are as without the step. Page-reader calls of a page
that has a partner wait for the step (they are not sent while Vision works),
which costs throughput on duplex jobs. Each page summary has a
`bleed-through:` line of counts (words removed of Vision's, lines removed
whole, layout blocks before and after, time). The blank check uses the same
rule's verdicts on the sheet's faces (see Blank sides).

**Measuring.** `synth duplex` (README) renders invented sheets (print on both
faces, blank backs, light grey and faded backs) at bleed strengths 0.10, 0.18
and 0.28 and labels every pixel by where its ink comes from.
`examples/bleed_eval.rs` clears each sheet through `sheets::clear_sheet`, the
run's own code, labels each Vision word by the ink in its box (`mixed`: at
least 8 pixels of its own print and 8 of the other side's; `real`: 8 of its
own; `bleed`: 8 of the other side's; else `noise`), counts any removed `real`
or `mixed` word as a real loss, and writes the rule's measurements per word.

**Known limits.**

- A word that Vision ran together from real print and show-through is kept
  whole.
- A faint mark of a side's own that lies over the other side's print and is
  fainter than the rule's leftover limits (20 grey levels of spread, groups of
  at most 6 pixels darker than 32) can be judged bleed-through and removed.
  The show-through paint likewise covers faint real marks that Vision did not
  read and that lie over the other side's print; they were not in the text
  layer anyway, but the readers no longer see them.
- The thresholds were set on synthetic sheets (one tint, fibre texture, sensor
  noise and one blur model of show-through) and one real sheet from one
  scanner; real paper with blotches, uneven lighting or show-through that is
  not a linear blur of the print is not covered.
- The orientation step judges a page before this step removes its words.
- OvisOCR2 can still run away on a page that has been painted.

## Language-model access

Hosted models settle disputed words (tiebreak tiers, `--tiebreak`) and can
write the file name (`--name-model`, see Model-written names). The readers
that run on this Mac, LM Studio and the engine child processes, are described
under Local readers and correction and Local model engines. A reader spec
names its backend:

| Spec | How | Notes |
|---|---|---|
| `claude:<model>` | Spawns `claude -p` (the Claude Code CLI in headless mode), once per call (`src/reader/claude.rs`) | Uses the owner's Claude subscription |
| `lmstudio:<model>`, `openai:<base-url>#<model>` | One `POST <base-url>/chat/completions` at `temperature` 0, the images as `image_url` parts (`src/reader/openai.rs`) | Plain HTTP only: no TLS, no proxy variables, no redirects. Serves readers, tiebreak tiers and the file-name model |
| `engine:paddle`, `engine:ovis` | A child process of this repository's own engine (`src/reader/engine.rs`) | Readers only; see Local model engines |

There is no direct Anthropic Messages API reader. Each `claude:` call spawns
the CLI once, in a stripped-down setup, so that no call shares a conversation
with another and none loads tools, MCP servers, slash commands, settings or a
session:

    claude -p --model <model> --effort low \
      --tools "" --strict-mcp-config --setting-sources "" \
      --disable-slash-commands --no-session-persistence \
      --system-prompt "…" \
      --input-format stream-json --output-format stream-json --verbose

`--bare` is never used: it ignores the subscription sign-in. The request is
one stream-json line on stdin (the base64 images, then the text) and the
`result` message is the answer. The CLI runs in its own process group, which
is killed when the call ends, and one deadline covers the whole call.

### Privacy

Whole page images go only to the local readers on this Mac, and the first
kept page's picture to Apple's name model on this Mac. A reader, tiebreak tier
or name model at a host other than this Mac is refused unless
`--allow-remote-readers` is given.

- **Tiebreak tiers** see page content at every level. Each request holds the
  candidate readings and a picture of each disputed word's line (which shows
  that line's neighbouring words). At the `document` and `paragraph` levels it
  also holds the surrounding text, with the disputed words as gaps and every
  digit masked. A `claude:` tier goes through the Claude subscription, so this
  material leaves the Mac; a tier at a remote `openai:` host sends it there.
- **Engine readers** are child processes on this Mac: page images reach them
  only through a pipe, and nothing is written to disk.
- **The file-name model** (`--name-model`, Apple's model on this Mac by
  default) gets the corrected text of the first kept page with its numbers as
  printed: a reader at most 2,000 characters of it and no image, the Apple
  model the page fitted to a token budget, by default with the page's picture
  (`--name-input text` sends the text alone). The Apple model also gets the
  next page with text when the first is nearly empty or its title failed (see
  Model-written names). With the default `apple` the helper beside `scand`
  passes it to the Foundation Models service of this Mac and contains no
  network code. With a `claude:` model the text leaves the Mac; with
  `lmstudio:` or a local `openai:` URL it stays. `--name-model none`, or
  `--name-context none`, asks no model. A model-written title and source are
  document text: they are in the file name, the opt-in notification and the
  spool manifest, and never in a log line.

`--tiebreak-context` has three levels for the tiebreak request:

1. **`document`:** the text of the whole document as context (the default).
2. **`paragraph`:** only the layout block that holds each dispute.
3. **`none`:** no surrounding text. This omits only the text: the candidates
   and the line pictures are still sent.

Everything stays on the Mac only if each tier and the file-name model, where
there is one, is local. With no tier, no dispute goes to a model and Vision's
word stays. Vision alone, or Vision with the local readers, builds
the text layer without any hosted model.

## Local model engines

The two local OCR models, PaddleOCR-VL 1.8 and OvisOCR2, run either in LM
Studio (`lmstudio:` readers) or in this repository's own engines.
`engine/paddle/` and `engine/ovis/` are standalone Rust + Metal (Apple's GPU
programming interface) crates that run the same two models; `scand` reaches
them as the readers `engine:paddle` and `engine:ovis` (see Engine readers).
They are built for this program's call pattern: one fixed prompt, greedy
decoding (always the most likely next token), all crops or pages known before
the run starts, and batched decoding of all of them at once. Generic features
such as sampling, chat templates and streaming are left out. Each crate has an
`ARCHITECTURE.md` with the forward pass, the parity tests (token-for-token
agreement with the reference) and the timings.

The engines, `engine/lookup-draft` and `tools/panel` are licensed
GPL-3.0-or-later, because they contain code adapted from the
GPL-3.0-or-later project erisinky (the Metal compute wrapper in both
`src/sys.rs`, the argmax kernels in `engine/paddle/src/text.metal`, and the
BPE merge loop in `engine/lookup-draft`, which the Ovis engine and
`tools/panel` link). The rest of the project is Apache-2.0, so the engines
stay separable: they are not part of the root crate, the root crate does not
depend on them, and `scand` runs them as separate processes over a pipe. The
licences and credits are listed in README.md ("Credits and licences") and
`NOTICE`.

Python exists only as a throwaway reference oracle under `engine/*/ref/`: the
mlx-vlm run (a Python package that runs models on Apple's MLX machine-learning
library) that the parity tests compare against. It is debt to retire.

### Engine readers

The reader specs are `engine:paddle` (block scope: it reads crops of layout
blocks, prompt `OCR:`, and never sees Vision's text) and `engine:ovis` (page
scope: it reads the whole page with the model card's prompt), each with an
optional `#model-dir` after it. `engine:ovis` receives Vision's text for each
page only as a hint for speculative decoding (below); the hint never changes
its output. The default model directory is scand's model folder,
`~/Library/Application Support/scand/models/<engine>`, which `scand install`
provisions (see Models below); a missing one is a start-up error that names
the fix (`./install.sh`). LM Studio need not be installed or running when only
engine readers are used; `lmstudio:` readers still work, and both kinds can be
mixed (`src/reader/engine.rs`).

- **A child process.** Each engine is its own program, `paddle-serve` or
  `ovis-serve`, built from its GPL crate and never linked into `scand`. One
  server runs per reader. It starts with the first batch (or earlier:
  `Reader::warm_up`) and keeps its model loaded until the process that
  started it ends: `scand process` or `scand scan`, or the daemon's job
  worker, which exits after its idle time (`idle_unload_seconds`, see The job
  worker). `ovis-serve` peaks at 5.6 to 5.9 GB of memory during a job. `scand`
  talks to a server over stdin and stdout with a length-prefixed protocol:
  each frame is a 4-byte length and a JSON object. A request is a frame
  followed by the images; the reply has one result per item. The server's
  first frame is a hello with the engine, the protocol version, the model
  fingerprint and its limits (items, bytes per item, bytes per request), and
  `scand` sends nothing above them. Images travel only through the pipe: no
  file is written.
- **What is trusted.** The server program must be in an absolute, canonicalised
  directory: the one that holds `scand`, or the one named by `--engine-dir`
  (config `engine_dir`). It is resolved first, and it must be a regular
  executable owned by the user or by root and not writable by group or
  others, in a directory with the same ownership and permissions. `scand`
  runs exactly that resolved file, with an environment of only `HOME`,
  `TMPDIR` and `USER`. The model's files (`config.json`, `model.safetensors`,
  `tokenizer.json`, and for PaddleOCR-VL `preprocessor_config.json`) must be
  regular files. The model fingerprint is a hash of `config.json` and the
  header of `model.safetensors`, not the weights. It is advisory: it tells
  whether two readers name one model and whether a server loaded the model it
  was given. It does not protect against a model directory changed on purpose.
- **The batch lane.** Engine readers get a document's items in batches (48
  crops or 64 pages, `Reader::batch_limit`) on one extra thread, the batch
  lane, one request at a time. Hosted and LM Studio readers keep the worker
  pool. One GPU request runs at a time in the whole process, because the
  engines share the GPU. A batch of block crops is handed to the lane as soon
  as it is full, while later pages are still being cut, so the first request
  starts early; the crops cut and not yet read are held to a 256 MiB budget,
  and cutting waits for room. By default each batch is one request (or fewer
  items if the server's limit is lower), and the batches of all readers run
  first in, first out.
- **Joined Paddle requests (opt-in).** With `paddle_request_items` above 48
  (`--paddle-request-items`, up to the protocol's 256; `Reader::request_limit`)
  the lane joins the PaddleOCR-VL batches queued behind the one it takes, in
  order, up to that many crops, so the engine plans its own batches by its
  memory budget (8 GiB by default) across them; OvisOCR2 is never joined.
  Each crop's tokens do not depend on its batch, so a healthy run reads the
  same text. It is off by default because it is not failure-equivalent: a
  request that fails as a whole loses every crop in it (up to 256 instead of
  48); its deadline grows with it (the reader timeout plus 5 s a crop), so a
  hung server is found later; the joined request runs before the other
  readers' batches queued between its parts, so the lane is no longer first
  in, first out; and the crop budget its crops hold is given back only when
  the whole request returns. The missed-words witness reads its bands in
  batches of 48 whatever the setting.
- **Failure.** One deadline covers both writing a request and getting its
  reply: the reader timeout plus 5 s a crop (PaddleOCR-VL) or 60 s a page
  (OvisOCR2) for each item of the request, so one slow crop does not time out
  a large request. The request is written without blocking, so a server that
  stops reading cannot hold the caller. At most one reply frame may be
  pending, and a frame that nothing asked for is a failure. A failed or hung
  server (a missed deadline, a crash, a broken protocol, an unsolicited
  frame) fails that request only, so a hung engine costs at most one batch
  (48 crops or 64 pages by default). Its process group is killed, and the
  next request starts a new server, at most once per document
  (`MAX_RESTARTS`). An engine that panicked says so in its reply and exits,
  and that server is never reused. An item the engine cannot read fails
  alone. The document is still published, with Vision's text where no reader
  voted.
- **Stop.** Once the daemon's stop flag is set no request starts, and every
  wait of a call looks at the flag: the wait for the reader's state or for
  the GPU lock held by another call (every 5 ms), the server's start and the
  wait for the reply (every 0.1 s, `engine::STOP_SLICE`), and the write. The
  request is given up, its server killed and reaped, and its items fail as
  stopped. A server killed for a stop has not failed: it does not use the
  document's restart. The stopped document is not published, and the next
  start redoes it.
- **Timings.** Each server writes, per request, a line of phase timings and
  the request's own line on its stderr (counts and seconds). `scand` keeps the
  last 4 KiB of stderr for error details and, of each line, only the numbers
  of those two formats, matched exactly (`src/reader/engine/timings.rs`); any
  other line is never forwarded. The run logs one `engine request:` line per
  request, written from those numbers, or says that the server gave none. A
  server's line is kept only for a request the reader has sent and not yet
  logged, and at most 256 requests are kept per reader, so a server that
  writes lines for other ids cannot grow the reader's memory. The limit of the
  guarantee: a logged line holds only numbers in the known format, but they
  are the server's numbers; a compromised engine process could still encode
  information in their digits.
- **Image limits.** The engine reads each item's image header before it decodes
  any pixel, and an image with a side over 40,000 pixels, over 250 megapixels
  or with an aspect ratio over 200:1 fails alone as a bad image.
- **Resolution.** `--paddle-max-dpi` (config `paddle_max_dpi`, default 200,
  50 to 2400) scales crops of a higher-resolution scan down to that
  resolution. `--ovis-max-pixels` (`ovis_max_pixels`, default 4,194,304, that
  is 2048 × 2048; 200,704 to 16,777,216) scales a larger page down to about
  that many pixels. Both defaults are provisional.
- **Strips (off by default).** `--paddle-strip-lines N` (config
  `paddle_strip_lines`, 0 = off, or 3 to 6) makes the pipeline cut each layout
  block of a Paddle reader into full-width strips of about N text lines
  (`pipeline/crop/strips.rs`, pure code). When in doubt the block is not cut:
  a whole block is always a correct reading. A cut is made only in a blank
  band of the block's pixels, between two of Vision's lines, and never through
  a line; table rules are ignored as ink, and the cutter plans on the block's
  pixels as scanned (the neighbour mask is painted on the strips afterwards).
  The line count is a target, not a bound: a strip may hold one line more when
  the planned gap has no cut, a boundary with no cut at all is left out, and a
  block with none is read whole. Every strip must hold 1.15 times the engine's
  minimum input size at the resolution cap and have an aspect ratio of at most
  100:1; if one does not, the block is planned again with one strip fewer.
  `--paddle-min-pixels` (`paddle_min_pixels`, 56,448 to 112,896, default
  112,896 = the model's own floor) lowers that floor; strips need a floor of
  at most 56,448 (a strip enlarged to the model's own floor corrupts digit
  columns), which option validation enforces. The floor goes to the engine as
  the optional request option `min_pixels` only when it is below the default,
  so a default request is the protocol-1 request. The server's hello lists the
  optional options it accepts (`options`), and a client with a floor below
  the default refuses a server whose hello lacks `min_pixels` with
  `ReadError::EngineTooOld` (rebuild and reinstall `paddle-serve`), before any
  page is sent and without a restart.
  The strips of a block are batch items like any crop: they count against the
  batch and request limits, the 256 MiB crop budget and the request deadline.
  The lane (`pipeline/lane.rs`) joins a block's strip readings with newlines,
  in strip order, into the block's one reading before the correct, guard and
  tiebreak stages. If any strip fails, the block fails; a strip read as empty
  fails it with `ReadError::EmptyStrip`. Known limitation: a Markdown emphasis
  marker pair (`**` or `*`) split across a strip boundary is not unwrapped by
  the line-sensitive sanitiser and can raise a dispute against Vision's text.
  The page summary says, per strip reader, how many strips each block was cut
  into (`PageSummary::strips`: counts only, no text).
- **Page input (off by default).** `--ovis-compact` (config `ovis_compact`)
  and `--ovis-glyph-px N` (`ovis_glyph_px`, 0 = off or 14 to 32) are
  independent opt-ins of `engine:ovis` that reshape each page before the
  engine reads it (`Reader::page_policy`; `pipeline/compact.rs` holds the
  pure policy, whose module documentation has the rules, and
  `pipeline/pages.rs` the queueing). `compact` crops the page to its ink plus
  one median line height and shrinks interior blank bands of rows to 1.5 line
  heights and of columns to 2 (ink is a pixel 16 or more from its 64 x 64
  tile's paper, and Vision's grown line boxes count as ink, so no line is cut
  through; a page whose median brightness is under 128 is never touched, and
  compaction that would keep more than 90 % of the area is skipped).
  `glyph_px` scales the page so that its smallest print (the 5th percentile of
  Vision's word heights, from at least 5 words) is N pixels tall, never making
  a word smaller than 12 px, and never larger than the page. The result is
  resized once with `CoreGraphics` to the exact grid the engine would resize
  to (multiples of 32, area between 448 x 448 and `ovis_max_pixels`), so the
  engine does not resize it again, and encoded as PNG. A page that cannot
  safely be reshaped (too few words, no usable line height, no exact grid, a
  size other than the size Vision read, over 512 MiB of working memory) is
  queued as scanned. The reading is plain text matched to Vision's words by
  order, so no coordinate is mapped back. The policy needs Vision's words, so
  an opted-in page is queued after Vision answers; its reshaping runs on its
  own thread with its own feed of the batch lane, in groups of 8 pages on up
  to 4 threads, and its working bytes are reserved from the run's crop budget.
  The page summary has a line per opted-in reader (the kept fraction of the
  area, the smallest print, the scale and the grid, or the reason the page was
  left as scanned). Compaction can change the structure the model reports (a
  table may come back as separate lines), and a reshaped page is not the page
  Vision read, so nothing downstream may use the page's pixel geometry for it.
- **Speculative decoding** (`--ovis-spec` / `--no-ovis-spec`, config
  `ovis_spec`, default on). With it, an `engine:ovis` reader of page scope
  takes Vision's text of each page as a hint (`Reader::wants_hints`). The
  engine drafts proposals from the hint and from the page's own output while
  it decodes (lookup drafting, `engine/lookup-draft`) and verifies them in
  rounds; it keeps only the tokens of its own greedy decode, so the reading
  is the same with or without the hint, and anything that fails in drafting
  (tokenizer, memory for its state, a drafter) leaves the pages decoding
  plain (`engine/ovis/ARCHITECTURE.md`, section 4). Plumbing:
  - The pipeline gives each page a hint cell (`reader::PageHint`) carried with
    the page's lane item. When Vision's `recognize` call returns, every cell
    is settled: each page Vision read gets Vision's words (each line's words
    joined with spaces, lines with newlines, in Vision's order), cut at
    32 KiB at a character boundary; every other cell is closed. A drop guard
    closes the cells if the run unwinds first.
  - A request to a server whose hello lists `spec` is built only once the
    cells of its own pages are settled: the call gives up the process's GPU
    lock, waits on the cells (looking at the stop flag every 0.1 s), and
    takes the lock again. A page queued after Vision (a file not stored
    upright, a side paired by `--duplex`, a reshaped page) does not wait. The
    server starts when the first batch arrives, so it loads while Vision
    reads.
  - A page goes without a hint when Vision found no text on it, when the
    hints would push the request header past the protocol's 1 MiB (hints are
    left out from the last item back), when the wait reaches its last resort
    (`engine::HINT_TIMEOUT`, 600 s from the start of the batch call: the
    pending cells are closed and the log gets a counts-only warning), or when
    the server's hello does not list `spec` (an older server, or `ovis-serve
    --no-spec`; the reader then no longer wants hints). A stop ends the wait
    without a request. `--no-ovis-spec` makes, waits for and sends no hints.
- **Refusals.** An engine reader and another reader of the same model family
  (a name heuristic; see `scand process`) are refused as a pair. An `engine:`
  spec is refused as a tiebreak tier and as the name model.
- **Shutdown.** When `scand` ends by a return, an error or a panic, every
  engine server's process group is killed and reaped (a second daemon signal
  exits without it; see The daemon). After a stop, no new batch starts and the
  queued items fail without a call.

### Models

`models.json` pins each engine's model: the Hugging Face repository, the
commit, and each file the engine loads with its size, SHA-256 and Hugging
Face blob id (`mlx-community/PaddleOCR-VL-1.8-8bit` at `4c7db27f…`,
`sahilchachra/ovisocr2-int8-mlx` at `71dfdc08…`). `scand install` provisions
them (`src/models.rs`, `src/models/folder.rs`, `src/models/hub.rs`), and the
engines check them when they load (`src/models/pin.rs`). The threat model is
one user's Mac: accidents, stale state, ordinary tools working at the same
time and a changed upstream, not a hostile process of the same user.

- **One set of files.** The install looks in scand's model folder, then LM
  Studio's (`~/.lmstudio/models`, then `~/.cache/lm-studio/models`), then the
  Hugging Face hub caches (the pinned snapshot first; a cache inside scand's
  model folder is refused). The first copy whose every file has the pinned
  size and SHA-256 is used; scand's folder refers to it file by file: an APFS
  clone (`clonefile`, which never copies bytes) on the same volume, else a
  symbolic link (another volume, or no clones). A clone survives the other
  tool deleting its copy; a link does not, and `scand status` reports it
  broken. Each entry is hashed through the descriptor of the file the engine
  will open, and that descriptor's identity (size, `mtime`, device, inode; a
  file that changes while hashed is refused) goes into `.scand-source.json`
  with the revision and each SHA-256. The entries are built in a staging
  folder `.<name>.new-<pid><random digits>` (made exclusively, holding the
  marker `.scand-staging`) and swapped in with `renamex_np(RENAME_SWAP)`.
  Only "no valid copy found" leads to the download question: a folder of
  scand's that cannot be made, exchanged or recorded is an error before
  anything is asked or fetched. A copy that verifies again as it was keeps its
  record unchanged.
- **Fail closed.** The readers of the configuration (or of the one an install
  writes) that load from scand's folder (`engine:<name>` without `#dir`) name
  the models the install must provide; one still missing (declined,
  `--no-download`, no terminal) stops `scand install` before the programs or
  the service are touched. An engine loading from scand's model folder opens
  each pinned file once, compares the record with the compiled manifest and
  each opened descriptor's identity with the record (`fstat`, no hashing), and
  maps and reads those same descriptors; any difference refuses the load,
  naming `./install.sh`. `engine:<name>#dir`, `PADDLE_MODEL_DIR` and
  `OVIS_MODEL_DIR` opt out of the pin.
- **Only what is scand's.** The install replaces a model folder, and uninstall
  removes entries from it, only when the record proves them scand's
  (`folder::made_by_scand`): an entry of a pinned name that the record lists
  with its full identity as a clone or as a link to the recorded target; the
  record and its temporary copies; and in a staging folder the marker, the
  record and what that record proves. Files put there by hand (recorded as
  `own` when they verify), a file whose identity changed and anything else are
  left and listed; a model folder holding them is not replaced (the install
  stops with an error naming them). Each entry is looked at again just before
  it is unlinked. Nothing is removed recursively, a folder only when empty,
  and a failed removal is an error. Uninstall refuses, before removing
  anything, if the support or model folder is a symbolic link or not an owned
  folder.
- **Two locks, in order.** The whole install (not a dry run) and the whole
  uninstall take the command lock, `~/Library/Caches/scand/
  .scand-command.lock`; then the install's model step and the whole uninstall
  take the model lock beside it, `.scand-models.lock` (both `flock`, not
  waiting, never removed). Both come before the service's locks (the daemon
  lock and the worker lease, which install and uninstall only probe), and
  nothing that holds a service lock takes either.
- **Download.** Only for a model found nowhere, only by `scand install`, after
  it says how much and where and the owner agrees (`--yes`, `--no-download`;
  no terminal and no `--yes`: no download). The file list at the pinned
  revision is checked first (a missing revision or a changed file is an error
  naming the repository and revision; no mirror). Free space is checked before
  and during. Files go into the first hub cache in `huggingface_hub`'s layout
  (`blobs/<id>`, relative `snapshots/<rev>/<path>` links), each fetched and
  linked under the same `flock` that `huggingface_hub` takes. The partial file
  is scand's own, `<id>.scand-partial`: created exclusively, resumed only
  while it is a regular file of this user with one link, renamed to the blob
  (never over one) only when size and SHA-256 match. A blob that is there and
  is not the pinned file is an error naming it, never overwritten.
- **curl.** `/usr/bin/curl` runs with a fixed argument vector: `-q` (no
  `.curlrc`), `--fail`, `--proto =https --proto-redir =https --tlsv1.2`,
  `--max-time` (120 s plus one per 50 kB expected), `--continue-at` to resume,
  output to a pipe this program reads; no token, cookie or `.netrc`. Redirects
  may lead to any HTTPS host: content counts only with the pinned SHA-256. The
  environment's proxy variables are honoured, as `curl` does. A watchdog
  thread owns the child and kills and reaps it at the limit (plus 15 s), when
  the sink refuses or fails, or on SIGINT/SIGTERM during a transfer. Up to
  four failed transfers per file, resuming; a fresh file that does not verify
  is deleted and is an "upstream changed" error.
- **Status.** `scand status` (and `scand doctor`) check entries, link targets,
  sizes, the recorded revision and the identities, as the engines do;
  `scand status --verify` hashes too.
- **Manifest safety.** Model names, repositories and file paths are checked
  when the manifest is read (relative, `/`-separated parts of letters, digits,
  `.`, `_`, `-`, no `.` or `..`, no part beginning with `.scand-`, no two paths
  equal or one the other's folder when case is ignored), since each becomes a
  path that is written or a URL that is fetched.

### PaddleOCR-VL engine

Preprocessing, vision tower, projector and batched decoding behind one
library call, `read_crops` (`engine/paddle/src/api.rs`). It takes many crops,
sorts them by expected answer length, packs them into batches within a memory
budget (8 GiB by default), overlaps the vision work of one batch with the
decoding of the previous one, and returns one result per crop in input order.
A crop that reaches the model's 512-token limit is returned as truncated,
never silently cut. Each crop's tokens do not depend on its batch. Its greedy
output is token-identical to mlx-vlm on the parity fixtures
(`engine/paddle/tests/parity.rs`, `engine/paddle/ARCHITECTURE.md`, section 6,
which also has the timings). `--paddle-max-dpi` caps each crop's resolution;
the engine never takes a crop below the model's minimum of 112,896 pixels
unless the request lowers it (see Strips).

### OvisOCR2 engine

No Python at run time: JPEG or PNG in, page text out, behind one library
call, `read_pages` (`engine/ovis/src/pipeline.rs`). Preprocessing, the vision
encoder, the visual-token embedding, the text prefill and the batched greedy
decoder run on Metal, with a detokeniser and the model card's post-processing.
A page's text does not depend on the other pages in its job. The engine is
checked against the reference model's numbers and greedy tokens by
`engine/ovis/tests/parity.rs` (`engine/ovis/ARCHITECTURE.md`, section 5;
timings in section 7). The model card documents at most 2880 x 2880 pixels a
page; `engine:ovis` defaults to 2048 x 2048
(`--ovis-max-pixels`), because vision attention grows with the square of the
patch count. With speculative decoding the engine decodes in verify rounds
that give exactly the tokens of plain decode (section 4). `ovis-serve`
peaks at 5.6 to 5.9 GB of memory during a job.

### Batching and resolution

Batching is the gain that the standard tools lack: for PaddleOCR-VL batched
decoding of all crops and a packed prefill across crops and pages, for
OvisOCR2 batched decoding across pages. On one whole page, a single sequence,
the PaddleOCR-VL engine is not faster than mlx-vlm
(`engine/paddle/ARCHITECTURE.md`, section 6). Input resolution is the larger
lever, which is why both readers cap it (`paddle_max_dpi`, 200;
`ovis_max_pixels`, 2048 x 2048). Both defaults are provisional. Both models
tend to print a masked number such as `***-**-NNNN` with a wrong asterisk
count in some settings (OvisOCR2 consistently adds one); the digits are right,
and Vision reads these correctly, which the voting relies on.

## PDF output

### Plain PDF

Per page: a picture fills the page (see Page pictures) and the OCR text lies
over it, invisible (PDF text rendering mode 3), one text object per line. All
words of a line share one baseline and one font size; each word has its own
horizontal scaling, so it spans exactly its box width; and a real space
character spans the gap between two words. Search highlights land on the
printed word, a drag along a line in Preview selects that line, and text
extraction gives `word word word` (`src/pdf.rs`). A page picture stored as
received is the scanner's JPEG embedded as is (a DCT stream, no re-encode);
on a page the page geometry placed, it is drawn through the placement and
clipped to the page.

The font is an embedded glyphless font (one empty glyph, so nothing is drawn)
with a `ToUnicode` map, so any Unicode text extracts correctly.

PDFKit (Apple's PDF engine, used by Preview) rebuilds lines and reading order
from the geometry of the text, and otherwise splits a printed line into
pieces or confuses neighbouring lines. So:

- A line's baseline and height come from Vision's line corners, and a line
  tilted more than the writer accepts is skipped (a baseline more than 60
  degrees from the horizontal). A line merged from fragments is fitted to its
  word boxes instead (`pdf/baseline.rs`), ignoring descender and comma
  outliers, and such a fit tilted under about 2 degrees is written level,
  because PDFKit cannot select along a slightly rotated line.
- The font's text box, which is the selection rectangle, is 75 % of the text
  height, centred on the line.
- Fragments of one printed row are merged into one line only within a block
  (`pipeline/rows.rs`).
- Lines are written block by block, in layout order.

Layout grouping works on upright line boxes and the readers' crops are upright
rectangles, so a block of text turned at another angle within an upright page
gets no handling of its own (Page orientation turns whole pages only); the
writer still follows Vision's line corners for it.

### Page pictures (`--pdf-images`)

`--pdf-images` (config `pdf_images`) chooses how each page's picture is
stored; the invisible text layer over it is the same at every level
(`src/pageimage.rs`). The picture is made from the page the readers read: the
scan as received, the placed page under page geometry `mac`, or, when
show-through removal ran and changed a side, that side's cleaned, placed,
upright page (`CleanPage`, `src/pipeline/place.rs`). The visible picture of a
cleaned side is always the cleaned page, never the side as scanned. The
cleaned page is encoded twice from the same pixels: at JPEG quality 0.95
(`PAGE_QUALITY`) for the readers and for the re-encoded levels, and, for the
picture stored as received, at the highest quality whose file is no larger
than the scanner's own JPEG of that side (`picture_jpeg`: up to four encodes
that bisect the quality between 0 and 0.8, the smallest if none fits), so a
cleaned page costs the PDF no more than the JPEG it replaces. A side that
removal did not change is stored as received as the scanner's JPEG.

| Level | Picture |
|---|---|
| `layered` (default) | mixed raster content, below |
| `recompressed` | one image at scan resolution: JPEG at `ImageIO` quality 0.5, or JPEG 2000 where smaller at that fidelity; grey unless the page has meaningful colour |
| `original` | the page as received: the scanner's JPEG (with page geometry `mac`, its bytes unchanged but drawn through the page map and clipped to the page); for a cleaned side, its picture no larger than the scanner's JPEG |

The default is far smaller than the scan: the default PDF of a real 20-side
set at 300 dpi is 6.29 MB in total, about 314 KB a page. A page is stored at
the first level that passes the checks below (layered, then recompressed,
then as received) and only when its picture is smaller than the page as
received (the size guard).

**Layered page.** Bottom to top (`PdfWriter::add_layered_page`):

1. **Background:** the page at 100 dpi, JPEG quality 0.5 or JPEG 2000, grey
   unless the page has meaningful colour (One colour treatment a page,
   below). Each cell is the average of the pixels that are neither ink, nor
   within one pixel of ink (the soft rim of a stroke), nor in a picture
   region; a cell with none is filled from the cells around it. So the text
   is painted out with the paper around it and does not show twice. The
   background keeps the paper tone, shading, highlighter, any show-through
   the removal left, pencil-faint marks and anything not recognised as ink.
   Its cells are whole 3 x 3 squares of page pixels from the top left; the
   last row and column reach past the page, and the image is drawn at that
   size so the page clips it. `/Interpolate true`.
2. **Pictures:** photos and detailed logos, each cut from the scan at full
   resolution as its own image (JPEG quality 0.5 or JPEG 2000, grey or colour
   as the page is) and placed exactly (`pageimage/regions.rs`). A picture is
   a group of 16-pixel cells (never one with more than 30 % of its pixels in
   text boxes) where at least 60 % of the pixels are off the paper (24
   levels of luminance or colourfulness), at least 40 % are mid-tones, and
   the luminance varies (standard deviation at least 10); the group spans at
   least 4 cells on each axis and is grown by a cell; overlapping groups
   merge. A flat tint (highlighter, a stain), a pen stroke or a line of
   handwriting is not a picture. Nothing in a picture is binarised. Pictures
   are also made by repair (below).
3. **Inks:** the ink pixels at full resolution, split by colour into at most
   eight inks (and up to four more for ruled lines), each a flat colour
   painted through a mask (`--pdf-edges`, below, Ink edges): by default
   (`sharp`) a 1-bit stencil at scan resolution, CCITT Group 4
   (`/ImageMask`); with `soft` (or `soft2`) a soft mask, each pixel's share
   of the ink measured on the scan in 16 (or 4) levels, Flate, over the
   rectangle the ink reaches (an image of one pixel of the ink's colour with
   an `/SMask` of that rectangle's size). Black text, a red stamp and a blue
   signature each keep their colour, and no two inks paint the same pixel.
4. The invisible text layer.

**JPEG 2000.** The background, each picture region and the recompressed page
are coded as JPEG at their quality (0.5) and, when `ImageIO` can write it, as
JPEG 2000 (`JPXDecode`), which is kept when it is smaller and at least as
faithful (the mean squared error of its luminance against the pixels is no
larger than the JPEG's); otherwise the JPEG is kept, image by image.
`ImageIO`'s JPEG 2000 quality sets a size, not a fidelity (about 0.37 bytes a
pixel per unit of quality), so the first try is 0.8 of the JPEG's size and
each further try 1.2 times larger, three tries at most. `ImageIO` writes the
JP2 file format with an enumerated colour specification (sRGB or greyscale,
no ICC profile); the PDF writer checks the signature box, the image header
and that colour specification, refuses a file that fails (the encoder then
keeps the JPEG), and the PDF gives `/ColorSpace /DeviceRGB` or `/DeviceGray`
as well. `JPXDecode` is a PDF 1.5 filter: a document with such an image has
`/Version /1.5` in its catalog (the header stays 1.4). The documents do not
claim PDF/A (PDF/A-1 does not allow `JPXDecode`). Not tested: Chrome,
Firefox and Acrobat reading a JPEG 2000 page.

**One colour treatment a page.** The background and every picture region
of a layered page are all colour images when the page has meaningful colour
(at least 16 of its 4 x 4 cells with a blue or red difference from their
luminance over 16; the rule of the recompressed page), and all grey
otherwise; the PDF writer refuses a layered page that mixes the two (decided
image by image, a grey picture region beside a colour background of tinted
paper is drawn as a neutral grey rectangle on the tint, which the guard does
not see because the tint is under its tile colour bound). A grey page draws
its paper's light tint as neutral grey, everywhere alike (within the tile
bounds).

**Black-and-white pages.** A page with no colour whose luminance has a dark
peak (at most 80) and a light peak (at least 200) and few pixels between
them (no more than 0.8 times as many as are dark: the JPEG's ringing at the
edges) was scanned in black and white and stored as a JPEG. It is tried
first as one stencil of every pixel darker than halfway between the peaks,
in the dark peak's grey, over a background of one pixel of the light peak's
grey stretched over the page: dither patterns, one-pixel dots and broken pen
strokes are kept pixel for pixel. The guard decides as for any page; when it
fails, the page is built layered as usual.

**Repair.** After the guard (below) a layered page that fails is not given up
at once: each place the guard found wanting (a failing tile, the box around a
lost, added, thinned or recoloured mark, a group of changed pixels in a word
box), grown by 12 pixels, becomes a picture region cut from the scan, with no
ink drawn over it, and the page is built and checked again, at most three
times, while the regions number at most 64 and cover at most 35 % of the page
(the places are joined on a 16-pixel grid, so the work is linear in the page
whatever their number). The guard is the same on every round: a repaired page
passes only where its pictures are faithful.

**Ink** (`pageimage/ink.rs`). Sauvola's adaptive threshold (window 31 px, `k`
0.2, from running column sums, linear in the pixels) inside Vision's word
boxes, grown by 15 % of the word height sideways and 30 % up and down: a
pixel is ink when it is under the threshold and 16 levels darker than its
window, or darker than half the paper (the inside of large letters). Outside
the boxes a pixel is ink only when it is under the threshold and 48 levels
darker than its window: pen strokes, signatures, handwriting, ruled lines and
table borders go into the inks; pencil-faint marks (15 to 40 levels) stay in
the background and stay visible there; dust and specks that pass the
threshold are ink too. A straight run across or down the page of at least 60
pixels (5 mm) of pixels that pass the test inside the boxes is ink too, so a
thin ruled line under a table's bold header is ink all along.

**Ink colour.** Each cell of 6 x 6 pixels (50 dpi) averages its ink pixels,
each weighing the square of its darkness, so the colour is the strokes'
cores' and not their pale rims'. A palette of at most eight ink colours is
taken from the cells well covered by ink (colours within 24 are one), every
cell gets the nearest palette colour, and a cell outvoted in the 5 x 5 cells
around it by a lighter or darker shade of the same hue takes that shade. Each
ink pixel takes its cell's colour, except in a cell where inks of different
hues meet (black text crossing a red stamp): there each pixel takes whichever
of the inks around it is nearest to its own colour, so the crossing is drawn
pixel by pixel. An ink colour the palette lacks (a ninth colour) is drawn in
its nearest neighbour, and the guard's mark colour check sends the page down
a level.

**Ruled lines keep their colour** (`lines_keep_their_colour`). A thin rule
shares its 6-pixel cells with the letters next to it, so the cell colours
would give it their ink. Every run of ink pixels at least 60 pixels long
across or down the page is therefore a line pixel; each 8-connected group of
them has its own colour, the mean of its core (the pixels within 0.7 of the
darkness at which its darkest quarter begins, so neither its pale rim nor the
letters touching it count), which takes the nearest palette ink only within
12 (half the palette's merge distance), else a new ink (up to four beyond the
eight). A line pixel keeps the ink it had when its own colour is nearer to
that one (a black letter crossing a red rule stays black).

**Ink edges** (`src/pageimage/edge.rs`). A 1-bit stencil filled with one flat
colour draws every rim pixel of a stroke as all ink or all paper:
stair-stepped edges, strokes a little heavier than the scan's, thin grey
strokes as dark as the thickest. A soft mask keeps each pixel's share of its
ink instead (`edge::Coverage`), measured on the scan in a few levels and
coded with Flate. `--pdf-edges` (config `pdf_edges`) chooses: `sharp` (the
default: easier to read and smaller) the 1-bit Group 4 stencils at scan resolution, each ink a
page-sized stencil filled with its colour; `soft` 4-bit soft masks (16
levels); `soft2` 2-bit soft masks (4 levels). A page scanned in black and
white keeps its one stencil under every setting. The guard, repair and the
reading check are the same for all; the per-document summary line names the
edge used. Soft masks cost size: a text page's masks are several times its
stencils, and about 0.2 s more encoding a page.

How a soft mask is made: each ink pixel, and each pixel next to one (outside
picture regions; it takes the ink of its darkest ink neighbour), gets
`(B - L) / (B - I)`, where `L` is its luminance on the scan, `B` the
background's at that pixel as drawn (the coded background, interpolated) and
`I` the ink's; under 0.12 is none and over 0.88 all (sensor grain), the rest
in 16 (or 4) levels. The ink's colour is moved on from the paper through its
palette colour to the tone of its darkest 5 % of pixels (at most 1.25 times as
far), so a stroke's darkest pixels are reached and a thin line keeps its tone.
An ink barely darker than the background (under 8 levels) is painted whole
where it is. The mask covers only the rectangle its ink reaches, as samples of
4 (or 2) bits packed as a PDF image's, Flate at best compression.

**Lossless 1-bit coding** (stencils). CCITT Group 4, written by hand in
`src/pageimage/g4.rs` (T.4 tables, T.6 coding, EOFB); its output is checked
bit for bit against libtiff's Group 4 coder on two vectors kept in the tests.
Every stencil is decoded again before the page is used and must equal the
mask. Flate was larger than Group 4 on every stencil measured; lossless JBIG2
would make stencils about a quarter smaller and is not written. There is no
lossy JBIG2: its symbol reuse can swap digits.

**Fidelity guard** (`src/pageimage/guard.rs`). Every page is decoded back from
the exact files that go into the PDF (the JPEGs through `ImageIO`, the soft
masks inflated, a stencil through the Group 4 decoder) and drawn at scan
resolution as a viewer draws it (the background with bilinear interpolation
over the pixels it covers, pictures at their place, each ink's colour blended
over them by each pixel's share in its mask). On the drawing and the scan
halved (2 x 2 averages, so sensor grain is not counted as detail) it
measures:

- **tile structure:** SSIM of the luminance in every tile of 32 x 32 halved
  pixels (5.4 mm); the worst tile must reach 0.5;
- **tile tone and colour:** a tile's mean luminance may move at most 16
  levels and its mean colour differences (blue and red less luminance) at
  most 14;
- **marks:** every 8-connected group of at least 3 halved pixels 30 levels
  darker than the mean of the 25 x 25 halved pixels around it, on the scan and
  on the drawing. No mark of the scan may keep less than half its darkness in
  all (lost), nor a mark of the drawing have less than half of it in the scan
  (added: ink where there is none); in a mark of 12 pixels or more, at most
  half the pixels may keep less than half their darkness with no pixel of the
  other image within one halved pixel keeping it (thinned or thickened); and a
  mark's colour, weighed by its darkness, may move at most 30.

Inside every word box of the text layer (grown as the ink finder grows it), at
full resolution, against the mean of the 31 x 31 window around each pixel on
each image: a pixel of the scan 12 or more levels darker than its window (or
lighter: white text on a dark ground), and at least half as dark as the
darkest pixel within two pixels (a stroke's core, not its rim), is **lost**
when no pixel of the drawing within one pixel keeps half of it; a pixel of the
drawing is **gained** the same way where the scan has under 6; a pixel whose
colour (blue and red differences from its window's, as the mean over the 7 x 7
pixels around it) is 24 or more from its window's is **recoloured** when no
pixel of the other image within one pixel is within half that distance of its
colour. Groups of such pixels (8-connected, 6 or more) are measured in squares
of the word's height, since a stroke grows with both the text's height and its
weight: a box fails when a group of lost or gained darkness or lightness
exceeds 0.015 of the height squared (24 pixels in a 40-pixel 10 pt box) or a
recoloured group 0.03. Faint marks (yellow or pastel text, faded thermal
print, light grey) are judged here at a delta of 12 where the halved marks
need 30. The bounds are `guard::BOUNDS`; the sizes in pixels scale with the
resolution (`Sizes::at`), but the one-pixel tolerances do not, and the bounds
were set at 300 dpi only.

**Colour at the scale of a stroke** (`guard::registered`, `Settings::fringe`,
3 pixels at 300 dpi, scaled with the resolution). The scanner's lens draws red
and blue a fraction of a pixel to either side of a black stroke's green
(orange on one side, blue on the other; JPEG's halved colour spreads it),
while the layered page draws the glyph in clean neutral ink, the better
picture. So before any colour measure the scan's red and blue are moved back
onto its green: in each square of 192 pixels, the least-squares fit of
`C - G = a + b G + c Gx + d Gy` (`Gx`, `Gy` the green's gradient; `a` takes
the paper's tint, `b` an ink's own colour, which lies on both sides of a
stroke alike and not along the gradient) gives each plane's shift `(-c, -d)`,
at most 3 pixels either way (a square without edges fits none); the shift is
interpolated between the squares' centres and each plane sampled bilinearly.
The luminance measures keep the scan as it is. The word boxes then compare
colour as means over 7 x 7 pixels, where what JPEG left of a fringe cancels.
Colour damage (red marks drawn black, yellow text removed, coloured rules
drawn in the text's ink) stays far outside the bounds. The moved copy of the
scan takes 4 bytes a pixel more while a page is checked.

**Reading check** (`src/pageimage/verify.rs`). The pixel guard measures
distance; the reading check measures whether the words read the same. Every
picture that passed the guard is drawn, written as a PNG (a recompressed page
is its JPEG or JPEG 2000 file) and read by Vision, all pages of a run in
batches of at most 256 MB of files, under the daemon's stop flag. Each word of
the text layer that Vision found on the scan (its box; the text layer's text,
and Vision's own reading of the scan when a reader corrected it) is matched
with the drawing's words whose boxes overlap it by at least 0.3 of the smaller
box: one reads the same, or several side by side read the same together, or
one reads the same as several words of the scan side by side. Texts are
compared after look-alike folding (below). The page fails when
- a word with a digit in it is read differently, or a digit word not read at
  its place has a string the drawing lacks while the drawing has a digit
  string the scan lacks that no changed word accounts for (read differently
  with its box elsewhere: `N of them away from their place` in the message);
- more than 2 digit words are not read at all;
- more than 2 words, and more than 4 % of the page's words, are not read the
  same (a word gone from the drawing is a change the pixel guard sees as
  well).

Vision does not read the same picture twice alike (on a faithful drawing it
drops a lone page number, or a word under a stamp), which is why the bound
allows some words not read the same but no digit word read differently. A
layered page that fails is built again once with the words not read the same
as picture regions and read again; then it is stored recompressed and read
again; when that fails too, the better read of the two is stored (below): the
reading check never sends a page to the scan. A recompressed page is read like
a layered one, though no reading changes its picture, because one Vision cannot
read keeps the scan. When Vision reads none of a batch's drawings (two or more,
or the run's first), it is down: the check stops, and every page left keeps
the picture the guard accepted, said on its own line and counted in the summary
(`N not read back`).

**Words found near their place** (`verify::readings`, `verify::near`). Vision
may put a word's box on the drawing in the next row or column of a dense table,
and matching by place alone would pair a digit word with the wrong token. So a
word of the scan not read the same at its place is then looked for among the
drawing's words near it (its centre at most 2.5 of its heights up or down, and
the gap between the boxes at most 3 of its widths across), among the words of
the drawing that no word of the scan read the same at its place, each taken for
one word of the scan at most (a maximum matching, nearest first). A dropped
token is still missing by count, and a token changed into another class of
characters is still read differently. The reading's counts say how many words
were found only near their place, and compare the digit words of the scan and
of the drawing as two multisets of folded strings wherever they are (missing,
extra).

Vision also reads a block of digit-only tokens as text turned 180 degrees now
and then ("1773" as "ELLI"). `examples/page_diag.rs` counts such words, so
real pages can tell this cause apart from a changed picture; the check itself
does not accept turned readings.

**When both pictures fail the reading check.** When the layered page fails
the reading check the recompressed page usually fails it too: a plain
re-compression that passes the pixel guard cannot be expected to read every
digit word alike, because Vision's reading moves with the pixels. So the
reading check only chooses between the two pictures; it never sends a page to
the scan. Each layered picture that passed the guard and was read keeps its
verdict, word by word (the best read of the first try and the repaired one:
fewest digit words read differently, then fewest words missed). When the
recompressed picture then fails the reading check too:

- when it reads no word better than the layered one (every word the layered
  picture does not read the same, it does not either, and every digit word the
  layered picture reads differently, it reads differently too; the words are
  compared, not their counts), the layered picture is stored (an inconclusive
  reading, `pageimage::Inconclusive`), and stderr says `reading check
  inconclusive: the plain re-compression reads no better`, with the counts of
  both pictures;
- otherwise the recompressed picture is stored (`pageimage::ReadsBetter`), and
  stderr says `reading check: both forms differ from the scan's reading; the
  plain re-compression reads better`, with the counts, or, when no layered
  picture was read (it failed the guard or Vision could not read it), that the
  plain re-compression differs from the scan's reading and no layered form was
  read.

The summary line counts both kinds. The pixel guard still stands over whatever
is stored: a layered page failing it never takes the first path, and a
recompressed page that fails it, or that Vision cannot read, leaves the scan.
`examples/guard_damage.rs` damages layered pages on purpose (a digit's counter
filled, an "8" thinned to a "3", a decimal point, a comma's tail or a minus
sign removed, a word deleted or moved, red marks drawn black, yellow text
removed, a faded receipt or reverse-video line blurred as a 100 dpi background
would draw it, every ink mask inverted, the background moved, coloured ruled
lines drawn in the text's ink) and reports which check rejects each and what
the encoder would store. The two checks catch different cases: a comma's tail
removed, for one, is caught by the reading check alone, because `,` and `.`
are not one class in a word with a digit.

**Look-alike folding** (`verify::fold`). Before two readings of a word are
compared, characters that print alike are folded into one class each, so a
substitution within a class is not a difference: Vision swaps them when it
reads the same scan twice. On the drawings Vision also writes a Latin `T`,
`Y`, `P`, `K`, `e` as the Cyrillic letter of the same glyph. The classes are
kept conservative:

| Class | Members |
|---|---|
| zero | `0 O o D Q` |
| one | `1 I l \| ! i` |
| five | `5 S s` |
| eight | `8 B` |
| two | `2 Z z` |
| six | `6 G b` |
| nine | `9 g q` |
| pairs | `rn` = `m`, `vv` = `w` (`VV` = `W`), `cl` (`cI`, `c\|`) = `d` |
| case of the same shape | `c C`, `v V`, `w W`, `x X` (o, s, z above) |
| punctuation | `.` `,` and `-` `–` `—` in a word without a digit (in a word with one they are a decimal point, a separator or a minus sign, and each is itself); `'` `` ` `` `‘` `’` |
| Cyrillic and Greek letters of a Latin glyph | each is that Latin letter (`Т` = `T`, `У` = `Y`, `Κ` = `K`, `о` = `o`, ...) |

Anything else is a difference: a substitution across classes (8 and 3, 1
and 7, 6 and 0, 5 and 6), a character more or less, two characters swapped,
the case of a letter whose capital has another shape. Where Vision's reading
of dense code-like text changes for any change of the pixels, even the
paper's grain, folding lets most such pages pass; the outcome still moves with
Vision's reading, so on those pages the reading check no longer tells a page
whose inks changed a digit from one Vision misreads on both pictures alike,
and only the pixel guard stands between them.

**Fallbacks and the size guard.** A page that fails the pixel guard is stored
at the next level (one that fails the reading check goes no lower than
recompressed, above); so is a page whose picture would not be smaller than the
page as received (the size guard: `Fallback::Larger`; for a cleaned side, the
scan as received is its picture of at most the scanner's JPEG size), that the
PDF writer would refuse (its own checks, made before anything is written), or
whose encoder panicked (the panic is caught in the encoding thread, and so is
one in the reading check's weighing of a page; the page keeps its scan). When
the daemon's stop flag is set, the pages not yet stored keep their scans. If
the writer still refuses a stored picture it writes the scan for that page
instead, so one picture never fails a document, and says so (`page N: the PDF
writer refused the L picture; wrote the scan as received`, the page's report
marked, and a count). One line on stderr per fallback and per page stored
although both pictures failed the reading check, numbers and names of measures
only, and one line per document, `page pictures: N layered with E edges (M
black and white; K on an inconclusive reading check), N recompressed (K on a
failed reading check), N kept original; A MB -> B MB in S s; N not read back
(Vision read none of the drawings); fallbacks: guard N, vision N, failed N,
larger N, memory N, stopped N` (E is the `--pdf-edges` setting, said when a
layered page other than a black-and-white one drew its inks with it; the parts
with a count of 0 are left out).

**Compressed text layer.** A page's content stream (the drawing of its
picture and its invisible text) is compressed with Flate (`flate2`, best
compression) in every document where a page picture is re-encoded
(`PdfWriter::with_compressed_content`); a document whose pages all keep their
scans is written with uncompressed content streams.

**Memory and threads.** Pages are encoded in parallel on at most
`MAX_WORKERS` (4) threads, no more than `--workers` or the cores, and no more
than fit in `MEMORY_BUDGET` (1 GiB) at `BYTES_PER_PIXEL` (20) bytes a pixel.
The same budget bounds the threads that draw the pages for the reading check
and those that encode again the pages that fail it; it does not count the
drawn pages handed to Vision (at most 256 MB of files a call) nor Vision's own
memory. A page that alone would need more than the budget is not encoded and
keeps its scan (`fallbacks: memory`). The guard's side of the scan (its colour
registered, its halved planes and marks, each word box's darkness and colour
offsets) is computed once a page and used by every check of it (the
black-and-white candidate, each round of repair, the recompressed page).

**Tests and tools.** `src/pageimage/tests.rs` writes layered pages and draws
them with `CoreGraphics`' PDF renderer (the one under PDFKit, Preview and
Quick Look) into sRGB, as a viewer does; the drawing must match `scand`'s own
composition within an RMSE of 4 levels, so a wrong matrix, `/Decode`,
`/BlackIs1`, `/Columns`, a soft mask's rectangle or depth, or a blend other
than the viewer's fails it. Further tests draw colour pages of warm and cool
tinted paper and a grey page, each with a photo, picture regions made by repair
and JPEG 2000 and JPEG images, with either edge, and require the paper to be
drawn alike in every region. `tests/pdf_roundtrip.rs` reads a written page's
text and images back with `lopdf`. `tools/pdf-text-check.swift` extracts the
words, positions and line selections with PDFKit. `examples/pdf_images.rs`
encodes sets of pages the way a run does (`PIPELINE=1`) and reports size,
time, guard and reading-check verdicts; `examples/page_diag.rs` explains one
page's verdicts (`--encode` also draws the PDF through the renderer);
`examples/guard_damage.rs` is described above. The constructs used
(`DCTDecode`, `CCITTFaxDecode` with `/K -1`, stencil masks filled with a
colour, `/Interpolate`, an image drawn past the `MediaBox`) are PDF 1.3, an
image's `/SMask` PDF 1.4 and `JPXDecode` PDF 1.5. Chrome's and Acrobat's
renderers are not part of the tests.

**What the layered page does poorly.**
- A page scanned as a small, low-quality JPEG can no longer get smaller and
  keeps its scan (`fallbacks: larger`). With `--pdf-edges soft` a text page is
  several times the size of the default's stencils.
- Faint pencil stays in the background at 100 dpi, so it is fainter and softer
  than on the scan, unless a straight run of it is ink.
- Grey text next to black text of the same hue may take the black (the palette
  merges inks within 24; ruled lines are kept apart).
- At halved colour resolution (4:2:0 JPEG) a coloured rule's colour bleeds into
  the black letters next to it in the scan, which the drawing does not copy, so
  such a page needs repair.
- 5 pt print and dot-matrix print read differently on the drawing often, on
  the recompressed page as well, so such pages are mostly kept layered on an
  inconclusive reading.
- A light grey 1-pixel grid goes into the background and can fail the guard's
  dark-lost measure where it crosses a word box.
- Dense code-like text: Vision changes its reading for any change of the
  pixels; the reading check then cannot tell a page whose inks changed a digit
  from one that Vision misreads on both pictures alike (Reading check above).
- Photos are stored at full resolution and quality 0.5.
- The checks are validated at 300 dpi only: their sizes in pixels scale with the
  resolution (the guard's tiles, windows, smallest marks and clusters, the
  repair grid, the colour cells), but their one-pixel tolerances (a stroke may
  be a pixel off; the 3 x 3 and 5 x 5 neighbourhoods of the word-box measures
  and of the inks' colours) do not.

## macOS permissions and packaging

| Permission | Why |
|---|---|
| Local Network | Required for background programs on recent macOS to reach LAN devices (Bonjour, eSCL, ESC/I-2) |
| Desktop folder access | Writing the PDF to `~/Desktop` |
| Notifications | Success, jam and failure messages |

What Apple documents (TN3179, "Understanding local network privacy"): launchd
daemons, programs run as root, and command-line tools run from Terminal or
SSH (with their children) are allowed local network access without asking; a
launchd agent is not, so the installed agent asks once. Outgoing TCP, UDP
unicast and every Bonjour operation need the grant. macOS records the choice
for the *responsible* code: a helper's operations count as its parent's, so
the job worker (a child of the daemon) and the engine servers need no grant
of their own. The grant tracks the program by its code signature, and Apple
recommends an Apple-issued signing identity because ad hoc signatures do not
track reliably; the main executable's UUID is also part of it. A standalone
executable that is attributed to itself may embed an Info.plist with
`NSLocalNetworkUsageDescription`; macOS does not need `NSBonjourServices` or
the multicast entitlement. From macOS 27.2 the Local Network list in System
Settings has a remove button to reset a program's grant.

Signing: a release build is signed ad hoc by the linker, and its designated
requirement is its own cdhash, so each build that changes the code is a new
program to the privacy checks, which key Files and Folders grants on that
requirement. Signing with an identity under a fixed identifier makes the
requirement the identifier and the certificate, the same for every build.
`scand install` signs the whole bundle, inside out, ad hoc by default and with
an identity when one is named or one called `scand local signing` exists (then
with the hardened runtime; README, "Signing"); it never creates one.

The login job starts `scand daemon` at login from the stable path
`/Applications/Scand.app/Contents/MacOS/scand`; macOS shows the job as Scand's
under Login Items & Extensions. The daemon checks that it can write the output
directory when it starts, so the Desktop prompt comes at start-up, not after
the first scan. Notifications are posted through `osascript`
(`src/notify.rs`), so they appear as coming from Script Editor and may need
allowing there.

## Testing (TDD)

Layers of tests:

- **Unit tests** sit beside the code in `src/**/tests.rs` (and `tests/` folders
  below `src/`). They cover the aligner (splits, merges, insertions,
  deletions), the guardrail, layout grouping, tiebreaking with fake tiers
  (candidates, picture geometry, request planning, answer parsing, the tier
  flow), the spool, the blank-side rule and show-through removal on synthetic
  JPEGs, the `scand scan` job against a fake scanner (complete, partial and
  failed scans), the daemon loop with a virtual clock and scripted discovery,
  the trigger state machine as a pure function (appear, loaded, settle, scan,
  empty, loaded again; jam and Blocked), start-up recovery of a spool
  directory, the config file, the property-list text, atomic save and
  name-collision logic (`src/publish.rs`), model-written names (`src/namegen/`)
  and the page picture encoder (`src/pageimage/tests.rs`).
- **Protocol tests.** ESC/I-2 framing and token parsing run against recorded
  byte fixtures; a fake scanner replays a recorded session transcript
  (`src/esci2/transcript.rs`). The eSCL status client runs against an
  in-process TLS server with a generated certificate: first contact pins it, a
  different certificate is refused before any request byte is sent, and bad
  replies and timeouts are errors.
- **Integration tests** are `tests/*.rs`. `engine_reader.rs` (no libtest
  harness) drives the engine readers against a fake server: the protocol, the
  trusted-path checks, the deadline and the restart rule; the batch lane's
  order, budget and stop behaviour are in `src/pipeline/tests/batch.rs`.
  `engine_real.rs` runs the real servers and models on a synthetic page and
  skips itself, with a `SKIPPED:` line, when `SANDBOX_RUNTIME` is set or
  `ENGINE_SKIP_GPU_TESTS=1`. The tests that need the real Apple Vision
  (`vision_health.rs`, `vision_page.rs`, `process_page.rs`, `crop_image.rs`)
  print `SKIPPED:` where it is unavailable, such as in the command sandbox, and
  fail under `REQUIRE_VISION=1`. `apple_name_real.rs` is ignored by default
  (`cargo test --test apple_name_real -- --ignored`). `pdf_roundtrip.rs` reads
  a written PDF's text layer and images back with `lopdf` (an independent PDF
  parser) and checks lines, words and boxes.
- **Engine tests** are in `engine/paddle/tests` and `engine/ovis/tests`:
  protocol tests against the server's frames, parity tests against reference
  dumps made with the Python implementations (they fail when the dumps or the
  model are missing, unless `ENGINE_SKIP_GPU_TESTS=1`), and `serve_gpu.rs`,
  which needs Metal.
- **PDFKit check.** `tools/pdf-text-check.swift` reads a PDF back as Preview
  would: each word's extracted string and selection bounds, then a drag from
  the first to the last word of every line, which must select exactly that
  line's words, single-spaced.
- **Examples** (`examples/*.rs`) are measuring programs for real or synthetic
  pages (`page_diag`, `pdf_images`, `guard_damage`, `showthrough`, `folds`,
  `sheetblank`, `clean_readers`, `bleed_eval`, `sample_pdf`, `page_geometry`);
  `tools/synth` makes the synthetic page sets (README).

Real hardware is not part of the automated tests: the handshake with the real
scanner's certificate, the literal loaded-feeder status and any real scan are
checked by hand with `scand probe` (README) and `scand scan`.
