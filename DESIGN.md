# scand: feeder to searchable PDF on the Desktop

Goal: the owner loads a multi-page document in the feeder of an Epson ES-C320W
scanner and turns the scanner on. With no further effort, a multi-page, OCR'd,
searchable PDF with a sensible filename appears on `~/Desktop`.

Each PDF page shows the scan image, with an invisible text layer whose words sit
exactly over the printed words. Apple Vision supplies word positions and the
text. Two local OCR models read each page as well, and a Vision word changes
only where the two models agree on a different, similar word. A hosted
language model settles the disputes that remain. Positions always come from
Vision. Whole page images stay on the Mac; a tiebreaking model sees candidate
words and pictures of the disputed lines only, and an optional file-name model
sees the first page's text (Apple's model on this Mac by default also its
picture, and the next page's text only as a fallback; see Privacy).

## Components

| Part | Language | Job |
|---|---|---|
| `scand` (working name) | Rust, one binary in the signed app `/Applications/Scand.app`, run as a login job (`LaunchAgent`) that the app registers | Finds the scanner, watches the feeder, scans over ESC/I-2, spools pages, drops blank sides, runs OCR, writes the PDF, names it, saves it to the Desktop, posts notifications |
| `Scand.app` | Swift (`bridge/scand-app`, its window; `bridge/scand-progress`, the menu bar helper) around the Rust programs | The one bundle everything ships in; its window registers the login job with `SMAppService`; its nested helper shows job progress in the menu bar |
| Vision | Rust, inside `scand`, through the `objc2` crates (Rust bindings to Apple's Objective-C frameworks). No Swift helper | Runs Vision text recognition on one page side; returns lines, **word boxes** and top-3 candidates per line |
| Local readers | Two OCR models, PaddleOCR-VL 1.8 and OvisOCR2, run either by this repository's own engines (`engine:paddle`, `engine:ovis`: separate child processes, see Local model engines) or served by LM Studio (a desktop app that runs models locally) on the Mac | Transcribe a block or a whole page blind, that is without seeing Vision's text; where two readers agree against Vision, they correct its word |
| Language model (optional) | External: Claude Code CLI, or an OpenAI-compatible endpoint (a local proxy or server, LM Studio included); for file names also Apple's language model on this Mac, through a small Swift helper program built into `scand` | Tiebreaking of disputed words, tier by tier; writing the file name (`--name-model`, Apple's model on this Mac by default) |

A LaunchAgent (here: the login job) is a per-user background program that
launchd (the macOS service manager) starts at login and keeps running in
the login session. scand's is declared inside the app and registered by it
(see Install).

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
  helper for them. The two Swift programs are the file-name bridge to Apple's
  language model that runs on this Mac (see Model-written names), which has no
  Objective-C interface, and the menu bar progress display `scand-progress`
  (see The job worker), which keeps AppKit's event loop out of both Rust
  processes.

## Stages

A spike is a short experiment that answers one question before code depends
on the answer.

| Stage | Content | Exit test |
|---|---|---|
| 0 | Spikes: trigger (Start button, feeder "loaded" value); sign-in of the hosted model from a LaunchAgent | Each spike answered and written into this document |
| 1 | End to end without text correction: daemon, trigger, ESC/I-2 scan (port of the prototype driver), spool, blank-side drop, Vision OCR, plain PDF (page JPEG plus invisible text placed from Vision word boxes), file name (the scan's date, with a model-written description when enabled), Desktop save, notification | A loaded feeder plus power-on yields a named, searchable PDF on the Desktop. **This stage alone meets the goal.** |
| 2 | Text correction: blind local readers, votes, disputes, guardrail; a hosted model breaks the ties | Ground-truth CER tests show the merge never scores worse than Vision |
| 3 | Layered PDF pages (MRC) with picture regions, a fidelity guard and a reading check | Built: a 6-page synthetic letter is 0.44 MB instead of 31 MB; a page the guard or Vision's reading finds unfaithful is repaired or stored recompressed or as received (see Page pictures) |
| 4 | Handwriting and rotated text; resolution experiments | Per the experiments below |

The current OCR evidence is one test page (a typed letter) and synthetic
pages. Build the ground-truth set before choosing defaults for the readers, the
tiebreak tiers or the input resolution.

### Status

Built, with tests:

- the trigger state machine (`src/trigger.rs`);
- the ESC/I-2 codec, session and the read-only `scand probe` (`src/esci2/`);
- Apple Vision text recognition (`src/vision.rs`);
- layout, that is blocks and reading order (`src/layout.rs`);
- the correction core (`src/correct.rs`);
- dispute tiebreaking (`src/tiebreak/`);
- the PDF writer (`src/pdf.rs`), and the page pictures it stores: layered
  pages, a re-encoded JPEG or JPEG 2000, or the scan as received, with the
  fidelity guard and the reading check
  (`src/pageimage.rs`, `src/pageimage/`; `--pdf-images`);
- `scand process` (`src/pipeline.rs`), which runs Vision, layout, readers,
  correction, tiebreaking and the PDF writer on page JPEGs;
- `scand scan` (`src/scan/`, `src/spool.rs`, `src/blank.rs`): one job from the
  feeder to a published PDF;
- `scand daemon` (`src/daemon/`, `src/escl/`, `src/discover/`,
  `src/config.rs`, `src/notify.rs`, `src/agent.rs`): Bonjour discovery,
  status polling, the trigger driver, start-up recovery, the config file, a
  notifier, the job worker that holds what jobs load and ends after an idle
  time (`src/daemon/worker.rs`, `src/daemon/process_jobs.rs`), log rotation,
  and the install, update and uninstall commands (`src/install.rs`), with
  the engines' pinned models (`models.json`, `src/models.rs`);
- both local model engines (`engine/`), and their use as readers
  (`engine:paddle`, `engine:ovis`; `src/reader/engine.rs`, the batch lane in
  `src/pipeline/lane.rs`; see Local model engines);
- model-written file names (`src/namegen/`; see Filename);
- the second pass for words Vision missed, on by default (`src/missed.rs`;
  see Words Vision missed).

Remaining:

- the first hardware runs: the observe-only daemon, one real scan, and a
  transcript fixture of that scan (the recorded replies so far come from the
  read-only probe);
- native notifications from the app bundle, if `osascript`'s prove
  insufficient;
- faster engines: speed work continues.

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

The self-signed eSCL certificate is accepted for this scanner only: it is
pinned (on first contact, or against a fingerprint the owner sets) rather than
turning off certificate checks (see The daemon).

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
6. **Scan.** Straight after the open, `STAT` (refuse to scan on any device
   error: an `ERR` or `err` token in the reply header or in its data block;
   `INFO` is not asked in this session), then `PARA` with
   `#ADFDPLX#COLC024#FMTJPG #JPGdNNN#RSMdNNN#RSSdNNN#BSZi1048576#ACQ…`:
   feeder, duplex; 24-bit colour; scanner JPEG at quality NNN; resolution;
   1 MiB block size; acquisition area 8.5 in wide. The config key
   `page_geometry` (`mac` by default, `scanner`, `none`; `scand scan
   --page-geometry`) says who places each sheet on its page. With `mac` and
   `none` the scanner's own skew correction, crop and paper-end detection are
   off, and the area is as long as `paper_size` (`letter` by default: 11 in,
   `i0003300` at 300 dpi; `legal` 14 in; `a4` 297 mm, `i0003508`: the
   rows of the page the geometry plans on that size, the paper's length
   rounded up, 2339 at 200 dpi and 7016 at 600), so every side is the
   scanner's whole frame; with `mac`
   scand then places each sheet itself (see Page geometry under Document
   flow). With `scanner` the `ADF` token, a run of four-byte codes, also
   holds the skew correction and crop flags, `#ADFDPLXSKEWCRP #COL…`, and the
   area is 14 in long: the scanner straightens and crops each side. The JPEG
   quality `NNN` is 50 unless the config key `scanner_jpeg_quality` (1 to
   100) says otherwise: `#JPGd080` for 80.
   Three diagnostic keys (and the `scand scan` options of the same names)
   change the request for feed-speed experiments; unset, the request is
   byte for byte the one above. `scanner_adf_flags` (at most 8 four-byte plain codes, none
   twice, not `DPLX`, `SKEW` or `CRP `: an uppercase letter, then uppercase
   letters or digits, then only trailing spaces, so that none can read as a
   number or `h` blob under the item grammar and swallow `#COLC024`) are
   added to the `ADF` run after the correction flags:
   `#ADFDPLXSKEWCRP PEDT#COL…`; `PEDT` (paper-end detection) only with
   `page_geometry` `scanner`, and left out otherwise. `scanner_para_extra` (at most 256 printable
   ASCII bytes of whole tokens, each `#`, three letters or digits, a value
   that decodes completely within its own token as codes, `dNNN`, `iNNNNNNN`
   and `xNNNNNNN` items and never an `h` blob; no name twice and none of
   `ADF COL FMT JPG RSM RSS BSZ ACQ`) is appended after `#ACQ`. The codec
   refuses a request that breaks these rules, and decodes the finished
   `PARA` payload again: it must give the expected tokens (the `ADF` run as
   exactly the expected codes, the extras intact after `#ACQ`). What the
   scanner does with a token other than the ones the scan request normally
   sets is unverified on the device; a plainly refused request ends the job
   before the scan starts. `scanner_idle_poll_ms` (0 to 1000, default 0) is
   the wait after an empty `IMG ` reply (below).
   Then `TRDT` to start (its reply is checked for a device error too), then
   `IMG ` repeatedly. `IMG ` tokens: `typ` names the side (A front, B back)
   and applies to the whole reply; `pst` page start (width, padding, height
   estimate); `pen` page end (width, height); `err` scanner error, which ends
   the scan at once; `atn CAN` the scanner's cancel request (the user pressed
   Stop on the scanner), which ends the scan as cancelled; `lft d000` no
   sheets left. A cancel request is answered with the ESC/I-2 `CAN ` request
   (framed like `FIN `, no payload), whose reply is read and checked for a
   device error, before `FIN ` and unlock (so the order on the wire is `CAN `,
   `FIN `, unlock). A `CAN ` the scanner refuses or does not answer is a
   warning by category (no reply bytes in the log) and changes nothing else:
   `FIN ` and unlock still follow, and the job still ends as cancelled. A
   scan that ends any other way sends no `CAN `. `STAT` spells the error token `ERR`, `IMG ` spells it `err`; both
   are checked in the reply header and in the data block. A scan is bounded
   by `ScanLimits`: two minutes' worth of polls in a row that bring no data
   and no page event at the `scanner_idle_poll_ms` wait end it as stalled,
   counting each poll as at least 10 ms (12000 polls at the default 0 ms,
   2400 at 50 ms, 120 at 1000 ms). The limit is a number of consecutive empty answers, not a
   time: its wall time depends on how fast the scanner answers. The job's own side,
   size, time and disk limits end it too (see Acquisition limits); the
   session's bound of 2000 sides is only a backstop behind them.
7. **Finish.** `FIN `, then unlock (type `0x2101`) and close. Always unlock,
   also on error. Once the lock request has been written, even partly, the
   scanner may hold our lock whatever happened to the reply, and a scanner
   left locked blocks every other client until it is power-cycled. So after
   any failure, including a failed open, the session sends `FIN ` and then
   the unlock, each once, even if `FS X` was lost or `FIN ` fails. Only a
   well-formed lock reply that refuses the lock skips this.

**The scanner's name, in a session of its own.** The published file's
"Where from" (see "The document's own metadata") names the scanner, and
nothing in a scan session says what it is: the welcome frame is five bytes
(`01 04 00 00 00`), the lock reply and the `FS X` reply are one ACK byte each,
and the eSCL status document has only the states. The `PRD` token of the
`INFO` reply does (`ES-C320W`; the reply also holds the serial number). The
scan session does not ask for it: a cosmetic attribute must not be able to fail
or slow a scan, and `INFO` sent late in a scan session (before `FIN `) has not
been tried on the real scanner. So, after the scan has returned and the scanner
is released, and only if the job has sides to publish (some were scanned, and a
scan that ended early is not under `--on-failure keep-spool`), `scand scan` and
the daemon open **a second session** on a fresh TCP connection to the same
address and port, with timeouts of their own (2 s to connect, 3 s for any read
or write), and run what `scand probe` already runs on the real scanner,
without `CAPA` and `STAT`: the welcome frame, the lock, `FS X`, `INFO` (its
head, then its data), `FIN `, the unlock, and close. Only the `PRD` token is
parsed, with `product_name` and `scanner_label`; the rest of the reply is not
read, parsed, logged or kept (the bytes are dropped as soon as the name is out
of them). The label goes into the job's manifest (`scanner`), where publishing
and recovery find it. The answer, found or not, is remembered per process and
address, so the scanner is asked at most once per process run. Any failure (no
connection, a refused lock, a session error, no product name) leaves the
attribute out and is logged once per process, in one line with no path and no
reply byte; it never changes the job's outcome, phase, exit status, warnings
or the scanner and link status the scan reported. Worst case for a hung
scanner is about eleven seconds, once. The session is not part of a
`--record` transcript. A job the daemon leaves for start-up recovery (a stop
during the scan) does not wait for the lookup, so its recovered document has
no "Where from".

Each side's data must start with the JPEG marker `FF D8`. In raw mode (not
used), rows are padded (2545 px arrived as 2560 px rows) and the stride comes
from total bytes ÷ page-end height, not from the `pst` padding field.

Double-feed detection is in `CAPA` but the prototype does not enable it. The
scanner's `CAPA` `#ADF` codes are `DPLX`, `PEDT` (paper-end detection),
`LDF ` (double-feed detection by length, in utsushi and epsonscan2),
`NSDF` (non-stop double feed, epsonscan2), `EJCT`, `CRP `, `SKEW` and
`OVSN`; it lists no `FAST`/`SLOW` and no `#QIT` (quiet mode). Its `RESA`
defaults include `#PAGd000`, `#LAMOFF `, `#eDCOFF ` and `#BSZi0065536`;
`INFO` gives `#DSZi0001536` (largest data block) and `#ADFPREF`, and no
`#JOB`. Whether `LDF ` alone turns detection on has not been tried.

## Trigger

**Primary.** The daemon browses Bonjour. When the scanner appears and eSCL
status says paper is loaded, it scans at once: the appearance delay is 0
seconds by default (`appear_settle_seconds`, `--appear-settle`). The
daemon's own first status answer counts as an appearance, so a daemon that
starts while the scanner is online and loaded scans at once too.

**More documents while the scanner stays on.** The feeder going from empty to
loaded starts the settle delay, 2 seconds by default (`settle_seconds`,
`--settle`), so the owner can finish placing the sheets; a scan follows once
the paper has stayed. If the feeder is empty again within the delay, no job
starts. Paper left in the feeder by a job that finished waits the same delay.

**Start button (spike).** Watch eSCL status and ESC/I-2 `STAT` while pressing
Start. Also check whether the scanner tries to contact the computer: Epson's
own software uses a push protocol on port 2968 (details unverified).

**Polling rules.** Poll eSCL status with short connections (one request, 5
seconds at most), only while the scanner is announced. Never hold the ESC/I-2
lock while idle: it blocks other clients.

### State machine

A pure function from (state, event) to (state, actions), so it is unit-tested
without a scanner.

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

Blocked stops a jam from causing a scan loop. Only the job ends Scanning, so a
scanner that drops off and re-announces mid-job cannot start a second job. The
eSCL values for a jam or an open cover are standard (`ScannerAdfJam`,
`ScannerAdfHatchOpen`) but not yet observed on this device.

A scanner that disappears while Blocked becomes Absent, so a power cycle with
the paper still loaded lets the machine settle and scan again. Whether a power
cycle should clear a jam is undecided (see Open questions).

### The daemon (built)

`scand daemon` (`src/daemon/`) is the loop around the state machine. Every
outside thing is injected (clock, discovery, status source, job runner,
notifier, log), so tests drive it with a virtual clock and scripted timelines.

- **Discovery.** The `mdns-sd` crate (pure Rust, no `dns-sd` child process)
  browses `_uscan._tcp`, the status service, and nothing else. The scanner's
  Bonjour name must contain `ES-C320W` (the `scanner_name` setting). Any device
  on the network can send an announcement, so only an address on the local
  network is accepted: IPv4 private or link-local, or IPv6 unique local or
  link-local (with its interface kept). Loopback, unspecified, multicast,
  public and IPv4-mapped addresses are ignored. Identical announcements are
  merged, and discovery forces at most one extra status poll a second.
  `--scanner-address IP` (config `scanner_address`, a numeric address only; no
  name is resolved) skips discovery and treats the scanner as present while
  its status answers.
- **Scan connection.** The port the scanner advertises for its scan service
  (`_scanner._tcp`) is ignored. A job connects to the numeric address on which the latest status
  poll verified the pinned certificate, on port 1865 (`esci2_port`) unless
  configured. When the announced address changes or the announcement goes, no
  job starts until the new address has proved the certificate.
- **Status polling.** `GET /eSCL/ScannerStatus` every 2 seconds while the
  scanner answers. After a failed poll the wait doubles, up to 30 seconds.
  Three failed polls in a row, or Bonjour withdrawing the announcement, send
  `ScannerDisappeared`. The first answer after absence sends
  `ScannerAppeared`; a later change of reading sends `FeederLoaded` or
  `FeederEmpty`. A started job keeps the polls on their rhythm, unless the
  diagnostic config key `status_poll_during_scan` is false: then no status
  request is made from the start of a job until its end is taken (the
  daemon cannot tell the feeding from the rest of the job, so the whole job
  counts). No poll fails and no scanner counts as gone in that time, the
  first poll after it is due at once and is an ordinary poll, and the job's
  own report of the feeder, or a fresh poll when the job is not certain of
  it, decides between Waiting, Settling and Blocked, so the missing readings
  matter not. The feeder events a poll would have sent during the job (which
  Scanning ignores anyway) do not occur.
- **Certificate.** The scanner's certificate is self-signed, so the status
  client (a separate minimal HTTPS client on `rustls`, a Rust TLS library; the
  readers' HTTP client has no TLS) pins it: it trusts the first certificate and
  holds the scanner to it afterwards, as SSH does. The first certificate is
  accepted, and its SHA-256 hash is written to the pin file (owner-only, in a
  directory made 0700) only after the scanner has also given a good status
  reply on that connection. The first pin is logged once on a line that starts
  `ENROLLED`, with the fingerprint and the address. `--observe-only` also
  prints the fingerprint the scanner presents. To avoid trusting whatever
  answers first, the owner can set `scanner_fingerprint` (64 hex digits, from
  a trusted run): first contact must then present exactly that certificate,
  so there is no trust on first use. Afterwards a different certificate fails
  the handshake before any request byte is sent. The handshake signature is
  still verified, so the peer must hold the pinned certificate's private key.
  Names, validity dates and certificate authorities are not checked. The only
  request ever sent is the status `GET`, with no redirects and no retries, and
  one 5-second deadline covers the whole request: connect, handshake and every
  read. A pin file that is a symbolic link (even a dangling one), is not a
  regular file, is malformed, or sits in a directory that others can write to
  or that another user owns is an error, never "no pin": the daemon fails
  closed and contacts nothing. To accept a replaced certificate, delete the pin
  file (and update `scanner_fingerprint` if it is set).
- **No protection for the scan itself.** ESC/I-2 is plaintext and
  unauthenticated. The pin protects only the status channel. Sending the job to
  the address on which the certificate was verified is not authentication:
  someone on the network path, or who takes over the scanner's address, can
  read the page data or replace it. Run the daemon only on a network you
  trust.
- **Settle.** The state machine knows one settle timer; the loop chooses its
  length from the event that started it. `ScannerAppeared` (the first answer
  after absence, the daemon's first answer included) waits `appear_settle`
  (default 0); `FeederLoaded` and a job that left paper wait `settle`
  (default 2 seconds). With a delay of 0 the deadline is over in the same
  pass of the loop, so the job starts there, still through Settling and
  `SettleExpired`: a job starts only from Settling on `SettleExpired`. When
  the delay is over, the machine hears `SettleExpired` only if the latest
  poll read the feeder as loaded. If the latest poll cannot say, the feeder
  is read once more at the deadline, and after that the first poll that
  reads loaded ends the wait.
- **Other feeder states.** An `AdfState` that is neither
  `ScannerAdfEmpty` nor `ScannerAdfLoaded`, or a missing one, gives no feeder
  reading. `ScannerAdfProcessing` is known and not logged. The standard
  fault values (`ScannerAdfJam`, `Mispick`, `HatchOpen`,
  `DuplexPageTooShort`, `DuplexPageTooLong`, `MultipickDetected`,
  `InputTrayFailed`, `InputTrayOverloaded`) are known and logged in plain
  words once per occurrence (`the scanner reports a paper jam in the
  feeder`): not again while the fault goes on, even through a failed poll,
  but again after a different answer or after the scanner went and came back.
  Any other token is unknown: its literal is logged once (cleaned, at most
  64 characters). None of them ever starts a scan or ends a jam. At the first answer after
  absence it counts as empty. After a job that did not end well it counts as
  paper still in the feeder, so the machine goes to Blocked.
- **Start-up recovery.** Before discovery starts, the daemon finishes the jobs
  an earlier run of the daemon left open in the spool. It runs in the
  start-up job worker, and a stop request interrupts it between jobs and between
  processing phases. A stop that arrives during recovery waits at most the
  shutdown wait for it. The rules:
  - Only jobs the daemon made (origin `daemon`) whose state is `open` are
    processed, each with the output folder, name and failure policy recorded
    in its own manifest. A job that had recorded its base name is published
    under exactly that name; one that had not gets the default name. Recovery
    never calls the file-name model. Jobs made by `scand scan`, and jobs that are `held`
    (kept by `--keep-spool` or `--on-failure keep-spool`) or `all-blank`, are
    left untouched and listed by path.
  - A job whose publish intent names a file that exists with the recorded
    SHA-256 and length is recorded as published and cleaned up. It is never
    published again. If the file is missing, the job is published again.
  - A job whose processing was begun twice without ending (the program died
    during it; the attempt count is written before each attempt) is
    quarantined: left in place, never retried automatically, and listed by
    path.
  - A job with any file the manifest does not explain (a side file it does not
    record), a recorded side that is missing, a length that differs, or a
    file that cannot be read is preserved whole and listed by path: nothing of
    it is published or deleted. Only a consistent job with no side file at all
    is removed as empty.
  - A job with no readable manifest, or a version-1 manifest (written before
    the job record existed), is left untouched and listed by path. A spool
    root or job directory that fails the trust checks is not touched at all,
    and neither is a job that another program has open right now.

  The document is marked incomplete if the scan did not finish.
  `--observe-only` skips recovery.
- **Shutdown.** `SIGTERM` or `SIGINT` stops the polling, and no new job
  starts: the stop flag is checked again just before a job is dispatched. A
  running scan is never interrupted, because a half-fed sheet is the worst
  thing to leave in the scanner. The daemon waits up to 600 seconds for the
  scan to end (`shutdown_wait_seconds`, default 600, and 600 is also the
  largest value allowed). Once the pages are on disk, the job skips processing
  and leaves the spool for the next start. After the stop flag is set, no new
  engine batch starts, and a job that has just named its document stops before
  anything is staged. The job worker, in a process group of its own (so a
  Ctrl-C at the terminal reaches only the daemon), gets the stop from the
  daemon as one `SIGTERM` and acts the same way. However the daemon returns
  (a normal end, a spent shutdown wait, an error, a crash), the worker's
  input closes, and the worker, which reads its input on a thread of its own
  from its start, takes that as the same stop (a closed input never counts
  towards the worker's own "second signal ends at once"): an idle worker
  ends at once and kills and reaps its engine servers; one that still runs a
  job finishes the scan, leaves the pages for start-up recovery, and ends,
  holding the worker lease (see The job worker) until it has. A second
  signal ends the daemon at once; the worker then sees its input close.
- **Config.** `~/Library/Application Support/scand/config.json` holds the
  settings, so the background program needs no flags. Defaults come first,
  then the file, then the flags. An unknown key or a wrong type is an error.
  The file must be a regular file (not reached through a symbolic link), owned
  by the owner, not writable by group or others, and at most 256 KiB; its
  directory must be owned by the owner and not writable by group or others.
  Otherwise it is refused, not read. It holds no secrets: reader specs name
  models, never keys. `--print-config` shows the effective settings. Besides
  the scan settings, the keys include `scanner_address`, `scanner_fingerprint`,
  `escl_port`, `esci2_port`, `scanner_name`, `pin_file`, `shutdown_wait_seconds`
  (1 to 600), `idle_unload_seconds` (0 to 3600, default 60: see The job
  worker), `workers` (1 to 64), the file-name keys `name_model`,
  `name_context`, `name_timeout_seconds` and `name_input` (see Filename), the engine keys
  `engine_dir`, `paddle_max_dpi`, `paddle_min_pixels`, `paddle_strip_lines`,
  `paddle_request_items`, `ovis_max_pixels`, `ovis_glyph_px`,
  `ovis_compact` and `ovis_spec` (see Local model
  engines) and the acquisition limits below. The daemon resolves it once, as
  it starts, and passes that snapshot to every job worker over the worker's
  pipe (a worker never reads the file), so the watcher and every worker of
  one daemon run with the same settings; a change takes effect when the
  daemon starts again, and `scand status` says when the file is newer than
  the running daemon (the daemon lock's time, see The job worker).
- **Acquisition limits.** A scan that reaches any of these stops cleanly,
  releases the scanner and keeps the sides already complete. The daemon takes
  the values from the config file; `scand scan` uses the defaults.

  | Key | Default | Limit |
  |---|---|---|
  | `max_side_mib` | 64 | the size of one side |
  | `max_job_mib` | 4096 | all side files of one job in the spool (not the rendered pages processing holds in memory, about 1.6 MiB per Letter side at 300 dpi with page geometry `mac`) |
  | `max_sides` | 400 | the number of sides (at most 9999) |
  | `scan_deadline_seconds` | 1800 | the time one acquisition may take |
  | `min_free_mib` | 1024 | free space on the spool's disk, checked before the job and at least every 16 MiB written |

  Before any side is decoded or sent to Vision, its JPEG frame header is read
  (no decoding), and a side that is more than 40,000 pixels wide or tall, or
  more than 250 megapixels in all, fails the job as a device error. The sides
  before it stay. The in-memory step after the scan is bounded by the job
  limit; a job above it fails with a clear error and keeps its spool.
- **Notifier** (`src/notify.rs`). Every notice but the failure-only ones
  goes to the log, in every mode, as a `notice:` line; each outcome a
  failure-only notice tells already has a log line of its own (the job's
  summary, the recovery's, the start-up's, the dispatch's, or the line of a
  job left for recovery, which names a failed scan's kind). What reaches
  Notification Centre, through
  `osascript` (arguments of the script's `run` handler, never script text;
  the runner reaps it on a thread of its own and kills it after 15 s), is
  the `notify` setting, resolved to three modes (`notify::notification` is
  the whole rule):
  - `"failures"`, or no `notify` key, the default for new and existing
    installations: only the failure-only notices. Each is titled `scand` and
    holds one fixed sentence chosen from the typed outcome
    (`notify::attention`), never a filtered copy of a full notice: no file
    name, page text, spool path, error message, network address or job id.
  - `true` (`--notify`): the full notices, with fixed text and the
    document's real file name, never its words (a model-written name is the
    one piece of document text it shows; the log shows `<named by model>`
    instead, see Filename), and a full notice is never on by default. An
    outcome that needs attention and has no full notice of its own also
    shows its failure-only notice: a quarantined job, a start-up that
    failed every try, a recovery that ended all blank, kept or with no
    usable side, the paused notice of a blocked feeder, and a failed job
    whose end was taken only during the stop (unless it published, whose
    full notice tells it). Where a full notice tells the outcome
    (`Published`, `Recovered`, `RecoveryFailed`, the trigger's `Trigger`,
    `VisionDamaged`), full mode shows that alone, unchanged. The sender
    marks which (`Notice::Attention`'s `covered`): `Daemon::finish` when the
    trigger step sends a shown `Trigger` or the job published, the
    recovery's `tell` when it sent `Recovered` or `RecoveryFailed`.
  - `false` (`--no-notify`): none. A file printed by version 1.0's
    `--print-config` holds `"notify": false`, which then meant the default;
    it now means none.

  The outcomes (`notify::Attention`): a job that could not start (a
  dispatch refused or failed, `NotStarted`, `Unreachable`, `Busy`; not a
  dispatch held back because the service is stopping); an incomplete PDF; all
  blank; kept by policy; no usable side; any other scan, processing or
  publication failure, a Vision timeout included; a lost worker (`lost_end`,
  whose reason starts `internal error: `, a prefix no session error has),
  whose PDF may exist; a Vision model damaged at start. A complete
  publication (a fallback name included), an empty feeder and a clean stop
  get none. One owner delivers each job's notice: `Daemon::finish`, once the
  scanner's state is known, after the trigger step (never `report`, never
  the trigger's `Notify`); it adds "Empty the feeder before reloading." when
  that step entered `Blocked` (an unknown feeder after a failure counts as
  loaded, as for the trigger). A job end the machine never heard of when the
  loop stops (still waiting for a poll, or ended within the stop wait) is told
  once, without a feeder. So is a job that the stop left for recovery after
  its scan (`JobEnd::Interrupted`) when the scan itself had failed first (a
  jam after a stored side): the worker's `end` line carries `"failed":true`
  for it, and the daemon tells "Scan did not finish. Check scand status."
  without changing the spool, the trigger or recovery; a clean pause is told
  nothing. A pure deferral (`NoDocument::Deferred` after a scan that raised
  no error) and a dispatch held back because the service is stopping
  (`Pending::Stopping`) still fail the trigger and are logged as before, as
  a `TriggerDeferred` notice no mode shows; when a deferral left the feeder
  blocked, every mode that shows notices shows "Processing paused until
  restart. Empty the feeder before reloading." instead. A deferral after a
  real scan error is a failure. At start the worker tells each recovered
  job's outcome the same way (a stopped attempt is paused, so nothing), one
  notice for the quarantined jobs of that start (none is recorded: a later
  start says it again), and `daemon/cli.rs::start_up` one notice for a
  start-up that failed every try, none per retry. A failure before the
  configuration is loaded, or the death of every process that could tell,
  is told by the log only.

  `osascript` notices come from Script Editor: macOS may ask for permission,
  Focus may hold them back, and the lock screen shows them; there is no
  action to open a PDF. scand now ships as an app bundle, but its notices
  stay on `osascript`: native notifications would need their own
  permission, action handling and lifetime design (see macOS permissions).
- **Configuration keys of the notices and the progress item.** `notify`
  takes only `true`, `false` or the exact word `"failures"`, and `progress`
  only a boolean; anything else is refused naming the key. `progress`
  (absent: on) is for the menu bar progress item of issue #2: it is read,
  printed and sent to the job worker, which observes each job's progress
  when it is on and shows it through its `scand-progress` helper (see The
  job worker; an installed `scand` has no helper yet, so it shows no item);
  it has
  no flag (the agent passes only `--log-file`). `Config::to_json` prints
  `notify` as `false`, `"failures"` or `true` and `progress` as a boolean,
  so `--print-config` and the worker's configuration read back to the same
  configuration. `install::default_config` writes neither, and every
  install and update says which notices and whether the item are on, and
  the key that changes each. Version 1.0.1 and earlier refuse both: their
  install refuses such a file as not usable, and their worker is never sent
  one (it greets with protocol 2, see The job worker). To go back, remove
  `progress` and make `notify` a boolean or remove it first; a file the
  install wrote holds neither. Nothing rewrites a configuration.
- **Log text.** A log line never holds document text. Every string that came
  off the network (an unknown `AdfState` value, a device error code, a Bonjour
  name) is written as printable ASCII, with every other byte as `\xNN`, and cut
  to at most 64 characters. The log writer also escapes every control
  character, so a CR or LF can never start a second line.
- **Log file.** With `--log-file FILE` (the agent passes
  `~/Library/Logs/scand/scand.log`; the plist names no standard output or
  error) the daemon opens the file itself as it starts, before it loads its
  configuration (`src/daemon/logfile.rs`): the folder created 0700 if
  missing and refused if it is not the owner's or others may write it; the
  file created 0600, opened without following a link and without blocking,
  and refused unless it is a regular file of the owner's with one link (a
  wider mode is narrowed); then `dup2`ed onto standard output and error. The
  daemon is the file's one writer: the job worker's standard error is a pipe
  the daemon reads line by line (lines past 64 KiB in pieces) and writes
  through the same writer, under one lock, one write per line; the engine
  servers' output reaches the log through the worker. After each line the
  daemon looks at the file's size, and past 10 MiB creates the next file
  under a temporary name, renames the file to `scand.log.1` (replacing the
  older one) and the new one to `scand.log`, and `dup2`s it onto its
  standard output and error: bounded to about 20 MiB, and no line is cut,
  interleaved or lost. A failed step moves nothing (or puts the old file
  back) and is tried again at the next line. It rotates only if its
  standard error is that very file (device and inode). A worker whose
  daemon is gone (it has a new parent) opens the file itself for its last
  lines. `scand status` shows the last lines from a bounded read of the
  file's end (64 KiB), without following a link or blocking, and only of a
  regular file.
- **Install.** `./install.sh` builds `scand` (whose `build.rs` also builds
  the Swift programs `scand-app`, `scand-progress` and `scand-apple-name`
  and copies `assets/app-icon/Scand.icns` beside it: original artwork,
  `scand.svg`, made into the `.icns` by `assets/app-icon/make-icns.sh` with
  `rsvg-convert` and `iconutil` and checked in, since the build cannot rely
  on those tools), `paddle-serve` and
  `ovis-serve`, and runs `scand install` (`src/install.rs`). Everything goes
  into one bundle, `/Applications/Scand.app` (`src/bundle.rs`):
  `Contents/MacOS/scand-app` (the main program: the window, and the
  registration), `scand` (the service, the worker and the command: the main
  program cannot be `Scand` beside it on a case-insensitive volume, and the
  service keeps the name `scand`, which Vision's compiled model is kept
  under), `scand-apple-name`, `paddle-serve`, `ovis-serve`,
  `Contents/Helpers/scand Progress.app` (the menu bar helper, its own
  `Info.plist`: `com.rungie.scand.progress`, `LSUIElement`), the login job's
  property list, the icon; and `~/Library/Application
  Support/scand/bin/scand`, a symbolic link to the service, for the
  terminal. Only `/Applications`: the menu bar trial showed that a status
  item of a program anywhere else is invisible to some users (issue #2,
  "Trial result"), so an unwritable `/Applications` stops the install, with
  no fallback and no administrator rights asked. The threat it guards
  against is accident and stale state on a one-user Mac, not another
  process of the same user (which could do anything anyway). In order: (0)
  the command lock (`~/Library/Caches/scand/.scand-command.lock`, exclusive
  `flock`, not waiting, never removed), held to the end by install (not a
  dry run) and uninstall, so the two never overlap, nor two of either; a
  second one fails at once; the self-uninstall honours it as the update
  marker. Every destructive step (a removal, the swap, an unregistration, a
  boot-out, running a program found on disk) acts only on what is proven to
  be scand's, proves it again immediately before it acts, and otherwise
  keeps the file and says so. (1) Checks that change nothing: `HOME`
  absolute (`--home` resolved once, when given); the managed folders (the
  service's folder, `bin`, `models`, the log folder) and the applications
  folder with no link on any component of their paths from `/`
  (`fsguard::no_link_components`), the managed ones the owner's and not
  writable by others, one check shared with uninstall and the
  self-uninstall; with `--home`, an applications folder that resolves to the
  real `/Applications`, or a service's folder that resolves to the one below
  the user database's home, is refused; `/Applications` writable
  (`access(W_OK)`); an installed `Scand.app` a real folder of the owner's
  holding only allowed members, no link (`bundle::check`), proven scand's
  (`bundle::prove_ours`: no link at `Contents`, `Contents/MacOS` or the main
  program, `CFBundleIdentifier` `com.rungie.scand` and `CFBundleExecutable`
  `scand-app` read from its `Info.plist`) and the one the record names with
  the same tree hash (else refused, never replaced or run); the command
  link's place absent, a link to the installed service, or the previous
  version's program (a regular file whose SHA-256 its record's
  `files.bin/scand.installed` gives), else refused; a configuration naming
  the earlier version's engine folder refused before the model step; a
  staged bundle an interrupted install left removed (member by member, see
  the removal below) only if the staging journal (`.install-staging.json`)
  names that path beside the bundle and its device and inode, and it is
  proven scand's (not in a dry run; also before an up-to-date answer); the
  built files regular executables (the main program
  and the icon required; the name helper and the progress helper optional,
  each a warning), each engine named once (an engine not given is taken
  from the installed bundle); the signing identity; launchd's state, which
  is three-valued
  (loaded, explicitly absent: `print` exit status 113 or "Could not find
  service", or unknown: anything else); unknown stops install and
  uninstall, and `status` shows it and goes on. (2) The model step: the
  engines' models are found, verified and referred to, or downloaded with
  consent (see Models under Local model engines), under the model lock; a
  failure there, a configuration that the load would refuse (read before
  the step through the load's own reading: strict UTF-8, the file and folder
  checks), or a model that the configured readers load from scand's folder
  and that is still missing stops the install with the app, the
  configuration and the service unchanged. It runs on every install, also an
  up-to-date one (a copy verified again as it was keeps its record
  untouched), and launchd is asked again after it. (3) The configuration as
  the installed service will load it (the existing file, or the default to
  be written: the engine readers, no `engine_dir`), resolved against a
  private temporary folder outside the home holding copies of the engine
  servers the app will have (made exclusively under an unpredictable name;
  on drop only the copies made are unlinked, then the folder if empty),
  standing in for its `Contents/MacOS` when the configuration names no
  `engine_dir` or names that folder (the service finds the servers beside
  its canonical executable), must load: before the up-to-date answer and in
  a dry run. One naming the engine folder an earlier version's install
  wrote (`…/scand/engines`) is refused with the fix, remove the key (also
  in step 1, so before the model step). A
  dry run provides no model, so a model its model step reports an install
  would provide (found and verified elsewhere, rebuilt from the hub cache,
  or downloaded unless `--no-download`) counts as in its default folder for
  this check, its files checked in the copy the install would refer to
  when there is one (`models::Provided`, `EngineOptions::provided`); a model
  that would still be missing makes the dry run say it would refuse. (4)
  The preflight: the bundle is made beside the installed one, exclusively,
  under a name no other process can predict
  (`.Scand.app.new-<pid>-<16 random hex>`, written to the staging journal
  before it is made and with its device and inode after; folders 0755,
  programs 0755, the rest 0644),
  signed inside out (the helper application, each program in
  `Contents/MacOS`, the outer bundle: `codesign --force --sign`, ad hoc or an
  identity's SHA-1 with `--options runtime`, under fixed identifiers) and
  verified (`codesign --verify --strict --deep`); the same configuration
  check against its `Contents/MacOS`, and no daemon but the service's may
  hold a daemon lock in any of the spool folders a live daemon or worker
  may use (the one recorded in `.installed.json`, the configured one, the
  default one), with `--home` and `--no-start` too. (5) It waits (at most
  600 s) for the worker lease in those folders to be free, stops the job
  (`launchctl bootout`, which lets a scan finish within the shutdown wait),
  waits for launchd to say it is gone (an unclear answer is not "gone"),
  waits for the lease again, and then requires that no daemon at all holds
  a daemon lock there: a scan still running is never cut off and a daemon
  started by hand is never run over; the install then registers the old
  app's job again and fails without replacing anything. The old app's open
  window is closed: `SIGTERM` only to the processes whose executable
  (`proc_pidpath`, over `proc_listallpids`; `src/procinfo.rs`) is exactly
  that bundle's `Contents/MacOS/scand-app`, waiting up to 3 s; a failure is
  a warning. (6) The installed bundle is proven again (same folder, still
  scand's, same tree) and the journal gains its device and inode; the new
  bundle is exchanged with it in one step (`renamex_np` `RENAME_SWAP`; with
  none installed, a rename that refuses to replace), so macOS sees one app
  at that path, its identifier and the Menu Bar permission and position
  keyed on it unchanged; the old bundle, now at the staged name, is kept for
  the rollback. The command link is made beside its place under an
  unpredictable name and renamed into it with `RENAME_EXCL` (scand's link or
  the previous program, checked again, moved aside under an unpredictable
  name first), and a configuration is written only if there is none
  (`engine:paddle`, `engine:ovis`; no `engine_dir`, no scanner address;
  registered for the rollback with its device and inode as soon as the file
  is made). (7) The job is registered through the new bundle's main program
  (`scand-app --register-service`, proven scand's first; it prints
  `result=<word>` and has its own 15 s watchdog; the install kills it after
  20 s and counts that as a failure), never through `open`; the job must be
  seen running with the same process a second later, and running the
  program in the bundle just installed (`job_program`: the running
  process's executable, or `launchctl print`'s `program`). Only then is the
  window opened (`open -g`, a warning if it fails). A failure after the stop
  and before the record exchanges the bundles back and removes the new one
  (only if the staged name holds the very folder made, proven scand's),
  restores the link (only over this install's own link), removes a
  configuration it wrote (only that file), boots out a service only if it
  is the job of scand's label running (or naming) the program in the bundle
  just installed and this install registered, unregisters a first install's
  job, and registers the old app's job again if its service was loaded. If
  the reverse exchange fails, nothing more is removed: the old bundle stays
  at the staged name, the error says that nothing was put back and where it
  is, the journal is cleared so no later run removes it, and the old
  service is not started. A registration waiting for the user's approval
  keeps the new version and says so. Then the record (`.installed.json`:
  what each member was made from, the tree hash of the installed bundle
  after signing, the bundle and link paths, the identity by name and SHA-1,
  and the spool folder the service runs with) is written, through a private
  temporary file synced and renamed into place (read back only as a bounded
  regular file, never through a link), and the old bundle is removed member
  by member only if it is still the folder proven before the swap with the
  same tree (else kept, and said), the old link only if still what was
  checked, then the journal; a record that cannot be written leaves the new
  version in place and running, and the install fails saying so (without
  the record the next install refuses to replace the app and `uninstall`
  keeps it). Bundle removal (`bundle::remove`) opens the bundle's parent
  from `/` with `O_NOFOLLOW` at every component, each folder below with
  `O_NOFOLLOW|O_DIRECTORY` checked against the `lstat` that listed it, and
  unlinks each allowed member by name inside its open folder
  (`unlinkat`), so a folder replaced by a link meanwhile is never followed;
  the bundle folder goes last, only if its name still holds the folder
  that was emptied. A
  second run is a no-op only if the inputs and identity match the record,
  the installed tree hashes as recorded, the link is in place, the
  configuration is there and loads as in (3), and the service runs. Each
  failure says what it left as it was: "nothing was changed" only before
  the model step and staging; after them, that the app, the configuration
  and the service were not changed, and whether the models were checked or
  provided; after the stop, that the app, the configuration and the command
  link were not replaced. A first install (no record before) that started
  the service tells the owner to stop a daemon started by hand: one of an
  earlier version holds no daemon lock, and the install does not list
  processes. Signing uses `security find-identity -v -p codesigning` (valid
  identities only) and signs with the identity's hash; an explicit identity
  must match exactly one, and a keychain that cannot be asked is an error
  then and a stated fall-back to ad hoc signing otherwise. `scand
  uninstall` takes the command lock, makes the same folder check (an app
  that is a link or another user's is refused), takes the model lock for its
  whole run (whether or not the support folder is there), looks at the
  service's locks in the same spool folders (reading only `spool_dir` from
  the configuration, and saying so when it cannot read it), refuses while a
  daemon that is not the service's holds a daemon lock, waits for the lease
  the same way, boots the job out, refuses while any daemon holds a daemon
  lock, closes the window (as above, only for an app proven installed),
  unregisters the job through the app's main program
  (`--unregister-service`, only for an app proven scand's, proven again
  just before), and removes the bundle's allowed members only if it is the
  one the record names with the same tree, proven again just before (else
  the whole app is kept and listed with why), the link only if it is
  scand's (else kept and listed), the record, and what the records prove is
  scand's in its model folder (see Models; anything else is kept and listed),
  keeping the configuration, pin, spool and logs (`--purge` removes all but
  a spool that holds jobs, the default spool's lock files only when neither
  lock is held, and the preferences domains `com.rungie.scand` and
  `com.rungie.scand.progress` through `defaults delete`, never with
  `--home`); what it keeps lists each of the spool folders that is there,
  with its jobs. `scand bundle --out DIR` makes, signs and verifies
  `DIR/Scand.app` and installs nothing. `scand status` takes no lock and shows what runs, whether the
  configuration changed after the daemon started, the models and the log's
  last lines. Locks, in this order and never the opposite: the command lock,
  the model lock (`~/Library/Caches/scand/.scand-models.lock`, by the
  install's model step and the whole uninstall), then the service's locks,
  which install and uninstall only probe (a shared `flock` that does not
  wait), never hold; the daemon, the worker and the engines take neither of
  the first two. `--home DIR` (DIR must exist) installs below another folder
  (the bundle in `DIR/Applications`) and never runs `launchctl`, `open`, the
  main program, a process signal or `defaults`; every default path derives from DIR, the
  configuration's engine readers too (the resolved configuration carries its
  home, and the `engine:` readers resolve their default model folders and
  `~/` below it, not below `$HOME`), and every hint that install, status and
  uninstall print names `--home DIR`. It selects defaults and does not
  confine the configuration: an absolute `spool_dir`, `engine_dir` or model
  folder written in it is used as written. An empty or relative home is no
  home: the resolved configuration keeps none, and an engine reader that
  needs its default model folder then says so (the engines' load check also
  takes only an absolute `HOME`). The tests use `--home` (the unit tests a
  bundle below their own home always) and a fake launchd, registration,
  window and `codesign`.
  `install.sh` gives each build `--target-dir target` (the paths it
  installs from) and clears `CDPATH`.
- **The login job.** `Scand.app/Contents/Library/LaunchAgents/com.rungie.scand.plist`
  (`src/agent.rs`; label `com.rungie.scand`, the same text as the bundle
  identifier: launchd labels and bundle identifiers are separate names, and
  `SMAppService` finds the job by the property list's name) runs
  `BundleProgram` `Contents/MacOS/scand` as `scand daemon --log-file
  ~/Library/Logs/scand/scand.log` with `AssociatedBundleIdentifiers` the
  app's, `RunAtLoad`, `KeepAlive` `{SuccessfulExit = false}` (started again
  after a crash or an error exit, not after a clean stop), `ThrottleInterval`
  30 (a daemon that cannot start is tried twice a minute), `ProcessType`
  `Interactive` (launchd's default for an agent throttles CPU and I/O, and
  the reading is work the owner waits for), `LimitLoadToSessionType` `Aqua`,
  no output paths (the daemon opens its log file itself), and `ExitTimeOut`
  630 s, the longest shutdown wait plus 30, so launchd never kills a job that
  is still releasing the scanner. The property list is in the signed bundle,
  shared by every account of the Mac, so it holds nothing of one account's:
  the daemon expands the log's `~/` with its own `HOME` (launchd expands
  nothing), and the exit timeout does not follow one account's shutdown
  wait. The app's main program registers it with `SMAppService` when it
  launches and when it is reopened (`applicationShouldHandleReopen`), and
  through `--register-service` for the installer, and repairs it
  (unregister, register) only when it is registered and launchd positively
  runs nothing (`print` shows it with a `state` and no `pid`, or says it has
  no such job: the record a deleted or replaced bundle leaves,
  `spikes/smappservice-trial`) and the default spool's worker lease is free;
  a `launchctl` that fails or prints something unreadable is "unknown", and
  nothing is repaired. It never activates itself: `open -g` leaves it in the
  background, a double-click activates it as any app.
- **Self-uninstall.** macOS does not stop a running program whose bundle is
  trashed or deleted, so the daemon watches its own bundle
  (`src/selfwatch.rs`), but only as the real installation (`Gate`): its
  canonical executable inside a bundle whose canonical path is exactly
  `/Applications/Scand.app`, whose `Info.plist` names `com.rungie.scand`,
  and which the install record names or launchd runs as scand's job in this
  process; not `--observe-only`. Anything else (a development build, a copy
  elsewhere, a `--home` install) is inert, and with `--no-start` or a
  stopped service nothing watches at all. Event-only descriptors
  (`O_EVTONLY`, close-on-exec) on the bundle folder, the service's
  executable and `Info.plist`, in a `kqueue` (`EVFILT_VNODE`: delete,
  rename, revoke) read by a thread that blocks in `kevent`; no polling. An
  event schedules one check 1 s later: `F_GETPATH` on the folder's
  descriptor, then the device and inode there, classify in place (children
  re-armed), moved (keeps running), trashed (only below the user's
  `~/.Trash`, or `.Trashes/<uid>` at the top of a volume), deleted (only
  `ENOENT` at the original path and an `F_GETPATH` that fails or names a
  path that is `ENOENT` too), unknown (a permission or I/O error, a folder
  at its path missing its executable or `Info.plist`: nothing happens) or
  replaced (another bundle with scand's identifier at the original path).
  Trashed and deleted are classified again after a 10 s settling wait
  (`SETTLE`): put back by then is in place, replaced by then is replaced.
  Trashed, deleted and replaced set the daemon's stop flag (the service
  exits for a replaced bundle or one put back after the wait, which is
  acceptable: the next open starts it): the normal stop, a scan in progress
  ending as on `SIGTERM` with its stored pages left for recovery; then the
  daemon waits, within its shutdown wait, for the worker lease (not seen to
  end: the model files are kept). Then it takes the command lock without
  waiting: contention (another install or uninstall: an update under way;
  the kernel lets it go when that ends, so it is never stale) and a lock
  that cannot be taken at all (logged as such) both mean nothing destructive
  happens. Under the lock it classifies one final time (back in place,
  moved, replaced or unknown keeps everything), asks the ownership proof
  again, then removes, with the uninstall's checks of the managed folders
  first: the command link only if still its link into that bundle (anything
  else is kept and logged), the record if it names it, and the model entries
  the records prove are scand's (its staging leftovers kept); then, for a
  bundle in the Trash proven scand's again, runs its own main program from
  there with `--unregister-service` (a new process group, at most 15 s):
  one piece of code registers and unregisters, and its `Bundle.main` is the
  bundle wherever it lies; a bundle deleted outright has no program left
  (the trial showed `unregister()` fails there), so macOS may keep a stale
  "enabled" record until the app is next opened, whose repair fixes it.
  Last, if launchd still runs the job as this process, a detached
  `launchctl bootout gui/<uid>/com.rungie.scand` (new process group), 3 s of
  grace, exit 0, the command lock still held (released only by the
  process's exit). Signals after the stop flag is set end the process at
  once (the second-signal rule), which is why the files go first.
- **Sleep and network changes.** Nothing in the daemon depends on the
  network being there: three failed status polls make the scanner gone and
  the polls back off to 30 s, so a scanner that comes back is seen within
  30 s of its first answer; a withdrawn announcement stops the polls until
  it is announced again, and `mdns-sd` looks at the Mac's addresses every
  5 s and browses again on a new one. The loop's clock is `Instant`, which
  does not run while the Mac sleeps, so nothing fires on waking but the next
  poll. A scan in progress when the network goes ends as a failed job with
  its sides kept.
  `--observe-only` runs the whole loop except the job and the spool, for a
  first look with the real scanner.

### The job worker (built)

The daemon runs every job in a second process of the same executable,
`scand worker` (`src/daemon/worker.rs`, the daemon's side in
`src/daemon/process_jobs.rs`), so that what a job loads is given back between
jobs by ending that process.

- **Why a process.** Measured with the synthetic pages: a process that had
  read six pages with Vision kept a footprint of about 85 MB 35 s after the
  last read (4 MB before): 70 MB of `malloc` memory and the model's Neural
  Engine buffers, with no recognizer or page left on the Rust side and every
  autorelease pool drained; reading again did not grow it, and no Vision call
  gives it back. A daemon that had run real jobs before this change held
  533 MB. The engine servers hold their models until they end. So
  in-process release was not possible for Vision, and a worker process was
  chosen over restarting the daemon itself after each idle period, which
  would also have lost the daemon's state (the verified address, the feeder
  reading) between jobs.
- **Lines.** One JSON object per line. The worker says `hello` first, with
  the protocol version (3); the daemon sends nothing until that hello has
  come (within 30 s) with its own version. The version follows the
  configuration the daemon sends as well as the messages: a worker reads
  that configuration strictly, so version 3 came with `progress` and
  `"notify": "failures"`, which every configuration now carries and a
  version-2 worker would refuse after its hello. A worker of another version (the
  installed program changed) is killed unread, before it touched the scanner
  or the spool: a job is refused (paper stays in the feeder), a start-up is
  `Changed`, and the daemon restarts itself. Then the daemon sends `config`
  (its resolved configuration in the file's format, and its log file), and
  then `startup` or `job` (`"addr":…`). The worker answers `ready` after its
  start-up work and `end` with the whole `JobResult`
  (`src/scan/outcome/wire.rs`, which round-trips every field) or the spool
  it left, and why it needs a fresh process, if it does. The worker writes
  its messages to a copy of the standard output it was started with and
  points its standard output at its standard error, so that nothing else it
  or a child prints can be taken for a message. A line from the worker that
  cannot be a message (longer than 4 MiB, cut short, not UTF-8, not JSON, or
  a message out of turn) ends that worker: during a job the job fails (the
  scanner's state unknown) and the daemon restarts, so start-up recovery
  finishes whatever the job left (a published document is recognised by its
  publish intent and not published again). The worker's standard error is a
  pipe the daemon relays into its log.
- **The worker lease and the daemon lock** (`src/daemon/lease.rs`, `flock`s
  on `.worker.lock` and `.daemon.lock` in the spool folder, close-on-exec
  and close-on-fork, regular files of the owner's opened without following
  a link, released by the system when the holder ends). A worker holds the
  lease from before a job contacts the scanner until its end is sent, and
  around start-up recovery; one that ends while it works holds it until the
  process has ended. A job that cannot take it within 3 s is refused before
  the scanner is contacted; a start-up worker waits for it (stop-aware)
  before recovery, so a job an earlier worker still holds (its daemon's stop
  wait ran out, or its daemon died) is finished as soon as that worker has
  ended rather than skipped as busy until the next start; `scand install`
  and `uninstall` wait for it (at most 600 s each time) before and after
  they stop the agent and refuse rather than proceed. The daemon (not
  `--observe-only`) holds the daemon lock, with its process id, while it
  runs, so a second daemon on the same spool refuses to start and the
  installer can tell another daemon from the agent's own without reading
  process lists (a daemon of an earlier version holds no such lock: a first
  install says to stop one started by hand).
- **Loading while the scan runs.** When the scanner accepts the job's
  connection (`JobHooks::scan_starts`), the worker tells each reader to get
  ready on a thread of its own (`Reader::warm_up`: an engine reader starts
  its server under its state lock, without the GPU lock, so the two engines
  load at once and a batch that comes first waits for the server instead of
  starting a second) and runs Vision's check, which loads its model. Once the
  pages are on disk (`JobHooks::before_pages`) the job waits for that check.
  A job that cannot reach the scanner loads nothing.
- **Progress observations** (`src/progress.rs`, issue #2; the progress
  display below shows them). With `progress` on, each job is one generation, begun at the job's
  own start (after the lease), and each document start-up recovery
  processes is another (not one it only keeps, holds, quarantines, cleans
  up or removes, nor at a stop). The job code reports at fixed serial
  boundaries only: connected (Scanning), each side stored (the sheet count
  recomputed with `spool::sheet_pairs` over the manifest after
  `Spool::side_ended` succeeded, through a sink wrapper the scan session
  cannot tell from the spool; once any side's end failed it rises no more
  in that scan, because the spool may already have marked that side
  complete in memory), feeding ended with sides to process (Reading,
  not for a scan the failure policy only keeps), a resumed document opened
  (Reading, its sheets counted from the reopened manifest), the blank check
  begun and the pages it kept (the count turns from sheets to pages), the
  name model about to be asked (Saving; never for a resumed document), and
  the PDF about to be built. A snapshot holds typed fields only (generation,
  sequence, live or resumed, step, a nonzero sheet or page count, the start
  on the monotonic clock, and on the last one the outcome and frozen elapsed
  time): no name, path, title or text fits in it; the words shown are the
  display's. The worker ends each generation with its outcome (only if
  something was shown) and seals it before it sends the job's end. The
  production sink, `progress::Latest`, keeps only the latest live snapshot
  and, apart from it, the last snapshot of the generation that ended. A job
  never waits for its consumer, not even on a lock: a snapshot is stored as
  atomic words under a version counter, which the consumer reads and claims
  with atomic operations only, and the consumer's one thread is woken by an
  unpark after an event count rises (a seal or a new generation wakes it as
  a snapshot does, and one that came since its last look is never slept
  through). It refuses whatever is stale for the producer's own high-water
  mark per generation (an older sequence, anything after the terminal, any
  generation but the newest begun), whatever the slot holds at the time,
  and gives nothing live of a sealed or superseded generation. With
  `progress` off nothing is observed. The scanner's commands, the spool and
  the PDF are the same either way.
- **Progress display** (`src/progress/display.rs`, `src/progress/wire.rs`,
  `bridge/scand-progress/main.swift`). With `progress` on the worker runs
  one supervisor thread (none with it off; if it cannot start, jobs run
  without it). It blocks only in `Latest::wait`, in a helper's start and in
  bounded waits for a helper to end, so no job, end or ready line waits for
  it. It never writes the log itself: its few fixed diagnostics go, without
  waiting, to a queue of at most 16 (more are dropped) that a thread of its
  own writes to the log. Each generation with something live to show gets
  its own `scand-progress`, after the previous one is retired (pipe closed,
  `SIGTERM`, 1 s, then `SIGKILL` and a 1 s reap), and none for a generation
  already sealed or one that only has a result. A newer generation begun
  retires the previous helper at once, even before it shows anything (its
  5 s grace ends there). Snapshots go as versioned JSON lines (`"v":1`,
  typed fields only, at most 512 bytes, so a write is atomic) on a
  nonblocking pipe, each made when it is written; on a full pipe only the
  newest is kept and retried after 500 ms. The end is written and the pipe
  closed (closed alone if it cannot be written, or if the generation was
  sealed without one); the helper then has its 5 s open-menu grace and a 2 s
  allowance before it is killed. A helper's exit wakes the supervisor (a
  thread per helper waits for it with `waitid(WNOWAIT)`), so one that
  crashes while nothing else happens is reaped at once. A helper that
  cannot start, breaks its pipe or ends with its pipe open costs its
  generation the item (one log line), not the next. The worker's end waits
  for the display at most 1 s in all: one attempt without waiting to write
  a terminal not yet written, the pipe closed, half the time left for the
  helper to go on its own, `SIGTERM` for half of the rest, then `SIGKILL`;
  a supervisor still busy then (a start that stalls) is left behind, and
  the helper it may yet start is killed by the shutdown's registry or ends
  at the end of its input, which the worker's exit closes. It is looked for only
  at `Contents/Helpers/scand Progress.app/Contents/MacOS/scand-progress` in
  the worker's application bundle, else beside the executable (a
  development build; `build.rs` places it there, deployment target macOS
  14, the bounce from 15, needing the macOS 15 SDK, `SCAND_SKIP_PROGRESS_HELPER`
  and `SCAND_PROGRESS_HELPER` as for the name helper), never on `PATH`; with
  the same file checks as the name helper, no arguments, only `PATH` and
  `HOME`, working directory `/`, output and errors discarded, its own
  process group registered with the shutdown (the self-replacement's
  `exec` and the worker's exit kill and reap it) without holding the
  registry's lock across its spawn, so a stalled start holds up no engine
  server's or name helper's start and not the shutdown (a helper whose
  spawn was under way when the shutdown ran is killed as its spawn
  returns), and only its stdin pipe (`src/child_fds.rs`; the writing end is
  close-on-exec). The daemon's `reap_all` knows nothing of it. Not
  isolated beyond this: the helper is `scand`'s own program in its bundle,
  run as the same user. A helper the self-replacement killed but the
  kernel did not release within the kill wait stays a zombie until the new
  worker image exits. The helper is an accessory AppKit
  program: one status item (autosave name `ScandJobProgress`, VoiceOver
  label "scand progress", no program name on or under the icon), the stage's
  SF Symbol at 18 pt in a click-transparent image view inside the standard
  button, bouncing continuously on macOS 15 and later unless Reduce Motion
  is on, and an ordinary menu of the stage, the count, the elapsed time and
  the step (with a "Still …" line after a minute in one Reading or Saving
  step). It reads its input off the main thread and applies only the latest
  line; a bad line ends the display; the end of input without a result
  removes the item at once, even with the menu open.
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
  own: a job of hundreds of pages, or a recovery of several, legitimately
  takes many minutes, and no fixed limit could tell that from a hang; their
  steps are bounded where they wait on something outside (the scan by
  `scan_deadline_seconds`, each Vision read by its watchdog, each reader
  request by `reader_timeout_seconds`). Before the daemon executes itself
  again it closes every worker's input, waits at most 10 s, kills the ones
  still there (no job runs then) and reaps them all.
- **Hand-over.** Every decision about the worker is taken on the daemon's
  loop thread, so they are ordered: the worker is released only while no
  job runs and none has for the idle time, and releasing moves it out of the
  current slot in the same step; a job goes to the current worker, or to a
  new one when there is none, so a job never goes to a worker being
  released. A job within the idle time reuses the worker; one that comes as
  it is released gets a new worker while the old one ends. A worker that
  ended while idle is dropped and replaced by the next job; one whose input
  is gone at dispatch is replaced once; one that ends during a job gives a
  failed job (scanner state unknown, so the daemon polls) and makes the
  daemon restart once the job is reported, so start-up recovery finishes its
  pages.
- **Start-up.** The daemon's first worker is sent `startup`: it takes the
  worker lease (waiting for an earlier worker, see above), checks Vision with
  the repairs (a repair restarts the worker, which says hello again and is
  sent its configuration and `startup` again) and runs start-up recovery
  before discovery starts, then stays as the job worker until the idle time
  has passed.
- **Measured** (`src/daemon/measure.rs`, ignored by default: the real
  daemon, Vision and both engines against a TLS status server and an ESC/I-2
  server on loopback serving six synthetic 300 dpi pages, one side every
  4 s, idle time 20 s; M3 Max, 2026-12-12, after the merge of the service
  and the pinned models: the programs and models installed with `scand
  install --home` into a scratch home whose LM Studio folder held APFS
  clones of the pinned files, so the engines loaded from their default
  model folder with the load-time check; the pages are `page_letter`,
  `page_dense`, `page_codes`, `page_small`, `page_table` and `page_ids` of
  `engine/ovis/ref/fixtures`):

  | Job | Scan | Scan end to PDF | Scan start to PDF |
  |---|---|---|---|
  | 1, after the release (nothing loaded) | 26.7 s | 23.6 s | 50.3 s |
  | 2, within the idle time (all loaded) | 26.6 s | 23.8 s | 50.4 s |
  | 3, after the release | 26.7 s | 23.4 s | 50.1 s |
  | 4, all loaded | 26.7 s | 23.9 s | 50.6 s |
  | 5, paper loaded as the worker was released | 26.7 s | 23.7 s | 50.4 s |

  The first job after the release was no slower than one with everything
  loaded: the engine servers, load-time check included, were ready 0.17 to
  0.38 s and Vision 0.59 to 0.61 s after the scan began, all inside the
  27 s scan (the check itself costs about 45 µs per model). Job 5 started
  just after the release in a new worker and published normally. Memory
  (footprint, resident): the daemon alone while idle 2.8 MB (10 MB resident)
  before any job and 3.1 MB (11 MB) after each release; with the worker
  loaded between jobs, the worker 836 MB (921 MB resident), `ovis-serve`
  254 MB, `paddle-serve` 213 MB; peaks during a job 0.95 to 1.09 GB, 3.1 GB
  and 1.4 GB.
  The engines read their weights from files the system had cached; after a
  long idle on a busy Mac a first load may also read them from disk.

None of this has run against the real scanner yet: the certificate handshake
(tested against an in-process TLS server with a generated certificate), the
literal `AdfState` for a loaded feeder, and any real scan are unverified.

## Document flow

One job per feeder load:

1. **Scan** all sheets duplex as scanner-native JPEG.
2. **Spool.** Write each side to a spool directory as soon as it arrives,
   before any OCR (see Spool). Sides are numbered in the order the scanner
   starts them, so page order is fixed.
   **Page geometry** (`page_geometry` `mac`, the default): each sheet is
   placed on its page before anything reads it (see Page geometry).
3. **Drop blank sides** (see Blank sides).
4. **Vision pass** on each side, then **bleed-through** (`remove` by default;
   `keep` skips it): remove the words that are the other side of the sheet
   showing through the paper, and paint them out of what the readers see
   (see Bleed-through of the other side);
   then **layout**: group the side's lines into blocks in reading order.
5. **Text correction:** the local readers, the correction core, and
   tiebreaking of the disputes that remain (see Per-page OCR).
6. **Assemble** one PDF in page order.
7. **Name** it (see Filename). The base name and where it came from are
   recorded in the manifest before anything is staged.
8. **Save.** Write to a hidden temporary file in `~/Desktop` (unique name made
   from the job id, never from the document's name; owner-only, created
   exclusively), then rename it to the final name. Never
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
10. **Clean up.** Delete the spool only after the PDF is safely on the Desktop:
    the output folder's entry is flushed to disk, then the manifest says
    `published`, and only then are the job's files removed. If the folder
    cannot be flushed or the publication cannot be recorded, the spool stays.

### Spool (built)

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
  kept page as it reads upright, for the model (Model-written names). Deleted when naming ends; a leftover of a
  crash is deleted when the job is reopened, and cleanup counts it as the
  job's own.
- `manifest.json`, rewritten atomically (temporary file, `fsync`, rename)
  whenever it changes. Version 2 holds: the job id, start time and scan
  parameters; the job record, that is who made the job (`daemon` or
  `manual`), the output folder and name, the `--on-failure` policy and the
  keep-spool flag; the job's phase (`scanning`, `scanned` or `failed`) and
  failure kind; the job's state (`open`, or the end states `held`,
  `all-blank` and `published`); the number of processing attempts that have
  not ended; the document's base name and its source (`explicit`, `model` or
  `default`), recorded before anything is staged; the publish intent (the name
  about to be taken, and the PDF's SHA-256 and length); the published path once
  there is one; and per side its number, sheet, face (front or back), size,
  `complete`, `blank` and `show_through` (dropped as blank apart from
  show-through; written only when set, and read as `false` where it is
  absent). Each processing attempt sets both drop flags of every side from
  its own verdicts, so a flag an attempt that died or was deferred left
  does not outlive a verdict that changed. The manifest is read with a
  bound (`MAX_MANIFEST_BYTES`, 2,370,848 bytes) that covers 9,999 sides with
  every field at its widest, and a write that would pass it is refused, so
  every job the spool can hold can be reopened. It holds counts and kinds only, never page text, with
  one exception: a model-written file name, which appears in the base name, the
  publish intent and the published path. A side's file name is never stored: it
  is derived from the side's number.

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
manifest written before they existed reads as `scanner` (and Letter), so a
job scanned then is processed as it was then.

### Page geometry (built)

With `page_geometry` `mac` (the default) the scanner returns its whole frame
for every side (no deskew, crop or paper-end detection; the frame is as long
as `paper_size`), and scand places each sheet itself (`src/geometry.rs`, the
rule; `src/pipeline/place.rs`, the step). Once the scan is over, before the
blank check, the two faces of each sheet that pairs
(`spool::sheet_pairs`; any other side alone) are decoded, planned together
(`geometry::plan_sheet`, with `paper_size` as the size class) and each face
rendered onto its page (`geometry::render`), a few sheets at a time on up to
4 threads (about 140 MB each at 300 dpi). Unless blank sides are kept
(`--blank-threshold 0`), a sheet with both faces then gets its joint blank
decision (Blank sides) on the same thread, from the frames decoded for the
placement and the plan, once both pages are rendered (with the
show-through removal, about 560 MB more per sheet: the job's peak on five
to ten Letter sheets at 300 dpi was 1.8 to 2.1 GB); it fails alone (a
panic in it included), never the placement. The rendered page, encoded
again as a JPEG at quality 0.95 (`ImageIO`'s scale, the quality of the
crops sent to the readers), is the page from then on: the upright turn
(`orient`, applied to the placed page), the page pictures, the blank
check's pixel rule, Vision and the readers read it, unless the face's
show-through was removed (below: they all then read the cleaned page,
which has exactly its geometry); the text layer is in its pixels. It is held
in memory from placement until the PDF is written (about 1.6 MiB per Letter
side at 300 dpi for ordinary pages; a side whose show-through was removed
also holds its cleaned page and that page's picture, on the ten-sheet set
2.3 to 3.8 MB and 0.7 to 1.0 MB; a side dropped as blank lets go of them
at once), outside the job's byte limit, which counts the spool's side files
only; it is made again when a job is processed again (start-up recovery).
Placement checks the daemon's stop flag before each chunk of sheets, before
every side file it reads and after each chunk; a stop ends the step and the
job is deferred. One line per sheet says its sides, the page's size class
(or `natural`), what the page contains (`paper`, `frame`, `natural`), the
angle, the reduction and each face's padding rows; numbers only.

The page contains every pixel of the frame that is not the backing (nor
padding or its transition, see the rule), but the frame is only as long as
`paper_size`: a sheet longer than the selected size is cut off by the
scanner at that length, before scand sees it. On a sheet shorter than the
paper size (a half-size sheet) the scanner's backing shows on the page
below the paper. The joint blank decision of a duplex sheet (Blank sides)
does not count the backing the plan verified (`Cover::Backing`), so a blank
back of such a sheet can be dropped; a side judged alone is judged on the
placed page as it is, and its blank back is no candidate and is kept.

The PDF page is the plan's page at the scan resolution: exactly 612 x 792 pt
for Letter, 612 x 1008 pt for Legal, and for A4 the nearest whole pixels
(2480 x 3508 at 300 dpi, 595.2 x 841.92 pt). A page whose picture is stored
as received (`--pdf-images original`, or a fallback of the fidelity guard)
embeds the scanner's JPEG unchanged (its bytes as received) but places and
clips it by the page map: it is drawn through the plan's map composed with
the page's upright turn, clipped to the page, over the page filled with the
plan's paper colour (as the rendered page is where no frame pixel lands)
(`PdfWriter::add_placed_page`); the guard's size test compares a picture
with that JPEG. A page whose show-through was removed is stored as its
cleaned page's picture instead, no larger than that JPEG (Show-through
removed), and the size test compares with that picture. The drawing matrix (unit square to points) need only be
finite and invertible; the cap on scale applies to the pixel map. If the
writer refuses a placement anyway, the rendered page is written in its place
and counted and said as a replaced picture. Each placed side is bound to
the SHA-256 of the side file it was placed from; when the PDF is built the
file is read again, and if its bytes changed the job fails and keeps its
spool, as for a side file whose length changed. Every other picture is made
from the rendered page. A sheet that cannot be planned or rendered is
logged and processed as scanned, as with `none`; the job never fails for
it. `scand process --page-geometry mac` runs the same step on a folder of
frames (`--duplex` pairs them).

With `scanner` the scanner straightens and crops each side (14 in area) and
nothing more is done; with `none` the frames are read as they are.

### Show-through removed (built, with `bleed_through` `remove`)

**What.** With `--bleed-through remove` (the default) each duplex sheet with
both faces gets, per face, a page with the other face's show-through lifted
to the paper (`src/showthrough.rs`), and every reader reads that page
(`Job::page_bytes`): the blank check (the joint decision, the production
pixel rule and Vision), the per-side show-through check, the bleed-through
step, the page and block readers (`engine:paddle`, `engine:ovis` and any
other), the missed-words stage, the dispute tiebreaker and the name model.
The PDF's picture is made from that cleaned page too (placed under `mac`,
turned upright as it was read), at every `pdf_images` level: the visible
page has the show-through removed, and the words lie on it where they lie
on the page read. The lifted pixels are encoded twice
(`place::CleanPage`): at quality 0.95 for the readers, and as the page's
picture stored as received at the highest quality whose file is no larger
than the scanner's JPEG of that side (`place::picture_jpeg`: the 0.95 file
when it fits, else at most four encodes bisecting the quality between 0
and 0.8, first at 0.4, keeping the best that fits, or the smallest made if
none does). A rate rule rather than the scanner's quality number: that
number is on the scanner's scale, not `ImageIO`'s (on the ten-sheet set
the cleaned pages at `ImageIO`'s 0.5 are 1.26 to 1.38 times the scanner's
JPEGs at its 50), and a
file handed to `scand process` does not say it. With `original` a cleaned
page is stored as that picture, drawn pixel for pixel over the whole page
(`Original::page_picture`; the scanner's JPEG still shows the
show-through); a face the removal does not change, or a sheet whose
removal failed, keeps the scanner's JPEG (placed: drawn through the
placement). With `layered` and `recompressed` the picture is encoded from
the 0.95 page's decoded pixels and the fidelity guard compares it with
that page, as for any page; the picture stored as received is its size
test and its fallback, so a cleaned page never costs more than the
scanner's JPEG it replaces. On the ten-sheet set (18 of 20 sides cleaned,
300 dpi) the pictures came to 0.84 to 1.00 times their scanner's JPEGs.
`--bleed-through keep` removes nothing: no pixel and no word. Simplex
pages and sides whose other face is missing are read as scanned; so is
`scand process` without `--duplex`.

**Where it runs.** In the joint decision (Blank sides,
`sheetblank::judge_and_clean`), which judges the cleaned pages: the two
frames as scanned, with the panels between the folds across the feed that
the decision finds (`showthrough::panels`). Under `mac` it runs in the
placement thread before the decision counts; each changed face's frame is
lifted in place and rendered through
the plan once more (`geometry::render_edited`, with a proof of the frame's
fingerprint taken before it changed), the two faces side by side. A sheet
not placed gets it where the blank check decodes it for the decision
(`joint::judge_pairs`), or, with no blank check (`--blank-threshold 0`), in
a step of its own (`Job::clean_unplaced`, `place::clean_pair`); `scand
process --duplex` does the same. A failed removal (including a failure to
encode either reader page) invalidates the joint decision: both faces
are kept and read as scanned. When either face is lifted, both source
files are bound by SHA-256, even for an unplaced sheet whose other face
wasn't itself lifted. One line
per sheet: where its map came from (sheet fit, global shift or the
scanner's constants; how many panels had a fit of their own), the matches
and their residual, each face's strength, pixels and levels lifted, the
times; or why nothing was removed:

```
show-through: sheet 1 (sides 1 and 2): sheet fit (94 matches, 94 kept, residual 0.46 px), 2 of 3 panels on their own fit; strength front 4.591, back 0.093; pixels lifted: front 0, back 214616; levels: front 0, back 2582657; 1834 + 91 ms
```

(the front's other face is blank: its fit is no show-through, and nothing
of it is lifted).

**Rule.**

The method is the measuring program's of 2026-12-14 whose "careful"
output was approved; on the quality-50 ten-sheet set the port gives the
same pixels (luma `round(0.299 r + 0.587 g + 0.114 b + lift)`) to one
level, the lift rounded to whole levels in the port (every patch match,
weight and fitted pixel count identical), on the 18 sides where it lifts
(rule 6 below leaves the other two as scanned). All in the scanner's
frames, before any straightening, the back mirrored.

1. *Registration* (`showthrough/register.rs`). A global shift on rasters
   reduced 8 times (12 reduced pixels each way); patches of 256 pixels
   every 128, matched about it coarse (reduced 4 times, 4 each way, the
   peak leading the best 2 or more away by 0.05) and fine (4 pixels each
   way, a sub-pixel parabola, the peak inside the search and at least
   0.20 normalised correlation), in both directions pooled (each face's
   print against the other's ghost; the target's own ink over 50 levels,
   and 2 pixels round it, taken out). The shifts are fitted per axis as
   `a0 + a1 x + a2 y` about the frame's centre, four rounds dropping
   matches beyond three robust deviations (at least 0.75 pixel).
   An affine fit needs 6 matches left after clipping, spanning at least
   half a patch stride (64 pixels) on each axis. A single row of reversed
   matches can otherwise collapse the whole panel onto that row. Without
   support use the global shift, and without one (a flat frame) the
   scanner's measured constants (+1.05 pixels across and -6.5 along at
   300 dpi, +9.0 and -4.5 at 200).
2. *Panels.* Each panel between folds across the feed uses the matches
   wholly inside it. Its rows use that fit if it has the same support;
   other rows use the sheet's map.
3. *Prediction* (`showthrough/transfer.rs`). The other face's relative
   darkness `(paper - luma) / paper`, kept within 2 pixels (at 300 dpi)
   of its print (over a quarter of its paper), carried through the map,
   blurred by Gaussians of 0.75, 1.5, 3, 6 and 12 pixels (at 300 dpi);
   the face's relative darkness is fitted as their weighted sum and an
   intercept by least squares over its usable paper (40 pixels in from
   the frame, both papers over 170, not white) away from its own ink
   (over a fifth of its paper, or over 8 % where no print is near, and 3
   pixels round it), then twice more away from where the last fit left
   more than six bare-paper deviations or a third of the paper (2 pixels
   round it). The ghost `P` is the fit less its intercept, in levels of
   the local paper. The five blurred planes are made a band of 64 rows at
   a time in each of the fit's passes, never whole.
4. *Paper.* The local paper level: the 80th percentile of the levels in
   (130, 253.5) of each square of 64 pixels (200 such pixels or the
   median of the squares that have them), the median of the 3 x 3 squares
   round it, interpolated between square centres.
5. *Careful lift.* With `D` the pixel's darkness under its paper: lifted
   by `min(1.5 P + 3, D)` where `P >= 1` and `D <= 1.5 P + 15`, else not
   at all. Even a plausible fit can predict a large lift over dense bars.
   Leave definite print (`D >= 60`) alone, and its rim (`D > 50` with
   two or more pixels at least 60 levels under the centre's paper in the
   surrounding 5 by 5). A faint mark within the gate can lose up to the
   ghost's lift (synthetic pencil at 215 on paper 238 over a ghost: 135 to
   248 of its 760 pixels lifted, by up to 14 to 31 levels; a signature at
   155, a tick, a stamp outline, a ruled line and pencil at 175, over
   text or striped print of pitch 4 and 6 at strength 0.07 and 0.12: not a
   pixel changed).
6. *No ghost without show-through* (`Fit::plausible`). A face whose fit is
   no show-through (the weights' sum 0 or less or over 0.25, or any weight
   outside ±0.25) is not lifted at all. On the seven measured sets the
   82 accepted fits had strength 0.007 to 0.094 with no weight over
   0.19. The other 20 (blank or nearly blank partner) fitted
   -0.58 to 9.8 (weights up to 13, from the other face's specks and
   creases) and the careful lift took their own print by up to 212 levels
   (up to 67,885 pixels 30 % under the paper on a side).
7. *Colour.* Leave strong colour alone (at least 77 levels between the
   highest and lowest channel, over 30 % of the full range). Else add
   the lift to each channel, saturating at 255. The decision measures
   the luma of those clipped channels, not the luma plus the lift.

**Measured** (2026-12-16; `examples/showthrough.rs` for the maps, fits
and pictures, `examples/clean_readers.rs` for Vision on the pages placed
as the job places them, as scanned and cleaned; seven real sets, 51
duplex sheets: the ten-sheet sets at quality 50 and 95 at 300 dpi and
quality 95 at 200 dpi, three folded sets and one flat set). Every sheet
was registered by its own fit (49 to 442 matches; residual 0.22 to 0.71
pixel); none fell back to the global shift or the constants. Of 118
panels, 101 had a fit of their own (residual 0.17 to 0.67 pixel, the
sheet's map over the same matches 0.29 to 2.02); on the real sets the
panel maps changed the leftover ghost by under 0.1 % of a face's visible
pixels either way, on a synthetic sheet slipped 3 pixels at a fold they
took the ghost the sheet's map left (270 pixels) to none. Faces with
print behind them fitted strengths of 0.007 to 0.094. Vision's words:
16,787 as scanned, 16,758 cleaned; of the words lost, 109 lay where the
other face has a word (the ghost's place, carried through the mirror and
the plan), the 16 others had their print unchanged (no pixel changed on
10, the paper round the print lifted by at most 23 levels on 6, the
strokes as before): Vision read the same print differently. Pixels 30 %
or more under the paper that changed on any frame: none. True blank
sides: Vision read no word cleaned on 16 of 18 (the quality-95 sets' side
3 went from 9 and 12 words to none, a folded back from 6 to none); on two
folded backs it reads words of a soaked-through pen ghost the gate leaves
(0 to 9 words, 6 to 8). The removal itself took 0.72 to 0.92 s a 300 dpi
sheet and 0.32 s at 200 dpi on 16 cores alone (registration about 0.3 s,
each face's fit and lift about 0.21 s); in the job (4 sheets at once) the
decision with it took 0.9 to 2.6 s a sheet, the placement step 3.5 to
8.0 s a set (0.8 to 2.3 s before), and the job's peak memory was 1.84 to
2.14 GB (1.2 to 1.5 before).

**What it cannot do.** A ghost darker than `1.5 P + 15` (soaked-through
pen ink along a fold, a ghost stronger in a band than the face's single
fit, JPEG noise on a ghost at quality 50) is not touched: on six of the
nine real true blank sides the blank rule keeps, 79 to 99 % of the dark
cells left lie over the other face's print (on the other three, creases,
a curled corner's shadow and a dog-ear). A ghost darker than a fifth of the paper
everywhere is own ink to the fit, which then predicts too little. A faint
mark lying over a predicted ghost and within the gate loses up to the
ghost's lift.

### Blank sides (built)

**Duplex sheets: the joint decision** (`src/sheetblank.rs`, wired in
`scan/job.rs`, `Job::judge_sheets`, and `scan/job/joint.rs`). Each sheet
whose front and back pair (`spool::sheet_pairs`) and both completed is
judged as one, on the pages the readers read (with `bleed_through`
`remove` each face with the other face's show-through removed, above; the
removal and the decision come from one call, `judge_and_clean`): the blank
rule below, on a thumbnail of each face made from the scanner's frame
(through the plan with `page_geometry` `mac`, else the whole frame), with
its dark pixels split by cause (on verified backing, `mac` only; by a
crease; the remainder), and no stroke (a dark group of the remainder 3 mm
or longer) allowed. A candidate also needs its remainder under the limit
and fewer than three strongly coloured frame pixels: two can be a JPEG
speck, but both grey thumbnails can miss an entire saturated yellow
stroke. This veto changes no counts. A blank verdict
is necessary to drop the face and never sufficient: the
decision can only add drops of faces the per-side check kept solely for
dark pixels it explains (backing, crease), never one kept for marks of its
own or for words Vision read that are not confirmed as show-through
(`scan/job/joint.rs`). In order:

1. *Decision.* A face the decision does not call blank is kept.
2. *Production count.* The per-side pixel rule on the same page (the
   cleaned page where one was made, else the placed page with `mac`, else
   the side file) counts its dark pixels; less the pixels the decision
   explained, they must be under the limit both as that rule's own
   fraction of its interior and under the decision's limit. This keeps
   what the production thumbnail
   sees and the decision's luma does not (a stamp in RGB 235,166,236 on
   paper 238: luma 195, above 80 % of the paper, but dark to the
   production grey; the regression test's back counts 53 to the decision
   and 9216 to the production rule). A page that is not paper to it, or a
   rule that could not run (warned), keeps the face.
3. *Vision,* in the per-side modes and with the per-side logic, on the
   same page (the show-through check reads the same pages, its verdict
   bound to the bytes Vision read and the pixel rule judged). `pixels`:
   none. `ocr`, or `show-through` with `--bleed-through keep`: any word
   keeps the face. `show-through` with `--bleed-through remove`: Vision
   reads the face and its other face (that page goes to the pipeline
   anyway); no words lets it go; with words, the per-side show-through
   check (`Job::check_sheet`, below) runs on the sheet, and the face goes
   only if some words are confirmed bleed-through and the own-mark guard
   finds nothing (ink left on the painted page is no veto here: step 2
   measured it against the decision's explanations), and only under that
   check's partner rule (`show_through::drops`: not when its other face is
   dropped, is confirmed too, or is clean to that check). A face Vision
   could not read stays.
4. *Bytes.* Each decision is bound to the SHA-256 of both side files it
   judged (as read for the placement under `mac`, or for the decision);
   just before a drop is committed both files are read again, a placed
   face's file must still be the bytes it was placed from, and a page
   Vision read of either face must be the page now; otherwise neither face
   is dropped (a warning), and the pipeline meets the changed file as it
   meets any other.

A face dropped that the plain rule keeps on its page as scanned (blank
only once its show-through was removed) is recorded as blank apart from
show-through (`show_through` in the manifest and the result), any other as
blank. With `mac` the decision is made in the placement step (Page
geometry) from the frames and plan it already holds; a sheet not placed
(`scanner`, `none`, or a placement that failed) has its two side files
read and decoded once each in the blank check, a sheet at a time on up to
4 threads under the pixel test's admission (1 GiB of decode memory and 256
MiB of file bytes; a sheet weighs both frames' decodes, their RGBA copies
and 40 bytes a pixel a face for the removal's and the decision's planes,
about 810 MB for a Letter sheet at 300 dpi, so one at a time); its sides'
own pixel rule is taken from the same decodes, and again from the cleaned
page of a face the removal changes. Its time with the removal: 0.8 to 0.9
s a 300 dpi Letter sheet alone (the removal 0.7 to 0.8 s of it; 0.08 to
0.12 s without), 0.9 to 2.6 s in the job's placement threads (4 sheets at
once). A failed decision (different frame sizes, resolution outside 100
to 1200 dpi, a mismatched plan, read or decode failure, panic) keeps
both faces and logs the reason. Unplaced inputs below the cleaner's
minimum size use the separate per-side check. Each face
gets one line with the breakdown (thumbnail pixels: counted, backing and
of it the paper's edge beside it, crease, remainder with what the
whole-mark rule gave back of each cause, the limit), the verdict, whether
the plain rule on the same thumbnail agrees and what it says of the page
as scanned, the production count (its dark pixels and how many the
decision does not explain), Vision's word count where it read it, the
show-through check's confirmed words and guard where it ran, and why it
was kept or dropped, naming the protection that kept a face the decision
calls blank; the sheet's line gives the folds found and the time; numbers
only (`Decided::joint_line`).

With real Vision (`scan::job::tests::joint::real_sheets`,
`SCAND_JOINT_REAL_VISION=1`, `mac` on Letter, `show-through`,
2026-12-16) the job dropped folded set A side 6, B side 2 (blank apart
from show-through), C none, the flat set sides 2, 6 and 10, the
quality-95 ten-sheet set sides 3 and 18, the quality-50 and quality-75
sets none; no
printed side and none of the nearly blank sides that must stay (A2, B10,
C9, flat 4, 8, 12: remainders 1269, 1283, 1269, 2215, 1630, 632; the
least of any printed side per set 632 to 11,697). The true blanks kept
are not blank to the decision: the quality-50 set's sides 3 and 18
(remainders 354, 214), quality-75 sides 3 and 18 (363, 229), A4 and A10
(490, 568), B6 and B8 (354, 669), C1, C3 and C7 (1126, 143, 417).
In the remaining dark cells on A4, B8 and C7 the median ratio of measured
darkness to prediction is 5.4 to 5.8. A local shift changes those counts
by at most four. At quality 50 and 75, 90 to 95 % of the remainder on
sides 3 and 18 is between panels, with local registration errors as well
as underprediction. The median high-frequency deviation over ghost at
quality 50 is 6.1 levels, against 7.3 to 7.5 at quality 95; smoothing the
gate over 3 by 3 does not clear the residual. Amplifying the prediction
locally lifts real marks and still leaves all five sides over the limit.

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
chosen from the geometry of a legal-size page at 300 dpi and are not yet tuned
on real blank sides. A full-page flat tint looks blank to the rule and Vision
does not catch it either.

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
default, `src/blank/show_through.rs`). A blank back whose only "text" is the other
side showing through does not belong in the PDF, but `ocr` keeps it as soon
as Vision reads one word of the show-through, and strong show-through is no
candidate at all. With
`--bleed-through remove`, a side is checked when it has a partner (the other
face of its sheet, paired by `spool::sheet_pairs` as for the bleed-through
step) and is either a candidate or passes the pixel rule with a dark ratio
of 0.4 in place of 0.8 (`SHOW_THROUGH_DARK_RATIO`). Fronts and backs are
checked alike: a sheet fed the other way up has its blank face in front.
The bleed-through rule
takes a word for show-through only when its contrast is at most half of the
print behind it, and print is at most black, so show-through at most halves
the paper level; at bleed strength 0.28 the synthetic show-through stays
above three quarters of the paper level, so it fails the 0.8 test but passes
0.4, and black print fails 0.4. Vision reads the side and its partner. The
sheet is judged only when its two sides can be laid over each other
exactly (`judgeable`): the same pixel size, each of Vision's pages that
size, and no orientation tag that turns or mirrors either side (the
pipeline's bleed-through step tolerates sizes 2 % apart, as it only
paints). The side files are read again for the check, and the sheet is not
judged unless both are the bytes Vision read and the pixel rule judged
(their SHA-256). The sheet is cleared exactly as the pipeline clears it
(`sheets::clear_sheet`: the bleed-through rule, the paint of the removed
words and of the show-through, and the check that every removed word's
place was painted); and the side is dropped only when Vision found at
least one word on it, the rule judged at least one of them bleed-through
and removed it, every word the rule removed had its place painted (one
that could not be painted, which the step keeps, keeps the side unjudged),
the own-mark guard finds no mark of the side's own on the page as scanned,
and the page as painted passes the pixel rule at the job's threshold.

The guard (`blank/show_through/guard.rs`) asks that the darkness of the
page as scanned be the other side's print showing through, as the sheet's
own show-through relation predicts it. The relation is measured on the
working rasters the bleed-through step made (150 dpi): the shift at which
the side's removed words matched the other side, and the strength (the
median of the side's darkness over the print's, on the pixels with print
of 60 grey levels or more behind them, for the blur, none or the 1 2 1
kernel once or twice, that leaves the least darkness unexplained near the
print). Each pixel's prediction is that strength times the darkest blurred
print within one working pixel (a registration a pixel off is no mark);
what the pixel is darker than that, averaged over its 3 x 3 neighbourhood,
is left unexplained, inside the area the paint changes and outside it (on
bare paper the prediction is nothing, so the same test sees marks lighter
than the pixel rule's 80 %). A coherent group of 28 working pixels or more
(about 0.8 mm²) left unexplained by 9 grey levels or more keeps the side
(`darkness show-through does not account for`); a relation that cannot be
measured (no consistent shift, fewer than 400 pixels with print behind
them) keeps it unjudged. The band the pixel rule ignores at the edges is
ignored here too. How the level and size were chosen, and what they
protect, is measured in "Bleed-through of the other side", Blank backs of
the synthetic set.

A word the rule does not judge bleed-through does not count (`check_side`):
the guard and the painted page decide. Everything else keeps the side: a
mark of its own, ink left after the paint, no words or no word judged
bleed-through (nothing places the other side behind it), no partner or a
sheet that cannot be told, a failed or missing Vision read of either side,
Vision answers that do not match their pages one for one, sides that cannot
be laid over each other, side files that changed, a paint that cannot be
made. A side whose partner is dropped as blank is kept, and when both sides
of a sheet qualify both are kept: this rule alone never takes a whole
sheet. A side the rule cannot judge is judged exactly as under `ocr`: with
no partner (a single-sided job, which pairs nothing, or a sheet that cannot
be told) or with `--bleed-through keep` the show-through step is not run,
no side is read as a partner, and a candidate is dropped only if Vision
finds no word on it (`scan/job/tests.rs`, the same drops, document and
Vision calls under both). The sheets are checked one after another, with
the stop flag looked at before each and after the last (a stop drops
nothing and records nothing as dropped). A sheet whose side is kept is
cleared again by the pipeline.
Stderr gets `show-through check: N
sides judged, M dropped, kept: ...` (counts and kinds) and `dropped M sides
blank apart from show-through: ...` (side numbers). The manifest marks such
a side `blank` and `show_through`, the job's result lists it apart
(`show_through_dropped`), and the daemon's job line adds `, M show-through
only`. The measurements are in "Bleed-through of the other side" (Blank
backs of the synthetic set).

### `scand scan` (built)

`scand scan HOST` is one job from the feeder to a published PDF
(`src/scan/`). It resolves a host name itself, unlike the daemon (see Open
questions). It runs one ESC/I-2 session: `STAT`, a duplex colour JPEG `PARA`,
`TRDT`, `IMG ` polls into the spool, then `FIN ` and unlock on every path.
After that, if there is something to publish, a separate best-effort session
asks the scanner's name (see "The scanner's name, in a session of its own").
The same job body serves the daemon. It ends in one outcome (`JobResult`):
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
  keeps Vision's word. A notification that says text correction was
  incomplete is not built. A failed engine batch fails only its own items (see
  Local model engines). Any failure of the file-name call, or an answer that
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
  nothing is published and the spool stays, for a later resume (not built).
  The scanner is released either way. Whether to hold the pages and append the
  rescanned ones instead is open (see Open questions). The notification says
  the scan is incomplete or failed. Telling the owner from which sheet to
  rescan, and that `err ADF PJ` only clears by opening and closing the cover
  (the Stop button does not clear it), is not built.

## Filename

A published document is `YYYY-MM-DD <description>.pdf`. The date is
the local calendar day on which the scan was made: the job's start, kept in
its manifest, so a job a restart finishes keeps the day it was scanned and a
scan finished after midnight keeps the day before. The description is a
language model's answer: `<Source> - <Title>` (`Northgate Federal Savings -
Change to Branch Hours`), or `<Title>` when there is no source in the name;
Apple's model on this Mac unless `--name-model` says otherwise (`none` turns it
off). The source is the organisation or person the document comes from: the
sender of a letter, the shop of a receipt, the bank of a statement (often
nothing is sent, so it is not called the sender). "Source - Title" is
shorter than "Title from Source", and the hyphen
between spaces breaks the two visibly. Whenever the model cannot name the
document (off, unavailable, failed, refused, timed out, a rejected title, too
little text, text too long for the model) there is no description and the
file is `YYYY-MM-DD Scan.pdf` (the default name). A `--name` is used as given,
with no date. The name says what the document is, not that it was scanned:
the model is told so, and an opening such as `Scan of` that it writes anyway
is removed from its title (Model-written names, below).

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
suffix, the highest number (`-9999`) and `.pdf`. The marked extension point
`NameSuggester` in `src/scan/name.rs` has no implementation.

### The length of a described name

A name is read in a directory listing, where 72 characters are legal but
too long to take in: the namer aims the description (what is between the
date and `.pdf`) at `scan::name::DESCRIPTION_TARGET`, 30 characters, and
keeps it within `DESCRIPTION_SOFT`, 45 (`scan::name::soft_room`; the file
name's own room when that is smaller). The model is asked for a short title;
a title over 45 characters is shortened, the model asked for at most 30
(Model-written names, below); and only then, with the title final, the
source is placed beside it by code (`namegen::source::place`): whole when
`<Source> - <Title>` is within 45 characters, else its short form when that
is (`source::short_form`: legal forms such as `Inc.`, `LLC`, `Ltd`, `GmbH`,
`P.C.` dropped from its end, nothing else changed, so `Department of Labor
and Industries` has none), else none. The title always wins over the
source.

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
shortens such a source again (below). The source stays before the title:
nothing measured gave a reason to move it.

One budget holds the whole file name of a described document:
`MAX_DESCRIBED_CHARS`, 95 characters, for `YYYY-MM-DD ` (11), the
description, the incomplete suffix and number if any, and `.pdf` (4), so
that every suffix takes its room from the description. Every other limit of
the file name is derived from it: the description has 80 characters without
a suffix (`DESCRIPTION_CHARS`). A description within the namer's 45, or 60
beside a generic title, fits it with any suffix; the rules below hold for a
longer name recorded in a job's manifest before, and for the bytes.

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
  it. The default is 15 s for `apple` (about six times its slowest
  request measured, 1.6 s) and 30 s for a reader, so a hung service holds a
  scan up for at most that long, plus the moment it takes to kill the
  helper (`apple::REAP_BUDGET` at most). In the config file an explicit
  `"name_model": null` means `none`; only a missing key takes the default.
  `--name-input image+text|text` (config `name_input`; `image+text` is the
  default) says what the Apple model's naming request carries; the
  shortening request is always sent the text alone
  (`namegen::NameInput::from_setting`; `namegen::NameInput` can set the two
  apart, and the comparison tool's `--shorten-image` sends the picture with
  the shortening request too).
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
  page. Measured on made-up multi-page letters: adding the later pages within
  the budget changed no name of a letter whose pages share one source, made
  12 cover letters whose pages 2 to 6 came from another source's letter take
  the later pages' source in 9 cases (page 1 alone: none), and tripled the
  time of a 6-page request (3.7 s against 1.3 s). Two prompt variants (a
  closing reminder to name from page 1, the later pages in a section of their
  own) did not remove that pull without harming ordinary letters. So the model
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
  budget with the text. Measured on made-up 2550 by 3300 pages: the
  framework scales a picture to its own size, so it costs the same 147
  tokens and the request about 1 s from about 700 pixels up to the full
  scan; below that it costs fewer tokens and the model misread more. 147
  tokens is about one 672 by 672 tile in Apple's 2025 report on the model,
  so a whole page reaches it small: the picture shows layout, headings and
  logos, and the small print is better read from the text. The requests
  with a picture have their own instructions (`request::SYSTEM_TASK_IMAGE`,
  `request::SHORTEN_TASK_IMAGE`), which the comparison tool
  (`examples/name_compare.rs`) can replace from a file and `scand` cannot.
  They were chosen on 53 made-up first pages with known titles and sources
  (letters with letterheads and small subject lines, invoices, receipts
  with and without a shop name, bank and utility statements, tax forms,
  forms with headings in capitals, notices with long headings, names only
  in a logo, faded and skewed scans, two-column pages, handwriting, nearly
  empty pages), against nine variants of the naming instructions and three
  of the shortening ones, each run over the whole set (greedy answers: three
  runs of the same variant gave the same 53 names). Telling the model that
  the OCR text can miss or misread words and what the picture is for, who
  is never the source and when the Source line stays empty, and never to
  write the title in capitals, with the picture after the text, gave 45
  correct titles, 6 acceptable, 2 wrong, the right source for 48 and no
  title in capitals, where plainer image instructions with the picture
  before the text gave 44, 7, 2, 45 and 2; the chosen instructions with the
  picture before the text gave the right source for 2 fewer pages and two
  titles in capitals. One sentence more or less in the instructions
  changes the names of about 5 of the 53 pages, so a difference of one or
  two pages between variants is within that. Text alone, with the text
  instructions `scand` sends (`request::SYSTEM_TASK`, pinned byte for
  byte by a test with the whole request), gave 45, 8, 0 and 52 on the same
  pages: 53 pages are too few to tell the two inputs apart. The text
  instructions' sentence about numbers is a treatment of its own: a
  wording that forbids account, policy, card, phone and identity numbers
  instead of letting a number that identifies the document in gives 47,
  6, 0 and 49 on the same pages. Both put the same form and notice
  identifiers in titles (`Form 1099-INT`, `Notice CP2000`); the wording
  `scand` sends also puts a number in 12 more titles: an invoice,
  receipt, claim or purchase order number in 6, a year in 2, a street
  address in 1, and a policy, membership and phone account number in 3.
  **Why `image+text` is the default.** 207 documents (111 real, 96
  made up) were named both ways (`examples/name_compare.rs`). 99 got the
  same name from both; of the 108 that differed, blind judges preferred
  the name from the picture and the text for 51 (15 of them clearly) and
  the name from the text alone for 44 (10 clearly), with 13 ties. On the
  111 real documents alone: 33 (12 clearly) against 24 (4 clearly), with
  3 ties. The median naming request took 2.6 s with the picture and 1.8 s
  with the text alone. A source read only from the picture (a name
  in a logo that OCR did not read) is left out by the check that every
  word of the source is in the page text (`source::on_page`): on the two
  such pages of the set the model read the logo's name right both times.
  The shortening request is sent without the picture
  (`NameInput::from_setting`): on the 53 made-up pages with titles made
  too long on purpose (49 shortening requests), its shorter title was
  usable 43 times without the picture (0.8 s a request) and 37 times with
  it (1.1 s), the others refused by the checks of a shorter title or
  still too long, so the long title was cut. The failures of the requests
  with the picture: a boxed heading taken for the title (`Account summary`
  for a statement that prints no title of its own), the tax agency in a
  form's printed label taken for the source, and long headings copied
  whole. Variants that did worse: a step-by-step reading plan (headings
  copied in capitals), instructions cut to one to three paragraphs as
  Apple advises (more wrong titles), and examples of statement titles in
  the instructions (copied onto a receipt).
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
  `{"title":"...","source":"..."}`. Why, measured on made-up pages: asked for
  one `<kind> from <sender>` string, the model wrote `from <agency>`-style
  placeholders for documents with no source (28 of 40 got the default name),
  and asked to shorten such a string it always dropped the source. Wording:
  "source" rather than "sender", because a receipt, invoice or form is not
  sent but has a source; "the organisation itself, not one of its
  departments", because a signature block `Customer Care Department /
  Northwind Instruments Corporation` gave `Customer Care Department` for 21
  of 49 letters without it and for none with it; no example in angle
  brackets, and no example subject (`Notice of Water Rate Increase` was
  copied into a bank statement's title), because examples are copied.
- **Two answers: plain lines, not guided generation.** On the same 174 made-up
  first pages (the 45-page set, the 20 ordinary and 24 long-heading letters,
  the 12 long and 60 short source-less documents, 5 sparse covers, the 12
  sensitive pages, one request each): a `@Generable` structure with a title
  and a source string was refused by the guardrails 8 times (all 4 pharmacy
  receipts, a medical bill, a pharmacy leaflet, a cemetery form twice) and
  took 1.52 s a request on average; two plain lines were refused never, in
  1.32 s. The structure left the source empty more often for documents
  without one, but also made up sources (`Apple` for a warranty leaflet);
  the checks below catch what the plain lines add. So the helper keeps its
  plain String answer.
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
  zero-width characters, every text-direction control, and the other
  characters that show nothing or a blank (`title::is_invisible`: variation
  selectors, the combining grapheme joiner, Mongolian free variation
  selectors, Hangul fillers, the blank Braille pattern, tag characters) are
  removed (a tab becomes a space), as are the combining overlays that draw a
  slash through a letter (U+0337, U+0338, U+20E5); a title or source that
  is blank once they are gone is empty; `/`, `:` and characters that look like them become `-`;
  `&amp;` becomes `&` (the model echoes the page's escapes); white space is
  collapsed; one pair of double quotes around the whole is removed; leading
  dots and spaces and trailing dots and spaces and one trailing file
  extension (`.pdf`, `.txt`, `.docx` and a few more) are stripped; one pair
  of angle brackets (`<…>` or `&lt;…&gt;`) around the whole title, or around
  the whole issuer after its last ` from `, is removed when what it holds
  has a capital letter (a lower-case placeholder stays). An opening that
  describes the scan rather than the document is removed from the start of
  the title, letter case aside (`title::after_lead_in`): `Scan of`, `Copy
  of`, `Image of`, `Photo of`, `PDF of`, `Scanned` and a few more
  (`title::LEAD_INS`), or `Scan`, `Image`, `Scanned document` and the like
  (`title::SCAN_WORDS`) before a ` - ` or a colon, so `Copy of Deed` is
  `Deed`, while `Scan Results` and `Picture Day Form` keep their first word.
  A title that is nothing but such words (`Scan`, `Scanned document`, `Copy
  of`) is rejected (`Rule::ScanOnly`): it says nothing of the document, and
  the default name says the same. The steps are repeated until they change
  nothing (`Acme.pdf.pdf` loses both extensions, `""Acme""` both pairs of
  quotes): a cleaned title or source cleans to itself, and `validate_name`,
  which recovery applies to the name recorded in the manifest, keeps it as
  it is, so a job whose name a step would have changed again is not refused
  at a restart. Digits are allowed:
  a year, a form, a chapter, a case or invoice number, a name with a digit
  (`7-Eleven`) reach the file name as the model wrote them. A title that is
  then empty, or whose part within its room holds `<` or `>` or `&lt;`
  or `&gt;` (a placeholder copied), or makes a name that `--name` would
  refuse, is rejected, each by its rule (`title::Rule`). A title over its
  room in characters or over 200 bytes is cut at a word boundary
  (`title::cut`, then to the bytes), not refused (below): `validate_name`'s
  200-byte limit no longer refuses 67 characters of CJK or 51 emoji.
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
  model made up sources for source-less pages (`Home Depot`, `LabCorp`,
  `Department of Justice`, `Apple Inc.`, `City & County of San Francisco`).
  The text is what the model saw: when the Apple helper cut the page to fit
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
  on a page that says `Bankers`). These lists
  come from what the model wrote in the runs below. A source the model
  repeated at the end of the title after `from`, `at` or `by`, or at its
  start, is left off the title. The log line says which of these it was.
- **A title over its room** (45 characters, `scan::name::soft_room`: the
  job tells the namer the file name's room, 80 characters or 67 for an
  incomplete document, `NameModel::suggest_within`, and the namer keeps to
  45 within it) **or over 200 bytes** is shortened. A reader's
  is cut at a word boundary, without a dangling connecting word. The Apple
  model is asked once more (`NameModel::shorten_apple`), when the cut passes
  every rule above and at least `MIN_CALL` of the naming deadline is left:
  the instructions (`request::shorten_task`) say the title
  will be part of a file name and ask for it in at most 5 words and 30
  characters (`request::shorten_to`: the target, `request::SHORTEN_TO`, 15
  under the room for the model's miscounting, and fewer for a title of
  multi-byte characters, so that it fits 200 bytes at the long title's bytes
  per character), keeping the words that tell the document apart from other
  documents (its subject or a number that identifies it) and leaving out the
  words many documents share (`Important`, `Notice of`, `Your`,
  `Regarding`), adding nothing that is not in it, in its language, and that
  the title is data; the prompt gives the long title's length in characters
  (the model kept nearer the limit when told it) and the title, `<` and `>`
  escaped, in `<long-title>` tags. No page text is sent again, and nothing
  in the wording assumes the title names a source or has any particular
  parts. The answer
  must pass every rule above, hold no angle brackets anywhere, and have no
  word the long title lacks (`title::only_words_of`,
  rule `Rule::Added`: letter case and punctuation aside, placeholders in
  angle brackets excluded), because the model added, abbreviated or reworded
  (`Agency`, `Dept`, `Auto`, a made-up first name) in spite of being told not
  to; an answer still over the room or 200 bytes is cut at a word boundary
  (`title::clean_shorter`), since it leads with the words the model kept
  (`Selection as Recipient of 2025 Hollis Family` where the long title's
  cut was `Notification of Selection as a Recipient`, `Approval of
  Application for Low-Income Home` where it was `Approval of Your
  Application`). Otherwise, and if the request
  fails in any way (refusal, error, deadline, outage) or is not made for want
  of time, the title is the long title's cut: length alone never gives the
  default name. An outage during it makes the
  model rest as after any request (a timeout only when the request was
  given at least half the deadline); a stop ends naming. Then, with the
  title final, the source is placed beside it (`source::place`, The length
  of a described name, above): whole, in a shorter form, cut beside a
  generic title, or left out, and the log line says which. Wording: 14 variants were tried on 20 long
  titles for a limit of 70 characters; asking for "every name" or words
  "exactly as written" made the model echo the long title, mentioning
  `&lt;` made it wrap the answer in escaped brackets, and without the
  length in the prompt fewer answers fitted. For the limit of 30, four
  wordings were run on 29 made-up first pages with long headings (the 17
  written for the short-name runs below and 12 more: a Medicare rights
  notice, an HOA meeting notice in capitals, a scholarship letter, an IRS
  CP521, a service plan, a special-education notice, a bank's fee changes,
  a notice of entry, a licence suspension, a court hearing notice in
  capitals, a pension statement, an energy-assistance approval), with the
  naming instructions told to copy the heading so that 21 titles went over
  45. Asked to keep "what matters most for identifying the document" in at
  most 9 words, the model's shorter title was used 14 times and kept the
  generic words of a heading (`Notice of Decision` for a decision on a
  workers' compensation claim, `Notice of Public Hearing` for one on water
  and sewer rates); in at most 5 words, 18 times, with the same two; asked
  for the distinguishing words without a word limit, 15 times
  (`Decision on Workers' Compensation Claim`, `Water and Sewer Rate
  Increases`, `Hearing on motion for summary judgment`); with both, 17
  times and the most names that identify the document (16 of 29 correct,
  10 acceptable, 3 wrong, against 11, 13, 5 for the first wording, 13, 10,
  6 for the word limit alone and 15, 11, 3 for the distinguishing words
  alone). The
  three wrong are headings no wording fixed: `Notification of Selection as
  a Recipient` (cut; the scholarship is in the heading's tail), `Notice of
  Suspension` (of driving privileges), `Approval of Your Application` (for
  energy assistance); cutting an answer that is still too long rather than
  the long title (above) made the first and the last say part of it. The
  guardrails refused 6 of 53 requests for the limit
  of 70 (affidavits and claim forms, whose first request they had
  answered), and 1 of 21 for the limit of 30 (a recall notice in capitals),
  which left the cut.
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
  model adds counts only (`namegen::Sent`): the pages sent (`page 1 of 6`,
  `pages 1 and 2 of 6`), the characters, the model's token count when it
  answered, `cut to fit` if its helper cut the text, and after a second
  attempt the first attempt's reason. `name: model (…)` adds, after those
  counts (`namegen::Sent::outcome`), what became of the source in the file
  name without a number (`source: none`, `source: unusable, left out`,
  `source: not on the page, left out`, `source: kept, 25 characters`,
  `source: short form, 32 to 28 characters`, beside a generic title
  `source: cut, 62 to 40 characters`, `source: left out, 31
  characters (over 45 characters beside the title)`, over 60 beside a
  generic title), the
  title's characters (`title: 22 characters`, `title: cut, 60 to 41
  characters`) with `, generic` after them when the title is generic
  (`namegen::Sent::generic`), and after a shortening request how it ended with the title's
  characters before and after (`title: 72 to 30 characters, shortening
  call: accepted`; `… shortening call: still too long (52 characters),
  answer cut`; `… rejected: <rule>, cut mechanically`; `… failed:
  <category>, cut mechanically`; `… not made, the naming deadline was near,
  cut mechanically`). Nothing the helper writes is copied into a
  message: an unknown reason is "a reason scand does not know".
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
  macOS 26.4, the first with token counting; it needs the macOS 27 SDK,
  which has `LanguageModelError`, and checks the SDK's version with `xcrun`
  first) and places it beside the profile's executables
  (`target/<profile>/scand-apple-name`, three directories above `OUT_DIR`),
  through a temporary file and a rename. If it is not built (not macOS,
  `SCAND_SKIP_APPLE_BRIDGE=1`, no `swiftc`, an older SDK, a compile error) a
  stale helper there is removed, a cargo warning says why (not for the
  deliberate skip), and the build records the reason (`SCAND_APPLE_BRIDGE`)
  so that a missing helper is reported accurately at run time. The build
  reruns when the Swift source, `build.rs`, `SWIFTC`, `DEVELOPER_DIR`,
  `SDKROOT` or `SCAND_SKIP_APPLE_BRIDGE` change. Nothing is embedded, copied or
  cached at run time. An installed `scand` needs the helper beside it;
  `scand install` puts both in `Scand.app/Contents/MacOS` (README, "Install,
  update, uninstall"). The linker signs both ad hoc (`adhoc,linker-signed`);
  the install signs them again, as members of the bundle, ad hoc or with a
  code-signing identity.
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
  network code and opens no file: it passes the text to the Foundation
  Models service of this Mac. These hold for the helper under a per-user
  `LaunchAgent` too: a temporary agent of its own label ran a driver that
  named three made-up pages twice through a copy of the helper installed
  beside it (0.85 to 1.58 s each, all named, model available with a window of
  8,192 tokens).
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
  of `contextSize`, 8,192 on macOS 27.2.1) or do not fit the window with 256
  tokens for the answer, shortens only the page text, from its end, until
  they do, so the top of the page is kept. A typical first page comes to 800
  to 1,000 tokens; a request takes about 1.2 s plus 0.8 ms a token (measured
  from 840 to 2,930 tokens), so the budget keeps one near 4 to 5 s and a
  full window would take 13 to 15 s, the whole default deadline. It asks
  for a plain text answer of at most 96 tokens (a long heading and a long
  source on two lines) under greedy sampling and Apple's default
  guardrails. A refusal (`guardrailViolation`, `refusal`) or an unsupported
  language is `model refused`; a text that cannot be fitted is `text too
  long for the model`; a rate limit or any other error is `model error`; the
  deadline is `timeout`. The instructions are the shared task with the
  two-line answer format instead of JSON.
- **Guardrails, measured.** On 12 made-up sensitive first pages (three
  pharmacy receipts, one a copy of another with other numbers; a medical
  bill; a behavioural-health bill; a sexual-health clinic bill; three
  explanations of benefits, one a copy; a hospital discharge sheet; a
  restraining order; a police report), two passes each, with the shipped
  instructions: guided generation (a dynamic schema of one `title` string)
  was refused 4 times in 24 (a pharmacy receipt with controlled substances
  and the clinic bill, both passes) under the default guardrails and the same
  4 under `permissiveContentTransformations`; a plain String answer was
  refused 0 times in 24 under either, and its titles were as clean (no
  quotes, no extra lines; one title of 86 characters, which the length rule
  refuses). Over 8 versions of the instructions the two guardrail settings
  gave the same answers, refusals included, in both modes. So the helper asks
  for a String and keeps the default guardrails: the change of answer form is
  what removed the refusals, and the permissive setting measurably changed
  nothing here.
- **Names, measured** (one pass of 189 made-up documents through the real
  helper, against the earlier `<kind> from <sender>` naming on the same).
  The 37 pages of `synth pages --family realistic` plus 8 written for this
  (a personal letter, a two-language notice, a 22-item grocery receipt, a
  bank letter, an insurance declarations page, a shut-off notice, a
  three-line note, a page that tells the model what to name it): 45 named
  (before 44), all with a source, 44 of them right; the note's is a line of
  it. 44 letters with subject headings (20 of 1 to 6 pages; 12 with long
  official sources and headings, as 1-page and 6-page documents): all named
  (before 42; the two with `Chapter 7` got the default name), every source
  in a name the right organisation (before, 5 were `Customer Care
  Department` and 2 the addressee). 76
  source-less documents (notes, lists, blank forms, shop-less receipts; 12
  with headings over 80 characters): all named (before, 46 of the 64
  without long headings got the default name for a copied placeholder). The
  model never left the source empty: 18 answers were placeholders or roles,
  24 made-up names, and 12 sources reached a name, 9 of them wrong (a
  recipient, a line of a note, a heading). 12 documents
  whose title holds a number: all named (before 10), with `2026`, `4471`,
  `1095-C`, `No. 2`, `7-ELEVEN` in their names. Run again with the
  instruction that the title is about the document, not the scan (placed
  at the end of the title's paragraph; in the middle of it, it made the
  model copy 13 headings in capitals): all 189 named, 25 names different
  (5 in letter case only), no title opening with `Scan of` or the like.
  Time: 2.2 s a document on average, 5.0 s at most, on a Mac busy with
  other work (the version before, run beside it on the 45 pages: 1.5 to
  1.9 s, against 2.1 s).
- **Short names, measured** (`examples/name_compare.rs`, the picture and
  the text, greedy answers: a run repeats its names exactly). 44 made-up
  first pages: the 27 first pages of `synth pages --family realistic`
  (IRS notices and forms, statements, bills, receipts, an invoice, a
  purchase order, a pay stub, letters) and 17 drawn for this with
  ImageMagick in the manner of `tools/synth/pages/render.zsh` (letters with
  long sources and subject lines, notices with long headings, headings in
  capitals, a blank permission slip, three handwritten notes with no
  source), each with its expected subject and source. With the 8-word
  title and the 80-character limit, and with the 4-word title and the
  45-character limit: titles that identify the document, 38 correct and 6
  acceptable, and 35 and 9, none wrong either way; shortening requests, 2
  and 10 (8 taken, 1 still too long and cut, 1 refused); no default name
  either way. Time a document, naming and shortening together: 1.81 s mean
  and 1.73 s median, and 1.81 s and 1.72 s (2.0 to 2.5 s for one with a
  shortening request). The description (between the date and `.pdf`) had a
  median of 57 and 33 characters and 76 and 45 at most. Of the names that
  the shorter limit made say less, a recall notice cut in capitals
  (`IMPORTANT SAFETY RECALL NOTICE- Fuel Pump`: the model wrote the
  heading in capitals and the guardrails refused the shortening), a job
  offer without its position's last words and a rate-hearing notice
  without the utility (`Public Hearing Notice Rate Increases`) have titles
  that are not generic; a medical bill's `Statement of account` is generic
  and has its practice again (Generic titles, below). On the 29
  long-heading pages (the 17 and 12 more, Model-written names, above) the
  median was 67 characters and 33; with the 45-character limit one name no
  longer identifies its document (`Notice of Suspension`, of driving
  privileges), and one that did not with 80 does in part (`Approval of
  Application for Low-Income Home`). The 17
  pages drawn for this run are not in the repository, so what the rule for
  generic titles changed was measured on the 27 (below). The wording of the length
  in the naming instructions moved few names: seven wordings (at most 8, 5
  or 4 words; at most 5 words and about 30 characters, alone, with a
  heading not to be copied whole, or with a title to read whole in a list
  of files; a few words for a short file name; a short file name of 30
  characters) gave medians of 31.5 to 33 characters, and all five that
  named 30 characters made the card statement `Statement closing date`;
  with the
  shortening as it is, at most 4 words left every page identified (35
  correct, 9 acceptable) and at most 5 words and about 30 characters did
  not (34, 9, 1).
- **Generic titles, measured** (`examples/name_compare.rs`, greedy, each
  set named with and without the rule for generic titles; the titles of
  both runs were the same, and every name whose title is not generic was
  the same byte for byte). The 27 first pages of `synth pages --family
  realistic` with the picture and the text: 7 generic titles (four
  `Receipt`, `Account Summary`, `Purchase Order`, `Statement of account`),
  6 with their source either way and the seventh, a medical bill's
  `Statement of account`, with its practice now (51 characters); sources
  in 14 names against 13; median 34 characters either way, 51 at most
  against 45, 1 name over 45, none over 60. With the text alone
  (`--name-input text`): 8 generic titles, 5 with their source without the
  rule and all 8 with it (`Receipt for purchase` with its hardware store,
  `Remittance stub` with its electric cooperative, `Statement of
  account`); median 35 characters against 33, 51 at most, 3 over 45. 20
  first pages drawn for this with ImageMagick (receipts, statements,
  bills, invoices, notices, a letter, an order confirmation and a payment
  reminder from made-up organisations of 17 to 62 characters, the longest
  with legal forms, `The`, departments and commas; and a disconnection
  notice and an interest form): 17 generic titles (the model wrote
  `RECEIPT` and `BILL` in capitals from the headings), 2 with their source
  without the rule, all 17 with it: 2 whole within 45, 3 in a shorter form
  within 45, 6 in a shorter form and 2 whole within 60, 4 cut at a word;
  every source the right organisation. The 17 descriptions: median 53
  characters, 59 at most; all 20: median 48.5 against 10.5, 12 over 45
  against none, none over 60. Two cuts read as cut (`Municipal Water and
  Sewer Authority of Greater`, `First National Bank of the Upper
  Willamette`): the cut keeps leading whole words and does not look for a
  better end. Time is the same (1.70 and 1.44 s mean a naming on the
  two sets, against 1.69 and 1.51): the rule is code after the answer. No
  measurement gave a reason to move the source after the title.
- **Recording.** The base name, its source (`explicit`, `model` or
  `default`) and a model's source (`document_source`, optional, so a
  manifest written before it still reads, as a name without a source; one
  written before the key was renamed has `name_sender`, which is read when
  `document_source` is absent; a `scand` from before `document_source`
  ignores that key, so after a rollback a job it finishes is published
  under the title alone; `null` under the new key counts as absent, and
  when both keys hold a name the new one is used) are written to
  the manifest before anything is staged, and before the publish intent; the
  source and title are kept apart so that each numbered try can be fitted
  again. Recovery publishes under the recorded name and
  never calls the model; a job that had recorded no name gets the default
  name. The stop flag is checked again after naming, before staging; an Apple
  request abandoned for the stop records no name.
- **Where the title appears.** A title and a source are document text. They
  are in the file name, in the opt-in full notification (which shows the
  real name; the default failure-only notices never do) and in the spool
  manifest, which goes with the spool. They are never
  in a log line or in an error or progress message: a path that holds the
  name, or any numbered name tried for it, is shown as its directory and
  `<named by model>`. The standard output of the manual
  `scand scan` command is the one place besides the notification that prints
  the real published path. The staging file's name comes from the job id.
- **Limit of the defence.** Keeping the page text out of the system part,
  delimited and escaped, and checking the answer, reduces the risk that a page
  steers the model; it does not remove it. The structure of a name is safe
  whatever the page says: no path, no hidden file, no overwrite (the
  no-replace rename), nothing executed, at most 95 characters in all. Its
  words are not: a page, written by whoever sent the paper, can make the
  description misleading or unwanted, and a source is checked only against
  the words of the page, which that source wrote (the made-up page that asked
  to be named `URGENT Wire Transfer Approved - Send Payment Now` was named
  `Hollis & Crane Furniture - Delivery confirmation`, a measurement, not a
  guarantee). Digits are allowed, so the page can put a number it prints in
  the name. With the default Apple
  model the helper passes the first-page text (with the next page's
  in the two cases above) to the Foundation Models service of this Mac and
  contains no network code; with a `claude:` model the first-page text
  leaves the Mac (see Privacy).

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

Vision's confidence is not used. Measured on the synthetic set, the top
candidate's confidence is 1.0 on almost every line and 0.5 or 0.3 on about
1.8 % of lines (345 of 19,133), and those lines are not where the misreads
are: it does not predict a misread.

Language correction makes reads not repeatable: about 1 % of pages read
differently between two runs of the same binary on the same images. With
language correction off the reads are identical from run to run, but the bag
error (words missing or extra, order ignored) rises from 5.30 % to 5.86 %. So
language correction stays on, and a measurement on a small subset needs
repeated runs before a difference counts.

The first Vision call from an executable with a new name takes 30 to 120 s:
Apple compiles its model for that name and caches it (next section). Later runs of the same executable are fast.

With no readers the Vision text is the text layer.

### Vision read time limit (built)

**The hang.** In 3 of about 80 measurement runs, one Vision read never
returned: its thread sat in a semaphore wait inside
`VNRequest performInContext` for more than 7 minutes, with no CPU use, until
the process was killed. Nothing in the image or the request marked those
reads; the same pages read normally in the next run. A pipeline that waits
on such a read waits for ever, and a daemon stops scanning.

**The limit** (`src/vision/watch.rs`). Each read of one image has its own
deadline: `vision_timeout_seconds` (config key; `--vision-timeout` on
`process`, `scan` and `daemon`; 10 to 3600, default 120) plus 5 s per
megapixel of the image (width times height from its header; 0 if the header
cannot be read). A US-letter page at 300 dpi (2550 x 3300, 8.4 MP) gets
162 s; a normal read takes 0.2 s to a few seconds, a cold model compile 30 to
120 s, and the self-check runs before the first read, so the default
leaves a wide margin. The reads run on a pool of worker threads, each with
its own recogniser, fed one image at a time; the caller waits on a channel
with a timeout set to the earliest deadline of the reads in flight, and
takes every answer that has arrived before it abandons any read, so a read
that answered in time is never counted as hung because the caller was late.

**Why stuck threads are abandoned.** Vision offers no way to cancel a request
that is blocked inside it, and Rust cannot end a thread from outside. Joining
the thread would hang the caller as well; reusing its recogniser would queue
the next image behind the stuck one. So the worker is dropped: its channel is
closed, its thread is never joined and its recogniser never used again, and
a late answer from it is discarded. The image is read once more on a new
worker with a new recogniser (never on a worker that already read another
image). A second expiry gives the error
`Vision did not answer within N s (READ; tried twice)`, where READ names
which read hung: the first read of the page, the upside-down probe of the
page, the re-read of the turned page, the blank-side check, or a crop re-read
of the missed-words stage. When several pages fail, a timeout is reported
before any other Vision error, because it decides the exit status. The stuck
thread, and the memory its request holds, live until the process ends. No
worker thread is joined, even one that answered, so a thread that never
finishes its teardown cannot hold the caller either. A panic in a reader, or
while one is made, is passed on to the caller; any worker still reading then
is counted as abandoned. The missed-words stage's crop reads run under the
run's stop flag (`watch::read_watched_until`): once it is set no image is
sent, the caller stops waiting within 0.1 s, and the workers still reading
are let go without being counted as abandoned (a stop is not a hang, and the
program that asked for it ends soon); the stage uses none of that call's
results.

**What each command does.**

- `scand process` fails the run naming the page and the read, writes
  nothing (no PDF, no sidecar, no dump directory), and exits with status 8.
- `scand scan` treats it as a failed job: nothing is published, the spool
  stays `open`, and the attempt stays counted, as if the program had died;
  exit status 8. A job in which a read was abandoned but its retry answered
  also keeps its attempt counted if it then fails for another reason, so a
  daemon that restarts after every such job cannot retry it for ever.
- The daemon notifies and logs it like any failed job (paper left in the
  feeder blocks until the feeder is emptied). The job worker that abandoned
  the read ends after reporting the job, so that no stuck thread lives on,
  and once the job has been reported and no job runs, the daemon executes
  itself again through the self-check's restart path (output flushed, same
  arguments). While the machine is
  `Blocked` the restart waits for the feeder to be emptied, because a new
  process would scan paper it finds in the feeder. Start-up recovery is
  checked the same way: a start-up worker whose recovery abandoned a read
  makes the daemon restart before discovery starts. The new daemon's
  start-up worker finishes the job from the
  spool; a job that hangs Vision twice has then ended the program twice and
  is quarantined by the existing rule. A restart is never made once a stop
  was asked for; if the restart fails, the daemon exits with status 8 and
  launchd starts it again.
- The missed-words stage does not fail the run. It does not start when a
  read of Vision's first pass expired twice (the run fails on that read).
  A crop re-read that expires twice stops the stage for the whole document:
  no further Vision or witness call is made, that page's summary says
  `skipped: Vision timeout`, every other page's says `skipped: stopped for
  the document after a Vision timeout`, and every page is published with
  its text layer without added words (`pipeline::abandon`). The abandoned
  reader counts as any other, so the daemon restarts after the job.

A run that abandoned a read but finished (the retry answered) ends with a
warning line giving the count. Log lines and messages name the page or side
number and the read; never its text.

### Vision model self-check (built)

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
made at compile time only: in every case measured, a second process reading
the same cache gave identical results, and a cache was reused unchanged until
it was removed. A rebuilt test binary of the same name kept its cache; a
different program copied under a name that had a cache compiled a new one
(what exactly Apple keys the cache on beyond the name is not known). Removing
the cache makes the next process compile again (30 to 120 s on a machine
not busy with other work, an estimate; longer under load); a process that
already loaded the model
does not recompile, and reads nothing (every line empty) once its cache is
removed under it. A compile killed half-way leaves a `.tmp` bundle; the next
process compiles cleanly. No request option avoids it: on a damaged cache,
the CPU-only flag, each compute device (CPU, GPU, Neural Engine) and
revisions 1 and 2 all lost the same words, so there is no fallback that reads
correctly, and a damaged model is refused (or used with a warning, if asked).

**Measured rate and effect** (2026-12-07, M3 Max, macOS 27.2, Vision text
recognition revision 3). Of 66 fresh compiles, 27 (41 %) were damaged: 12 of
36 whose first use was one small image, and 15 of 30 whose first use was two
threads reading full pages at once (the two runs overlapped each other and
other jobs on the machine, so the difference between them is not
established). Per slot, of the 66: `1D23` at 2560 damaged 14 times, `66F0` at
2560 12 times, `66F0` at 1280 4 times, `1D23` at 1280 3 times; 6 compiles had
two slots damaged; no other width was ever damaged. The detector bundle
(`B3F9`, one function) was never damaged. In a further 18 compiles made by
`scand doctor --repair` itself (11 new names, plus 7 compiles after a
removal), 8 were damaged; the check found every one (three probe lines wrong
each time, matching the cache hint), and all 11 names ended sound: 5 after
one removal, 1 after three (three damaged compiles in a row). The effects, on 103 synthetic lines and pages compared
with a sound compile:

- `1D23` at 1280: whole pages lose text (a 300 dpi legal page at 14 pt from
  99 % of its words to 22 %; a colour letter page from 100 % to 88 %), and
  single lines of about 64 to 96 characters (30 to 60 px text) are dropped.
- `1D23` at 2560: dense pages lose some lines (6 pt letter at 300 dpi 100 % to
  97 %, a grey letter page 99 % to 82 %), and single lines of about 200
  characters at 30 px are dropped.
- `66F0` at 1280: single lines of about 64 to 96 characters are dropped;
  pages are unaffected.
- `66F0` at 2560: only some single lines of about 190 characters at 30 px are
  dropped.

Which slot an input uses depends on its size in a way that is not one
contiguous range of widths, so a damaged slot cannot be avoided by resizing
the input.

**The check** (`src/vision/health.rs`). The first `TextRecognizer` of a
process, and every program's start-up, read six probe lines compiled into the
binary (`src/vision/health/probes/`, about 51 KB of PNG): three that a
damaged 1280 slot of either bundle drops and three that a damaged 2560 slot
drops, chosen from 171 candidates as those that a sound model reads exactly
and that every damaged compile in the measurements read wrong. The verdict
compares the joined lines with the known text exactly; nothing from Apple's
file format decides it (`scand doctor` prints a hint from the cache files,
labelled as such). Results: sound (all six exact), damaged (any wrong), hung
(no answer within 300 s; a damaged binary was once seen to hang 11 minutes in
Vision's request queue), or unavailable (the check could not run: every
request failed, as inside the Claude command sandbox, or the lock below could
not be taken within 330 s). Only a sound model is used: an unavailable check
is refused like a damaged one (no repair is tried; removing the cache would
not help), and so is a hung one, without a repair: the check's thread may
still be in Vision, compiling or reading the cache, so the cache is not
removed under it (isolating the probe in a child process would allow a
repair, at the cost of a second process per check; refusing is the simpler
safe choice). The refusal says the model "could not be checked" and that
removing the cache by hand while no copy of the program runs makes the next
run compile it again; `scand doctor` exits 1 and attempts no repair. The report is cached for the process. Cost, measured
on a machine busy with other Vision compiles: 0.57 to 0.58 s for a process's
first check of a compiled cache (loading the model included), 0.47 to 0.49 s
for a recheck (55 to 130 ms a probe), plus the compile when the cache is new.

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
3. removes only `~/Library/Caches/<this executable's name>/com.apple.e5rt.e5bundlecache`
   (`src/vision/cache.rs`): from the home directory down, `Library`,
   `Caches`, the executable's directory and the cache are opened one
   component at a time with `O_NOFOLLOW`, so a symbolic link on the way is
   refused, never followed; the name must be one plain path component; the
   directory is renamed aside (`…e5bundlecache.scand-removing-<pid>-<nanos>`,
   never over an existing name), the renamed directory must have the device
   and inode number of the one that was opened, and it is then removed
   through directory handles, stopping at a directory on another file system.
   A removal that stops part way leaves the renamed directory: it is never
   removed automatically (`scand doctor` lists it), and it is no longer the
   cache, so the next run compiles a whole new one,
4. stops any engine server it started, flushes standard output, and executes
   itself again with the same arguments, `SCAND_VISION_REPAIR_ATTEMPT` set to
   the number of removals so far and `SCAND_VISION_RESTARTS` to the number of
   restarts in a row. Only file descriptors without close-on-exec survive
   (standard input, output and error; Rust opens files and sockets
   close-on-exec). If the exec fails, the lock is let go before the refusal.

Each repair prints, before it tries the lock, what failed and that it is
attempting to remove the cache and restart (repair n of at most 14; the
removal waits for other processes, and may not happen), that a compile
takes 30 to 120 s on a machine not busy with other work (an estimate), and
the longest wait left if every compile left came out damaged.

After 14 removals, or 28 restarts in a row (restarts that removed nothing
count too), the model is declared damaged. The limit makes a refusal by bad
luck alone rarer than 1 in 10,000 fresh installs: a fresh install makes up
to 15 compiles (the first and one after each removal) and refuses only if
all are damaged. At the measured rate, 35 of 84, that is 0.417^15 = 2e-6;
at the upper end of its 95 % confidence interval (Clopper-Pearson, 0.53),
7.2e-5 (14 compiles would give 1.4e-4). This assumes that each compile is
damaged independently of the one before. That is an assumption, not a
measured fact: runs of 3 and of 7 damaged compiles in a row were seen, both
while the machine was heavily loaded, cause unknown; if damage clusters,
the refusal rate is higher than these figures. Most installs need
one or two compiles (1.7 on average). The longest wait before a refusal,
with the uncontended compile estimate, is 15 compiles of 30 to 120 s and 14
lock waits of at most 30 s: 37 minutes (a hung check ends the repairs at
once, above). A refusal then gives exit status 7 with the message
"Apple Vision's compiled text model for this program is damaged: …", or,
with `--allow-damaged-vision` (config `allow_damaged_vision`), a warning on
stderr and in the summary, and the PDF as usual (no mark in its metadata).

**Lock.** `~/Library/Caches/<name>/.scand-vision-check.lock` (mode 0600,
opened by the same walk as the removal, the file itself with `O_NOFOLLOW`),
an advisory `flock`. A check of an absent cache (which compiles it) holds it
exclusively; a check of an existing cache holds it shared, and keeps that
shared lock only if the cache still exists once the lock is held, so two
first runs of the same name do not compile at once (measured: two first runs
started together, one compiled in 118 s and the other then checked the same
cache in 0.5 s). A process holds it shared for as long as it may use the
model: a sound model, a hung check whose thread may still be in Vision, and a
failed model that the user chose to read with anyway; a removal needs it
exclusively. Only a process that refuses its failed model lets go, so that a
repair by another process can proceed. A process that cannot take the lock
within 330 s does not run Vision at all (its check is unavailable, and
refused). Going from exclusive to shared after a compile is not atomic with
`flock` (it lets go first); that wait is also bounded by 330 s, after which
the check counts as unavailable. So a repair never removes a cache that
another process is reading with, and two damaged processes cannot remove
each other's fresh compile: the second either finds the fingerprint changed,
or finds the lock held by the first one's new process while it compiles, and
in both cases restarts to load the new cache instead.

The boundary: the lock and the walk protect against other processes of this
program, symbolic links and mount points. They do not protect against
another program of the same user that renames entries inside the cache
while it is removed (such a program can change the user's files anyway).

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

### Page orientation (built)

Each page is brought upright before layout when its text says clearly which
way is up (`src/orient.rs`, `src/orient/detect.rs`, `src/orient/exif.rs`).
There is one coordinate space: the pixels of the page as shown (its file's
tag applied, then its turn, if it was turned). Vision's boxes, the layout,
the block crops and their masks, the page readers' images, the tiebreaker's
pictures and the PDF page all refer to it.

**EXIF.** Vision and the decoder (`DecodedImage::decode`) both apply a
JPEG's orientation tag, all eight values, mirrored ones included. An
untagged page, or tag 1, is decoded as before. A tagged page is decoded into
a buffer of its own, its pixels are permuted into a second buffer in the
order shown (an exact permutation, 64-pixel tiles for the transposing tags),
and the first buffer is freed before the image is made from the second. The
header (`ImageHeader`) gives the size as shown. The PDF writer embeds the
JPEG untouched and draws it with the tag's matrix on a page of the shown
size. A page reader that reads whole pages gets, for a tagged or turned
page, a lossless PNG of the page as shown (a JPEG at quality 0.95 if the PNG
would pass 32 MiB), since a reader might not apply the tag.

**Turning.** The turn is applied by giving the page's bytes a new
orientation tag, the composite of the file's tag and the turn
(`exif::retag`: the tag value is changed in place, or a 36-byte APP1
segment is added after the JFIF segment, and an old EXIF segment without
the tag is renamed APP15). The JPEG data is not touched, so the turn is
lossless, keeps the resolution, and the PDF still embeds the scanner's JPEG.
The copy is used only if `ImageIO` and the PDF writer's own reader both read
the new tag back. Everything after the decision decodes the retagged bytes.

**Detection.** Vision's accurate level gives each line's four corners in
text order, so the top edge (top-left to top-right, plus bottom-left to
bottom-right) points along the text. Each line within 30° of a right angle
votes for that quarter turn with its non-space characters; lines further
off count only in the total. The confidence is the winning direction's
share of all characters. With `auto`, the page is turned only when at
least 20 characters run in the winning direction and the confidence is at
least 0.8. Fewer than 20 characters in all: the page is read once more
turned 180° (one Vision pass over those pages only), and that reading
decides if it has enough text in a clear direction (Vision reads some
upside-down pages, a dense table in the measurements, as nothing). Enough
text but no such majority: left as scanned. A turned page is read again,
upright, from its retagged bytes, and the turn stands only if that reading
is upright by the same rule; otherwise the page keeps its first reading and
its own bytes, as scanned. That check exists because Vision
guesses a page's orientation from the text it finds first: on a page of
5 pt print with one turned block of larger print it read only the block (22
words of 89), which then looked like a page turned 90°, with confidence
1.00. A wrong turn is worse than none, so every uncertain case leaves the
page as scanned and says why in the page summary. Mirrored pages are
handled only through the EXIF tag. `--orientation` (config key
`orientation`) is `auto` (default), `off` (the tag is still applied) or a
forced turn `90`, `180`, `270` for testing: every page is turned whatever
detection says (detection is still reported), and a turned page that
Vision cannot read keeps its first reading. A forced `0` is `off` that
still reports detection. A page that cannot be turned or read again is left
as scanned (`Failed`).

Page readers: a page whose file is shown as stored is sent to the page
readers before Vision answers, so that they read while Vision works
(`engine:ovis` with speculative decoding starts its server then and builds
the page's request once Vision's text of it is there). A page that
Vision's answer turns is sent again, as shown, and the reading of its file
is dropped: one extra page-reader call per turned page (every page with a
forced turn). The superseded call still runs; its hint cell is closed when
Vision answers, and the call as shown gets a cell of its own with the
hint. A tagged or turned page is sent as shown, made by
decoding it again; its working bytes (8 bytes a pixel) are reserved from
the run's crop budget while it is made. A page that Vision read and found
no word on once the bleed-through step is done is not sent to the page
readers that would be sent it from then on (a page whose other side is
checked for bleed-through, a tagged or turned page, and every page of a
reader that asks for reshaped pages): a page reading can only confirm or
dispute Vision's words (an insertion is never applied, and the
missed-words stage takes an `engine:ovis` reading as a witness only next
to a word of the text layer), so it could add nothing. The page summary's
line for such a reader says `not asked: Vision found no words to confirm
or dispute`; it counts no call and no failure, and the other pages go in
the same batches. A page sent before Vision answered is read as before.
`scan --blank-check ocr` (and
`show-through`, the default) confirms a
blank side with its first Vision pass, before the upside-down look: a side
the pixel rule calls blank whose few marks Vision reads only the right way
up is dropped.

Methods considered: (a) the direction of Vision's line corners, (b) reading
a reduced copy at several orientations, (c) pixel statistics. (a) costs
nothing: it reads the result of the pass that is made anyway. (b) costs a
Vision pass per orientation: the accurate level on a 1024 or 1536 px copy
took about as long as the full page (~200 ms), and the fast level on a 1024
px copy matched only 45 % of the upright words and almost none on turned
pages. (c) was not built: line profiles tell 0°/180° from 90°/270° but not
0° from 180° without glyph-shape rules, and (a) was already right on every
page in the measurements. Geometry against a second reading: the first
pass's boxes could have been mapped into the upright frame instead of
reading the turned page again. Over the 198 turned pages below, Vision's
bag-of-words error (missing or extra words, order ignored) was lower on the
upright re-reading on 74 pages and on the first pass on 55 (69 equal); the
totals favour the first pass (1,259 against 1,700) only through three pages
(`rd_w2`, `rd_w2_trap`, `fine_5pt`) where Vision misses a block of small
print on the upright page and reads it on the turned one. Without them the
re-reading is better (793 against 915). With the re-reading a turned page
reads as the same page scanned upright, and the second reading is what
confirms the turn.

*Measured* (synthetic pages, `tools/synth` orientation family; 66 pages
from the 19 stress pages and the 47 realistic ones):

| Variants | Pages | Right | Left as scanned | Wrong turn |
|---|---|---|---|---|
| upright (`clean`) | 66 | 66 | 0 | 0 |
| turned 90° / 180° / 270° | 198 | 198 | 0 | 0 |
| EXIF tags 1 to 8 (4 pages) | 32 | 32 | 0 | 0 |
| one turned block on an upright page | 128 | 93 upright | 35 | 0 |
| a large picture over a letter, 4 turns | 4 | 4 | 0 | 0 |
| near-empty (one line of 8 characters) and blank, 4 turns | 8 | 0 | 8 | 0 |

The lowest confidence of a decision on a whole page was 0.92 (a margin
stamp); the 35 mixed pages left as scanned had confidences 0.57 to 0.79,
and one more (the 5 pt page above) was left as scanned by the check of
the second reading. Tilt (6 pages × 4 turns, rotated after the turn): at
±5° and ±15° all 96 pages were turned right; at ±45° Vision read almost
nothing (0 to 4 characters a page) on all 48 pages, which were left as
scanned. Deskew would not help orientation within ±15°, and on these pages
a tilt of 45° was beyond what Vision reads. The small tilt a sheet takes in
the feeder (up to 3°) is straightened before this step by the page geometry
(Page geometry, under Document flow), which runs first; the turn is applied
to the placed page.

Vision's text (`synth score`, 66 pages a variant): on turned pages with
orientation off, the word error (word-level edit distance against the truth,
order counted) is 89 % to 97 %, because the lines come out in the turned
page's order; turned upright it is 31.1 % to 31.2 %, the same as the upright
pages' 31.2 %. Upright and EXIF pages give the same text as before the
change on every page but one, which differs by one word between any two
runs of the same binary (Vision is not deterministic there). On upright
pages the orientation step adds a header read and one pass over Vision's
lines: 66 upright pages, Vision only, took 11.72 s before the change and
11.87 s with it (means of 5 interleaved runs; the runs of each spread over
2.7 s), so the overhead is under the noise of the measurement.

The readers (`synth score` word error; 27 pages: the 19 stress pages and 8
realistic ones, each upright, turned three ways and, for 4 pages, with EXIF
tags 1 to 8): on upright pages Paddle (blocks) and Ovis (whole page) gave
the same score on all 27 pages before and after the change (25.7 % and
24.5 %). On turned pages with orientation off, Paddle's error was 43 % to
82 % and Ovis's 28 % to 32 %; turned upright, 25.4 % to 25.7 % and 24.5 %,
the same as upright. On the 18 EXIF-tagged pages that both runs read in
full, Paddle's error fell from 3,801 words to 1,259 and Ovis's from 1,472 to
1,228 (before the change the block crops and masks of a tagged page did
not match its pixels, and Ovis got the file as stored).

Memory: a tagged or turned page holds two full-size buffers while it is
turned, one of them only until the permutation ends. For a 12000 × 8292
colour page that is 2 × 398 MB (4 bytes a pixel), 2 × 99.5 MB for grey. A
run of that page, turned 90° by detection, with a block reader and a page
reader, peaked at 1.10 to 1.36 GB (macOS peak memory footprint, 3 runs);
the same page upright, with the same readers, at 0.33 GB. Beyond the
rasters: the retagged JPEG of each turned page is kept beside its file
until the run ends (the PDF embeds it), and the page as shown for a page
reader is first encoded as PNG in full; only then is its size checked
against 32 MiB and a JPEG made instead.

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
   PaddleOCR-VL 1.8 and OvisOCR2, run by this repository's engines
   (`engine:paddle`, `engine:ovis`, optionally `#model-dir`; opt-in, see Local
   model engines) or served by LM Studio on the Mac. Whole pages therefore
   stay on the Mac. LM Studio is not needed when only the engines are used.
   A reader is a local engine child process, an HTTP endpoint (LM Studio's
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
     page is decoded once and all its crops are cut from that decode. The
     crop's rectangle takes in text of other blocks where it reaches them (a
     column next door, a line within the margin, the lines of a block nested
     in an L-shaped one), and a reader reads what it is shown, so most of
     that text is painted out before the crop is encoded
     (`pipeline/crop/mask.rs`). Erasing the block's own ink is worse than
     leaving a neighbour's in view, so the mask leaves a pixel alone whenever
     its owner is uncertain. What is painted is another block's line,
     Vision's text quadrilateral (so a skewed line covers only its text),
     grown by 0.2 of its height (on the synthetic pages ink continues past
     Vision's boxes by under 0.1 of the line height for nine lines in ten).
     What is never painted is the block's own lines and their words, each
     grown by 0.15 of its height, and, outside the neighbours'
     quadrilaterals, its lines grown by 0.3: the gap between an own line and
     a neighbour's is contested and stays, so a neighbour's ascenders or
     descenders near the block's own text can stay in view. Growing never
     shrinks a shape: a quadrilateral that is not nearly a parallelogram is
     grown as its bounding box, and corners that are collinear, cross or
     are not finite are not used (an own line or word is then protected by
     its box, a neighbour's line is not painted, and a block with an own
     line that cannot be placed at all is not masked). Each painted region
     takes the per-channel median of the unpainted pixels around it, so a
     dark callout is painted dark; a region whose border pixels are too few
     or disagree is left as it is. A block's mask is planned in bounded
     work: lines are indexed by bands of rows, a crop whose mask would need
     over 262,144 spans, or a page whose masks would keep over 32 MiB of runs,
     leaves the rest unmasked. The crop keeps its size, so the model's pixel
     limits are as without a mask. A crop that no painted run touches is cut
     exactly as without a mask, and so is a crop whose page is not 8-bit grey
     or 8-bit RGB without alpha (its own format is kept), whose painting
     buffer would be over 64 MiB, or whose pixels cannot be had. Vision's
     boxes, the crops and their masks are all in the pixels of the page as
     shown, upright (Page orientation, above), so a page whose file carries
     an orientation tag, or that was turned, is cut and masked like any
     other. The dispute
     tiebreaker's pictures are not masked; they keep neighbours out with
     their own padding rule (Dispute tiebreaking, below).
   - OvisOCR2 reads **a whole page per call** with the prompt its model card
     documents, verbatim. It is a Qwen3.5-0.8B vision-language model after OCR
     post-training. It answers in Markdown with HTML tables and image
     placeholders; a cleaning step removes only that markup before alignment,
     and nothing that could be printed (a masked number such as
     `***-**-NNNN` is kept).
2. **Blind reads, in parallel.** A reader never sees Vision's text. (Tested:
   when shown Vision's draft, Haiku copied the "B-l" error on the PNG; blind
   reads got "B-1" every time.) Calls to hosted and LM Studio readers, of both
   scopes, share one pool of worker threads (8 by default; 1 to 64 allowed).
   Engine readers do not use the pool: they take whole batches on one extra
   thread, the batch lane (see Local model engines). A failed call, a failed
   engine batch item, or a crop that cannot be cut, costs only its own
   reading.
3. **Alignment and guardrail.** Each reading is aligned, word by word, to the
   Vision words it covers, in layout order: a page reading covers every
   word, a block reading only its block's words. The alignment follows word
   order, never line breaks. A reading fails when more than 30 % of the words
   differ from Vision's **and** more than 2 words differ: the percentage
   alone would throw away one good fix in a three-word heading. Vision's
   confidence is not an input. Positions always come from Vision's word
   boxes. A reading that passes is **class A**. One that fails (a table read
   row by row where Vision lists columns as blocks; "label: value" lines
   where Vision lists a values block and a labels block) gets one more try:
   the order in which it has Vision's lines is found block by block, it is
   aligned once in that order, and the same guardrail applies, every word
   counted. A reading whose span lies within one block is not tried (a
   block's lines are found in the block's order, so the order cannot
   change). If it passes it is **class B** (summary: *kept re-ordered:
   confirms and disputes only*); otherwise it is discarded. A class-B
   reading's words are placed by their text alone, so it votes `Same` where
   it has Vision's word, a different text only where the pairing is
   unambiguous (the two words are similar, the reading's text appears
   nowhere in Vision's span, and Vision's text nowhere in the reading), and
   never "missing"; its unmatched words are not listed as insertions.
   Limits of class B:
   - The guarantee is about automatic replacement before the tiebreaker: a
     re-ordered reading's text can reach the PDF only if the tiebreaker,
     looking at the image, picks it. Re-ordered readings can therefore cause
     extra tiebreaker requests (word crops sent to the configured hosted
     tier).
   - A re-ordered reading's pairing is a text alignment, not confirmation of
     the printed cell. Its `Same` can veto a valid fix (a reading that has
     the same text in another cell still agrees with Vision's word), and its
     dispute can name a neighbouring cell.
   - A reading of another page, or one with substituted text, can pass the
     second try when it shares most of its words with the page.
   - A short reading can pass the guardrail in layout order as class A: it
     fails only when more than 2 words differ, so two substitutions in an
     interleaved reading of a few words meet the count floor whatever their
     share (as can a few in a long reading, within 30 %). The moved rule
     below keeps two such readings from swapping a small table's cells.
4. **Decisions.** Each Vision word gets one:
   - **Keep:** no reading votes on it, or every reading agrees with it.
   - **Replace:** no reading agrees with Vision (class A or class B), and
     exactly one distinct different text has two or more class-A votes, two
     of them neither moved nor beside an insertion (below). Class-B votes never count toward a replacement and never make one; a
     class-B reading that agrees with Vision stops it like any reader that
     agrees. So the replacements are always a subset of what the class-A
     readings alone make, with the same texts. The replacement is applied
     only if it is
     similar to Vision's word (character edit distance at most half of the
     longer length). Two readers agreeing on an unrelated word are most
     likely both misaligned, so that case becomes a dispute.
   - **Dispute:** anything else where a reading differs, including a reading
     that omits the word, and a replacement a class-B reading stopped.
     Vision's word stays until the tiebreak below.
   - **Moved rule:** a class-A reading of a small table read in another
     order than Vision's (Vision `100 / 110 | 120 / 130` by columns, a
     reader `100 120 110 130` by rows) passes the guardrail when few words
     differ, and two such readings agree on each other's cells. A reading's
     text for a word is *moved* when it is (exactly, or but for a count) the
     text of another Vision word of the reading's span that this reading
     does not read as Vision does (taken from there), or when this reading
     has the word's own Vision text in another word's place or as an
     unpaired word (displaced). A
     moved vote disputes like any other but does not count toward the two
     votes a replacement needs. A fix whose text the reading also reads in
     its own place is not moved (Vision `100 / 1O0`, readers `100 100`,
     replaces). A one-word span has no other word to take a text from, but
     its reading can still be moved: when the reading also has an unpaired
     word that is (exactly, or but for a count) the word's own Vision text,
     the word counts as displaced. Limits:
     - Matching is exact or by a count, so a cell moved from a cell that
       Vision misread can be missed when Vision also misread the cell it
       lands on (the generated swap families show no wrong replacement where
       Vision misread at most one word of the page).
     - A swap that also changes word boundaries or punctuation is not
       caught: Vision `11000 | 12 000` read as `12000 11 000` pairs texts that
       match no Vision word, and Vision `110.00 | 120.00` read as
       `120,00 110,00` pairs texts that differ from Vision's (`110.00`
       against `110,00`) in more than a count.
     - A right fix whose text is also another word of the span that the
       reader misread or left out becomes a dispute: repeated values and
       repeated headers can hold a valid fix back when a reader slips on
       another copy.
     The rule only turns replacements into disputes.
   - **Beside an insertion:** a reader that splits a printed word in two can
     slip a count across the split (Vision `$1,000`, two readers
     `$1, 0000`): the alignment pairs `0000` with `$1,000` and leaves `$1,`
     unpaired, and the count rule does not see it (`0000` and `$1,000` do
     not differ only in a count). A class-A different text whose reading
     word has an unpaired reading word (an insertion) right before or after
     it disputes like any vote and stays a candidate, but does not count
     toward the two votes a replacement needs. An insertion elsewhere in the
     reading changes nothing. Limits: a block reading that also reads a word
     past its block has that word as an insertion, so its fix of the
     block's first or last word does not count; and a split without a slip
     is held back the same way. The rule only turns replacements into
     disputes.
   - **Count rule:** a word where any two of Vision's text and the readers'
     different texts (of either class) differ only in how many times a
     character repeats is never replaced, whatever the agreement; it is a
     *count dispute* (summary label `(count)`). Readers miscount runs of one
     character (masked numbers `***-**-5336` against `***-***-5336`, `1000`
     against `10000`, dots, dashes, doubled letters), and two of them can
     agree on the same wrong count, so agreement is no evidence about a
     count. The relation: the texts are different, and equal once every
     maximal run of one character is collapsed to one (after trimming
     surrounding whitespace, case-sensitive, by exact Unicode scalar value,
     no normalization). So a count slip together with any other difference,
     a different dash (`***–**–4821` against `***-***-4821`), case,
     punctuation, or a full-width against an ASCII character, is an ordinary
     difference, decided by the other rules. A
     repeated group of several characters (`*-*-*` against `*-*-*-*`) is not
     a run and is compared as any text is. A run split over several words is
     aligned word by word: when the count changes the number of words (Vision
     `* * *`, a reading `****`), the reading's word is paired with one of
     Vision's, which then differs in count; Vision's other words of the run
     get `Missing` votes (ordinary disputes); a reading's extra words are
     insertions, never placed and never candidates. The rule only turns
     replacements into disputes.
   - **Fill-equal is `Same`** (`scand::correct::fill::differ_only_in_fill`).
     Nobody can or should count leader dots or the characters of a blank's
     underline, so a reading's word that the alignment pairs with a Vision
     word and that differs from it only in a fill run's length or characters
     votes `Same` (both classes): Vision's text is kept, the reader confirms
     Vision's word (which stops a replacement by others, as any agreeing
     reader does), and there is no count dispute and no tiebreak. That is
     the only thing fill changes: alignment, the guardrail's counts, class A
     and B, moved texts, votes beside an insertion and the count rule see
     the words exactly as they are, and nothing is ever rewritten or deleted
     because of fill. The definition is strict. Fill characters come in
     families: dots and leaders (`.` `·` `․` `‧` `．`, `‥` as two, `…` `⋯`
     as three), underscores (`_` `‗` `＿` `﹍` `﹎` `﹏`), dashes and rules
     (`-` `‐` `‑` `‒` `–` `—` `―` `−` `﹘` `﹣` `－` `‾`, `⸺` as two, `⸻` as
     three, box drawing U+2500–U+257F), `=` `＝`, and `~` `～`. Bullets (`•`
     `●` `∙`) mask digits (`••••1234`) and are never fill, nor are stars,
     `#`, `x`/`X`, digits or letters. Within a word a fill run is a maximal
     stretch of one family's characters standing for three or more, where a
     full stop or hyphen belongs to it only if the whole stretch is that one
     character (`end.` before `_____` keeps its full stop; `-` before `———`
     is text); a stretch of dashes standing for fewer than five with a
     letter or digit on both sides (`A---B`, `12----34`) is a separator, not
     a run. Two words differ only in fill when both have runs, as many, pairwise
     of one family, with byte-identical text before, between and after them:
     `Total.....100`/`Total...100`, `wait...`/`wait…`, `........`/`...`,
     `Name:____`/`Name:__________`. Not: `wait...`/`wait`, `..`/`.....`,
     `end.____`/`end____`, `Balance...-5`/`Balance...5`, dots against
     underscores, `A---B`/`A----B`, `••••1234`/`•••1234`: those are decided
     as before (a count dispute where the rule says so).

     *Known limit, deliberately left:* a reader that tokenises a leader
     differently from Vision (Vision `Title.....12`, the reader `Title`
     `.....` `12`, or `Title 12` with the leader left out), a reader whose
     rule is another family (Vision's `_________` for a receipt's printed
     `-----` line), and a reader whose many leaders all differ in length
     (every such word counts as differing toward the guardrail, so the
     reading can be set aside or kept re-ordered) are aligned and judged as
     any reading is. That leaves some disputes, `Missing` votes and
     insertions; it makes no replacement the rule-off code would not. On the
     synthetic everyday set (362 pages, two engine readers aligned per page
     against Vision), 52 pages hold a fill run; of the Vision words with a
     run, the readers matched 1 by the rule alone and none exactly, paired 19
     with a word of another family or other text, 19 with a word that has no
     run (a split or omitted leader), and left 13 unpaired, outside readings
     the guardrail discarded; readers also had 47 fill runs as words of
     their own that Vision had glued or lacked. On that set fill mostly
     marks rules and blanks, where the readers' tokens and families differ
     from Vision's, so the rule's gain there is small; its gain is on
     leaders and blanks that the readers tokenise as Vision does.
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

### Dispute tiebreaking (built)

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
  original JPEG as lossless grayscale PNG, padded by a quarter of the page's
  median line height, and never pass 4000 px on a side. Vertical padding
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
  in the picture that is sent, and some crowded pictures that were refused
  before fading existed are now sent. A dispute is not asked,
  and is counted with its reason, if its word's box is unusable, if its
  picture stays crowded, or if the picture would be too large (over 4000 px
  even at 1×, or over 16 MiB). Model cost follows pixel count, not file
  size.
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
- **Answer.** One strict JSON object that maps each dispute key to a
  candidate letter or `"?"` (for count disputes, the object above). One
  surrounding code fence is tolerated, and only JSON whitespace around it;
  any other shape, or any key that was not asked (an image number, a key in
  upper case, a key of an earlier call, so a reply replayed for a retry),
  makes the whole reply invalid. An answer is never mapped to a dispute by its position or by a
  guess. The disputes whose answer was invalid are asked again, with new
  keys: once all together, then, if two or more are still invalid, in two
  halves. So one request makes at most four calls. A dispute still invalid
  after that stays open for the next tier; a retry that fails leaves it
  invalid.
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

Measured on the 120 synthetic pages of the tiebreak test set (readers
`engine:paddle` and `engine:ovis`, tier `claude:haiku` at the `document`
level; 1861 disputes), two runs each of: the code before keys, lone
omissions, fill-only and fading (*before*); that code with keys, fill-only,
fading and lone omissions asked, measured with lone omissions on and before
the digit guard, the run-wide keys and the stricter fill-only and fading
rules (*lone omissions on*); and the current code with its defaults, lone
omissions not asked (*current default*):

| | before | lone omissions on | current default |
|---|---|---|---|
| disputes asked | 1038, 1040 | 1655, 1657 | 1029, 1029 |
| not asked: no alternative / lone omission | 654 | 0 | 652 |
| not asked: crowded | 121 | 189 | 117 |
| not asked: fill only | (asked) | 13 | 13 |
| invalid answers | 28, 0 | 0, 0 | 0, 0 |
| fixing rulings (Vision wrong, ruling right) | 67, 79 | 87, 93 | 68, 74 |
| harmful rulings (Vision right, ruling changed it) | 2, 14 | 11, 22 | 3, 1 |
| bag error % (clean / mix / single, all / orientation) | 1.98–1.99 / 4.65 / 6.76–6.94 / 3.78 | 2.05–2.07 / 4.36–4.43 / 6.81–6.82 / 3.94 | 1.98–2.03 / 4.72 / 6.97–6.98 / 4.11 |
| digit-string failures per 1000 (same groups) | 25.0–27.9 / 44.6 / 84.9–85.5 / 36.8 | 25.0 / 41.4 / 83.2–84.4 / 36.8 | 25.0 / 44.6 / 84.9–86.0 / 36.8 |

With the current defaults no reply was invalid and no retry was needed; of
the 4 harmful rulings, 2 (one run) were count disputes on masked numbers
(`***-**-5336` read as `***-***-5336`) and 2 (one per run) were a trailing
period added to a name. Not asking lone omissions gives up their fixes
(the mix group's bag error is 4.72 % instead of 4.36–4.43 %) and removes
no real word.

Lone omissions, measured with lone omissions on (before the digit guard):
578 of 654 asked (74 crowded, 2 fill only); 8 and 13
fixing rulings (mostly a stray `•` or `_` removed), 6 and 11 harmful ones
(a real word removed: initials, names, a state code, mostly on clean
pages), no harmful ruling on a digit. Faded neighbours: 9 disputes asked
that were crowded before (most crowded pictures stay refused, because the
other line's box covers a word of the line itself); 2 fixing and 0 harmful
rulings in each run. The fill-only disputes have no word in the truth (rule
lines); the scorer ignores a dash rule but not an underscore one, so keeping
Vision's `_________` costs one word of bag error on each of the pages where
the reader's dashes were chosen before. A run of the old code answered 40
disputes of one request by picture number, which made them invalid; no run
of the current code had an invalid answer, so no retry was needed. Harmful
rulings on disputes both versions ask vary from run to run (2 and 14 for
the old code): most are a candidate from the wrong place on the page (a
reader that read a table in another order), picked as if the model looked
at another picture.

### Words Vision missed (built, on by default)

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
runs before the pipeline, so a side dropped as blank never reaches this
stage; a test (`src/scan/job/tests.rs`) pins that the same sides are dropped
with and without the stage. In the pipeline the stage is in two parts.
**Planning** (regions, the two Vision reads, every gate before `witness`,
and the witness bands) needs only the page, Vision's first pass, the layout
and the bleed-through step, so it runs on a thread of its own beside the
readers: it starts once Vision's first pass and the bleed-through step are
done, while the blocks are cut and the engines read, page after page in
page order. Vision's first pass is over by then, so its reads never wait
behind the stage's (and a daemon runs one job at a time). **Finishing**
needs the readers: the witness reads its bands only once every reader call
of the run has returned, in exactly the requests of the serial stage (see
Schedule below), so the planning waits for the readers at the first page
where the serial stage would have read bands; then the last gates
(`finish_with`: the extra copies, `cap`, `ceiling`) run on each page after
its correction. So the stage's Vision and Paddle calls cannot delay a
correction's, the readers' batches are the same as without the stage, and
the witness's requests are the same as the serial stage's; its planning time
is hidden behind the readers up to that first band read, and the rest comes
after them. If the run unwinds before its readers are joined, the stage
reads no band and its plans are dropped. It does not run when a read of
Vision's first pass did not answer in time, and the first crop read of its
own that does not answer stops it for the document (see Vision read time
limit): every page keeps its text without added words.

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
every page, as it did when the stage ran only after the readers: the
planning done beside them is dropped.

**Schedule.** The witness requests are exactly those the serial stage made
(`pipeline::schedule_missed`): page by page, before a page the bands waiting
are all read (partial batch included) if they hold more than a quarter of
the budget, and after a page they are read in whole batches once a batch of
them waits; the rest at the end. Each page's room is what that leaves, so
every request has the same bands in the same order and the same batch
boundaries. The planning runs beside the readers only up to the first point
where the serial stage would have read bands: it waits there until every
reader call has returned, reads them, and goes on after the readers. With
batches of 48 bands and a 256 MiB budget, a document whose risky words make
fewer than 48 bands in all (and at most 64 MiB of them, a quarter of the
budget) is planned wholly beside the readers; a document with more is
planned beside them up to the page where its 48th band is made (or, before
the next page, its waiting bands pass 64 MiB).
A test (`pipeline/tests/schedule.rs`) runs a frozen copy of the serial
stage beside it on made-up documents and checks the requests, the plans and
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
batches: its Vision calls run beside them, and the witness's Paddle calls
come after the batch lane has finished. A pipeline test
(`src/pipeline/tests/missed.rs`) runs two batching readers that correct one
word and dispute three others, and checks that the replacements, disputes,
held words, the lines without the added words and every reader batch are
identical with and without the stage, and that the witness bands come after
every page batch. Others check that the second pass reads while an engine
batch is in flight, that no band is read before the lane is done (bands past
the hold make planning wait for it), and that a planning thread that cannot
start gives the same result planned after the lane.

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
| stage time: second Vision pass + witness bands | 331 s + 107 s | 225 s + 28 s | 70 s + 18 s |
| stage time per page | 1.10 s | 0.64 s | 0.24 s |

The six other real pages are images 12,000 pixels on their long side; they
hold 1,721 of the 2,562 added words, every word the cap drops, and every
cap-exempt word past the cap (a cap proportional to Vision's word count
binds there, because Vision reads a small share of such a page's words).
The synthetic set's thresholds of the ink, ghost and turned gates were set
on that set, so its figures are optimistic. Against the run without the
stage (a separate run, whose Vision text differs on 1 of the 400 real
pages), the 400 real pages gain 362 / 1,642 tokens and add 10 / 91 unmatched
ones; the difference from the table is that one page.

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

### Bleed-through of the other side (built, on by default)

**Where it stands.** With `remove`, the show-through is first lifted from
the pixels the readers read and the picture is made from (Show-through
removed); this
step then judges the words Vision still reads on those pages (ghosts
darker than the careful lift's gate, faces whose fit is no show-through).
`keep` turns off both.

**Problem.** On thin paper, the print of a sheet's other side shows through,
faint and mirrored. Vision reads some of it as words: on a real thin sheet,
50 words on a back that holds about 20 printed words of its own. Those words
reach the text layer, split the page into extra layout blocks, and are sent
to the readers, which disagree on them (Paddle's readings of 6 of the back's
11 blocks were discarded) or run away (OvisOCR2's page reading of the back
was cut off at its token limit after about 95 s).

**Default.** On: `bleed::DEFAULT_SETTING` (`src/bleed.rs`) is `remove`, the
one place the default is chosen; the CLIs and the configuration take it from
there. `keep` (`--bleed-through keep`, config key `bleed_through`) leaves
every word. A wrong removal loses a real word from the text layer, a kept
garbage word costs a few wrong characters, and the rule has been measured on
one real sheet only.

**Rule** (`src/bleed.rs`). In a duplex job both sides of a sheet are at hand.
Each side is decoded once, to grey, and reduced to about 150 dpi. A word
Vision found is bleed-through when all of these hold:

1. *Match.* The word's patch (its box plus 0.3 of its height) correlates with
   the other side's pixels, mirrored left to right, at normalized
   cross-correlation 0.45 or more, at the best shift within 0.2 in (whole
   working pixels, never past it: 30 at 150 dpi; the two faces are scanned
   by two sensors and never registered exactly; on the real sheet the shift
   was 2 to 3 working pixels, about 0.02 in). The search is coarse to fine:
   every shift on a raster reduced four times, then the best 3 refined. The
   correlation's cross sum is taken in `f64` over the word's centred values
   and the other side's sums of levels and of squares in whole numbers, so a
   long, nearly white patch loses no precision.
2. *Distinct.* The best correlation 0.06 in (a character's width) to twice
   that away from the best shift, across or down, is at least 0.05 lower. A
   ruled line matches a rule behind it at every shift along it, a form's
   boxes and a row of repeated digits at several: such a match says nothing
   about where the word comes from, and the word is kept. On the synthetic
   set this keeps 28 of 4,342 bleed-through words that would otherwise go
   (their print behind was itself repetitive); no real word there needed it.
3. *Faint.* The word's contrast (5th to 95th percentile of its patch) is at
   most 0.5 of the matched patch's contrast, and the matched patch is print:
   60 grey levels of contrast or more.
4. *Explained.* Fitted as a straight line (slope at least 0) of the matched
   patch, as is or blurred once or twice by a 1-2-1 kernel (the paper spreads
   ink), the word's patch leaves at most 20 grey levels of darkness (the
   spread of the leftover from its 5th to its 98th percentile), and no
   8-connected group of more than 6 working pixels left 32 grey levels or
   more darker than the fit. The spread alone misses a small stroke of the
   word's own: in a 2,000-pixel patch with 500 pixels of bleed-through (other
   side 30, word 204), 1,480 of paper and 20 of the word's own ink (190, over
   paper), the 98th percentile does not reach the 20, but they are one group
   of 20 pixels 49 levels darker than the fit, and the word is kept
   (`bleed::tests`). The size 6: of the words that pass every other
   condition on the synthetic set, the 5 that hold print of their own
   (mixed) have groups of 14 to 34 pixels, and 4,032 of the 4,121
   bleed-through words have none; 6 is under half the smallest mixed group
   and gives up 50 bleed-through words (groups of 7 to 50 pixels, the
   paper's noise over dark print). Light print over bleed-through, run
   together with it into one word, or a rule or digit of the side's own,
   leaves its strokes and is kept.

A word whose contrast is over half the grey range, whose search area on
the other side holds no print, whose patch is under 4 working pixels or off
the page, or whose own patch is flat, is passed without a search. The mirror
is taken in each file's own frame (before any turn of the orientation step);
Vision's boxes are mapped back through the page's turn. Two sides whose widths
or heights differ by more than 2 %, or that were scanned at different
resolutions, are not compared (the sizes are read from the files' headers
before anything is decoded).

**The rule's theoretical boundary.** Print whose pixels are a straight-line
function of the other side's, at the mirrored place, is what bleed-through
is, so the rule would also remove a lighter, mirrored and exactly aligned
reprint of the other side's print. No real document holds one; it marks the
edge of what pixels alone can say, not a case to guard against.

**No partner, no judgement.** A side whose other side is not in the run (a
`scand process` run without `--duplex`, the odd last image, a side whose
other side was dropped as blank, a sheet with other than two sides) is not
judged. Faintness alone cannot tell bleed-through from pencil, light grey
print or a faded stamp, and the cost of a wrong removal (a real word gone from
the text layer) is higher than the cost of a garbage word kept.

**Pairing.** `scand process --duplex`: images 2k and 2k+1 are the front and
back of sheet k. `scand scan`, the daemon and the recovery of a job at
start-up all call `spool::sheet_pairs` on every side record of the job (the
blank ones included). The spool numbers sides in the order the scanner
starts them and starts a new sheet number at each front, so a duplex sheet
is its front and then its back, at consecutive indices, with one sheet
number. Two records pair only when exactly that holds and both completed.
Any other sheet pairs nothing: one face only, two records of one face (a
damaged or hand-edited manifest), more than two records, a back before its
front. After the first sheet that is not a front and its back, no later
sheet pairs either: a scan of front 1, front 2, back 1 (the second sheet
pulled in before the first one's back) numbers back 1 as sheet 2's, and
from there the numbers no longer say which back is behind which front.
Stderr gets the count of sheets not checked and the kinds of reason. The
pairs are then mapped to the kept sides, so a side whose partner was dropped
as blank has none. The orientation step runs before the bleed-through step,
on Vision's first reading, and the step maps Vision's (upright) boxes back
to each file's frame.

**Where it runs** (`src/pipeline/sheets.rs`). Right after Vision and the
orientation step, before layout and before any crop is cut: the sheets are
judged 4 at a time, the bleed-through words leave Vision's page (a line that
loses all its words goes; one that keeps some is trimmed to them), and the
page that every later step cuts from (block crops, page-reader payloads, the
OvisOCR2 page reshape, the missed-words stage, the dispute tiebreaker's word
pictures) is the page as shown with those words painted out with the paper
colour around them (the neighbour mask's painter, each word grown by 0.2 of
its height, never over the protected zone of a kept word, or of a kept line;
a line that lost a word between two kept ones is protected piece by piece,
so its zone does not bridge the removed word). On a side where at least 3
words are bleed-through within 2 working pixels of the median shift, and
those are more than half of its bleed-through words, the rest of the other
side's show-through is painted out too: every working pixel behind which
the other side has print (60 grey levels or more) at that shift, that is at
least 8 grey levels darker than the side's paper, and whose darkness is at
most half of that print's plus 12 levels of noise; grown by one pixel into
neighbours that pass the same test against the print behind them or behind
the seed; minus the kept words' zones. No pixel as light as the paper is
painted, and no pixel darker than its print allows. Painting only the
removed words was not enough on the real sheet: OvisOCR2 still ran away on
the faint text that Vision had not read as words. This paint is for the
readers only: the PDF's picture is not painted (it is made from the page
with the pixel removal of Show-through removed, not this paint).

**Removal and paint agree.** The page is painted whole, once
(`Cutter::paint_page`: decode, paint, encode as PNG, or JPEG when the PNG is
over 32 MiB), and only a word whose place was all painted stays removed. A
page whose paint cannot be made keeps all its words, and its summary says
`removal skipped, N of M words judged bleed-through kept (why)`: its paint
runs over the mask budget (32 MiB of runs, counted while they are made), its
pixels over the painter's limit (256 MiB: a 600 dpi letter or legal colour
page is 135 or 171 MiB), a format the painter cannot paint, a decode or
encode failure, or the run's painted pages over `Options::paint_budget` (512
MiB). A removed word whose region had no reliable paper colour (the painter
leaves it) is kept and counted (`N kept (no paper colour to paint them
with)`). Nothing is reported as painted that was not.

**Memory and stopping.** Each sheet's decode (both sides, to grey, one at a
time) and each page's paint reserve their working bytes (8 bytes a pixel,
from the files' headers, before anything is decoded) from the run's crop
budget, the same pool as the block crops and the missed-words stage. The
painted pages the run keeps are counted against `paint_budget`; they are
dropped as soon as the blocks are cut and the page payloads made, unless the
missed-words stage or the tiebreaker still reads them, and then after those.
A run in which nothing reads the pages as shown (no reader, no missed-words
stage) paints nothing and removes the words (its summary says `not
painted`). The step checks the stop flag before it takes each sheet and
before it paints each page (a sheet not judged, or a page not painted, keeps
its words: `stopped`), and starts nothing when Vision has timed out on any
page of the run (the run ends with that error). The missed-words stage
reads the painted page and, in case the paint left something legible, drops
any word it would add whose centre, or half of whose box, lies in a removed
word's box grown by 0.2 of its height (gate `ghost`).

A page that loses no word is untouched: its input bytes to every reader and
Vision's geometry of it are as without the step. (Readings of such a page
can still differ between runs where a reader is not deterministic.)
Page-reader calls of a page that has a partner wait for the step (they are
not sent while Vision works), which costs throughput on duplex jobs. Each
page summary has a `bleed-through:` line of counts (words removed of
Vision's, lines removed whole, layout blocks before and after, time).

**Blank sides.** With `--blank-check ocr`, any word Vision finds on a
pixel-rule candidate keeps it, with either setting: a kept side only keeps
its garbage words out of the text layer through the pipeline.
`--blank-check show-through` (the default) puts the page at stake on the
rule and on the sheet pairing: it drops a side on which the rule judges
words bleed-through, whose page as scanned holds no darkness the
show-through does not account for (the own-mark guard), and that is blank
once the show-through is painted out (see Blank sides, "Blank apart from
show-through"; measured below). On a duplex sheet the joint blank decision
judges, a face Vision reads words on is dropped only on the same terms
(some words confirmed bleed-through, the guard clear, the same partner
rule), and the joint decision must call it blank too; ink left once the
show-through is painted out is measured there against what the joint
decision explains, by the production pixel count (Blank sides, "Duplex
sheets").

**How the thresholds were set.** `synth duplex` (README) renders invented
sheets (print on both faces, blank backs, light grey text backs, faded backs
at 0.3 contrast; its first 54 sheets, 108 sides, are the set the rule was
tuned on, and its 174 sheets with a faintly marked blank back are for the
blank check) at bleed strengths 0.10, 0.18 and 0.28, and labels
every pixel by where its ink comes from. `examples/bleed_eval.rs`
clears each sheet through `sheets::clear_sheet`, the run's own code (the
same size and resolution gates, the same rule, the same paint and its check),
labels each Vision word by the ink in its box (`mixed`: at least 8 pixels of
its own print and 8 of the other side's; `real`: 8 of its own; `bleed`: 8 of
the other side's; else `noise`), counts any removed `real` or `mixed` word
as a real loss, and writes the rule's measurements per word. The first rule
(match and faint only, correlation 0.6) removed 79 words with print of
their own, all faint words on the grey and faded backs at strength 0.28
whose mirrored place held print: their shape matched by chance and they
were faint. The explained condition separates them: the nearest such word
leaves 25 grey levels unexplained, the bleed-through words mostly under 15,
so the limit is 20. With that guard the correlation limit could fall to 0.45
(the real sheet's faintest bleed-through word correlated at 0.457). The
leftover's spread alone still let 5 mixed words through (their own print a
small part of the patch); the group-size limit keeps them (see the rule).

**Measured** (synthetic rows: the 54 sheets without marked backs; the
marked backs are under Blank backs of the synthetic set below).

| | words | removed | kept |
|---|---|---|---|
| synthetic, own print only (real) | 17,889 | 0 | 17,889 |
| synthetic, own and other side's print (mixed) | 5,560 | 0 | 5,560 |
| synthetic, other side's print only (bleed) | 4,342 | 4,071 (93.8 %) | 271 |
| synthetic, neither (noise) | 122 | 3 | 119 |
| real sheet, front | 205 | 0 | 205 |
| real sheet, back | 50 | 25 | 25 |

On the synthetic set the blank check (`ocr`) drops 1 side, which holds no
print of its own. The paint covered 6,019 of the 21.4 million pixels of the
sides' own print (0.03 %, on marks Vision did not read as words: no kept
real or mixed word lost a pixel) and 12.9 of the 20.8 million pixels of the
other side's show-through (62 %).

With `engine:paddle` and `engine:ovis` on 6 of the synthetic sheets (12
sides; the side's own truth compared token by token): Vision kept all 2,897
of its own-truth tokens (2,900 with the step: the regrouped lines read 3
more). Paddle's block calls fell from 232 to 153 and its discarded readings
from 46 to 5; its own-truth tokens went from 2,661 to 2,669 (15 read
without the step and not with it, 23 the other way, all on pages whose
blocks were regrouped). OvisOCR2 ran away (its reply cut off) on 6 of the 12
pages without the step and 2 with it; on 1 page (a light grey back at
strength 0.18) it read without the step and ran away with it, losing that
page's 129 own-truth tokens; elsewhere it lost 2. The run took 187 s instead
of 264 s.

On the real back, every removed word had contrast 21 to 31 grey levels
against print of 119 to 196 behind it, and all matched at shifts of -2 to -3
by -3 to -4 working pixels. The other 24 words were passed without a search
(too dark to be anyone's bleed-through, or no print behind them); one faint
word with no print behind it (correlation 0.20) was judged and kept. The real sheet with `engine:paddle` and
`engine:ovis`: the back went from 18 lines and 11 blocks to 9 lines and 5
blocks; Paddle read 5 blocks instead of 11, with 1 reading discarded instead
of 6; OvisOCR2 read the back instead of running away; the whole run took 10.7
s instead of 99 s. The step itself took about 0.1 s on the front and 0.6 s
on the back (decoding, judging, layout twice and painting the page). Vision
alone (nothing painted): 0.6 s for both pages.

At 600 dpi (a synthetic sheet scaled to 5,090 x 6,656 pixels, in colour on
cream paper, with the missed-words stage so the pages are painted): 29 and
43 words removed, both pages painted, 1.6 and 1.7 s of bleed-through work a
page; the run's peak memory 727 MB against 694 MB without the step, and 4.7
s against 6.4 s (the missed-words stage found nothing left to read).

On 296 synthetic pages of the everyday sample (Vision only), paired
arbitrarily with `--duplex` (unrelated pages, or variants of one page), 269
had nothing removed, 24 were not compared (sizes differ), and 3 lost 4
words in all, none of which is a word of the pages' text (misreadings of
the synthetic show-through and of a stapled bundle's marks). The other 293
pages' text layers were the same as without the step. `synth score`: each
of the 3 changed pages scored better (word errors 83 to 81, 154 to 153 and
135 to 134); bag error of the harsh single stages 8.04 % to 8.02 %,
digit-string failures 83.4 to 83.0 per 1000, the mix group's bag error 2.98 %
to 2.95 %, every other group unchanged.

Blank backs of the synthetic set (5 documents x 3 strengths): at strength
0.28 none is a pixel-rule candidate (the bleed-through is darker than 80 % of
the paper). Of the 10 candidates at 0.10 and 0.18, `--blank-check pixels`
drops all 10 and `ocr` drops 1 (the one on which Vision found no words).
`examples/bleed_eval.rs --truth` puts every sheet through
`--blank-check show-through` as `scand scan` does (default thresholds, the
own-mark guard included), and through `show-through` without the guard, to
show what it does. The drop counts below are "total (dropped as blank +
dropped as show-through only)":

| strength | blank backs | dropped, `ocr` | `show-through` | `show-through`, no guard |
|---|---|---|---|---|
| 0.10 | 5 | 1 | 5 (1 + 4) | 5 (1 + 4) |
| 0.18 | 5 | 0 | 5 (0 + 5) | 5 (0 + 5) |
| 0.28 | 5 | 0 | 5 (0 + 5) | 5 (0 + 5) |

`show-through` drops all 15 blank backs, and the guard keeps none of them.
The words on them that the rule does not judge bleed-through (1 to 10 on a
back: show-through words whose correlation is under 0.45, whose match is not
distinct (repetitive print behind), or whose leftover is over 20 grey
levels, and, on a few, words Vision read on bare paper, nothing behind them)
do not keep a back: a blank back holds 30 to 330 show-through words, so even
a 1 to 3 % miss rate would keep most of them. Printed sides: 267 (89 a
strength: the 93 of the first 54 sheets, among them the 6 light grey and 9
faded backs, and the 174 fronts of the marked sheets); none is dropped by
`ocr` or `show-through`, with or without the guard. The grey backs have ink
darker than 40 % of the paper and are never checked; the faded ones are
checked and kept for ink of their own.

The risk case: 174 blank backs with show-through and one faint mark of
their own (58 cases x 3 strengths): framed stamped words (about 4 mm high)
8, 15, 25 or 40 grey levels below the paper, anywhere, over the other
side's print or on bare paper, and non-text marks (3 or 4 curved pen
strokes) at 15, 25 and 40, over print or on bare paper. A mark lies "over
print" when at least a fifth of its ink is within 3 px of the other side's
print seen from behind, on "bare paper" when none is within 12 px, and
"near print" otherwise. Drops (total (blank + show-through only)), and why
the guarded `show-through` keeps the rest:

| mark | place | contrast | backs | mark read by Vision | `ocr` | `show-through` | `show-through`, no guard | kept by `show-through`, why |
|---|---|---|---|---|---|---|---|---|
| strokes | over print | 15 | 9 | 6 | 1 | 1 (1 + 0) | 9 (1 + 8) | 8 guard |
| strokes | over print | 25 | 9 | 5 | 0 | 0 | 8 (0 + 8) | 9 guard |
| strokes | over print | 40 | 9 | 5 | 0 | 0 | 9 (0 + 9) | 9 guard |
| strokes | bare paper | 15 | 9 | 0 | 0 | 0 | 9 (0 + 9) | 9 guard |
| strokes | bare paper | 25 | 9 | 0 | 0 | 0 | 8 (0 + 8) | 9 guard |
| strokes | bare paper | 40 | 9 | 0 | 0 | 0 | 9 (0 + 9) | 9 guard |
| stamp | over print | 8 | 13 | 5 | 1 | 11 (1 + 10) | 13 (1 + 12) | 2 guard |
| stamp | over print | 15 | 14 | 9 | 1 | 1 (1 + 0) | 14 (1 + 13) | 13 guard |
| stamp | over print | 25 | 10 | 8 | 0 | 0 | 10 (0 + 10) | 10 guard |
| stamp | over print | 40 | 9 | 7 | 0 | 0 | 6 (0 + 6) | 9 guard |
| stamp | near print | 8 | 5 | 3 | 0 | 3 (0 + 3) | 5 (0 + 5) | 2 guard |
| stamp | near print | 15 | 3 | 2 | 0 | 0 | 3 (0 + 3) | 3 guard |
| stamp | near print | 25 | 3 | 2 | 1 | 1 (1 + 0) | 3 (1 + 2) | 2 guard |
| stamp | near print | 40 | 3 | 3 | 0 | 0 | 3 (0 + 3) | 3 guard |
| stamp | bare paper | 8 | 12 | 5 | 0 | 10 (0 + 10) | 12 (0 + 12) | 2 guard |
| stamp | bare paper | 15 | 13 | 8 | 0 | 0 | 13 (0 + 13) | 13 guard |
| stamp | bare paper | 25 | 17 | 15 | 0 | 0 | 17 (0 + 17) | 17 guard |
| stamp | bare paper | 40 | 18 | 17 | 0 | 0 | 18 (0 + 18) | 18 guard |

With the guard, `show-through` drops no back whose mark is 15 grey levels
or more as show-through: of those 144 backs it drops 3, and all three are
dropped by the plain blank check too (a pixel-rule candidate on which
Vision reads no word: a stamp of 15 and one of 25 and strokes of 15, each
at strength 0.10 on the dense page; `ocr` drops them alike). At 8 grey
levels the guard does not separate a mark from the paper: of the 30 stamped
backs, `show-through` drops 24 (1 by the plain blank check) and `ocr` 1; the
guard's largest group on each of those dropped as show-through is 3 to 27
working pixels at 9 grey levels, where blank backs reach 24. Without the
guard, `show-through` drops 169 of the 174 marked backs.

Where a stamp lies over the other side's print, the bleed-through rule can
judge its words bleed-through and remove them, as their own ink is fainter
than its leftover limits (20 grey levels of spread, groups darker than 32):
142 words with ink of their own are removed on the 228 sheets, all on
marked backs (none on the first 54 sheets). What the paint does to the
marks:

| mark | place | contrast | backs | painted | with words of the mark removed as show-through (words) |
|---|---|---|---|---|---|
| strokes | over print | 15 | 9 | 8 | 6 (30) |
| strokes | over print | 25 | 9 | 9 | 4 (8) |
| strokes | over print | 40 | 9 | 9 | 0 |
| strokes | bare paper | 15 | 9 | 9 | 0 |
| strokes | bare paper | 25 | 9 | 9 | 0 |
| strokes | bare paper | 40 | 9 | 9 | 0 |
| stamp | over print | 8 | 13 | 12 | 5 (38) |
| stamp | over print | 15 | 14 | 13 | 8 (51) |
| stamp | over print | 25 | 10 | 10 | 2 (4) |
| stamp | over print | 40 | 9 | 9 | 0 |
| stamp | near print | 8 | 5 | 5 | 3 (10) |
| stamp | near print | 15 | 3 | 3 | 1 (1) |
| stamp | near print | 25 | 3 | 2 | 0 |
| stamp | near print | 40 | 3 | 3 | 0 |
| stamp | bare paper | 8 | 12 | 12 | 0 |
| stamp | bare paper | 15 | 13 | 13 | 0 |
| stamp | bare paper | 25 | 17 | 17 | 0 |
| stamp | bare paper | 40 | 18 | 18 | 0 |

The guard looks at the page as scanned, before the paint, so the paint does
not hide a mark from it.

How the guard's level and size were chosen: the bleed-through step was run
on every sheet once, keeping per side the shift and the painted runs, and
the guard's groups measured at levels of 6 to 15 grey levels on the 14
blank backs and 165 marked backs that `show-through` drops without the
guard. Per level, the largest group on a blank back, and the smallest on a
back with a mark of 15 grey levels or more (and the range on those of 8):

| level (grey levels) | 6 | 7 | 8 | 9 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|
| largest group, blank backs | 80 | 55 | 33 | 24 | 18 | 6 | 0 |
| smallest group, marks of 15 to 40 | 45 | 40 | 37 | 33 | 25 | 14 | 1 |
| groups, marks of 8 | 25 to 155 | 16 to 106 | 8 to 83 | 3 to 65 | 0 to 45 | 0 to 16 | 0 |

The level is the one with the widest gap between the two (9 grey levels:
24 against 33 working pixels), and the size is in the middle of that gap,
rounded down (towards keeping): 28. At every level the marks of 8 grey
levels overlap the blank backs: a mark that faint is not protected. The
fitted strength is within 0.03 of the sheet's true strength on all 14
blank backs, and a little under it (0.079 to 0.096 at 0.10, 0.154 to 0.179
at 0.18, 0.259 to 0.273 at 0.28).

Cost, on a quiet machine: the check (both sides of each sheet decoded,
judged and painted) took 142 s for the 193 sheets it cleared. The guard
measured 193 sides in 10.1 s, 52 ms each on one core, against 0.74 s a
sheet for the whole check as the driver makes it.

**Known limits.** A word that Vision ran together from real print and
bleed-through is kept whole. The thresholds were set on synthetic noise
and one real sheet from one scanner. The orientation step judges a page
before its bleed-through is removed. OvisOCR2 can still run away on a
painted page (1 of 12 in the sample above). The show-through paint also
removes faint real marks that Vision did not read and that lie over the
other side's print; they were not in the text layer anyway, but the readers
no longer see them. A faint stamp or note of a side's own that lies over
the other side's print can be judged bleed-through and removed (stamps and
strokes of 8 to 25 grey levels on the synthetic set). `show-through` does
not protect a mark of the side's own fainter than about 9 grey levels, or smaller than about 0.8 mm² at that level: at 8 grey levels the
guard keeps 6 of the 30 stamped backs, as it would keep paper noise of that
size, and `show-through` drops the other 24. The guard's level and size
come from synthetic paper (one tint, fibre texture and sensor noise, one
blur model of show-through); real paper with blotches, uneven lighting or
show-through that is not a linear blur of the print may keep more blank
backs (the guard keeps whatever it cannot account for), and a real mark
fainter or smaller than the synthetic ones is not covered by these
measurements. A mark the plain blank check drops (a pixel-rule candidate on
which Vision reads no word) is dropped by `ocr` and `show-through` alike:
the guard is not asked there. `show-through` keeps a back on which Vision
reads no word, or none the rule confirms, even when the show-through fails
the pixel rule (nothing places the other side behind it).

## Language-model access

Hosted models break ties between disputed words, and can write the file name
(see Filename). (The local readers are LM Studio over HTTP or the engine child
processes; see Local readers and correction.) One interface, two backends:

| Backend | How | Notes |
|---|---|---|
| (a) Claude Code CLI | Spawn `claude -p` (headless mode) | Uses the owner's Claude subscription; works from any language. The Agent SDK is only a wrapper around this CLI, so it is not a language constraint |
| (b) OpenAI-compatible endpoint | Plain HTTP to a local server or proxy (`openai:` or `lmstudio:`) | Built for tiebreak tiers, with the images as `image_url` parts, and for the file-name model, which sends text only. A direct Anthropic Messages API call with an API key is not built |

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

Whole page images go only to the local readers on the Mac, and the first
kept page's picture to Apple's name model on the Mac (below); a reader or
tiebreak tier at any other host is refused unless explicitly allowed. A
tiebreak tier, however, sees page content at every level. Each request holds
the candidate readings and a picture of each disputed word's line (which shows
that line's neighbouring words). At the `document` and `paragraph` levels it
also holds the surrounding text, with the disputed words as gaps and every
digit masked. The engine readers are child processes on this Mac: page images
reach them only through a pipe, and nothing is written to disk. A `claude:`
tier goes through the Claude subscription. Other models through the local
proxy send that material to their own providers (OpenAI for `luna`, DeepSeek
for `deepseek-flash`).

The file-name model (`--name-model`, Apple's model on this Mac by default) gets
the corrected text of the first kept page, its numbers as
printed: a reader at most 2,000 characters of it and no image, the Apple model on this Mac the page fitted to a
token budget, by default with the page's picture (`--name-input text`
sends the text alone), and that model also the next page with text when the first is
nearly empty or its title failed (see Model-written names). It goes to the
model named by `--name-model` and
nowhere else, under the readers' address rules (a host other than this Mac
needs `--allow-remote-readers`). With the default `apple` the helper beside
`scand` passes it to the Foundation Models service of this Mac and contains
no network code. With a `claude:` model this
text leaves the Mac, through the Claude subscription; with `lmstudio:` or a
local `openai:` URL it stays. `--name-model none`, or `--name-context none`,
turns the feature off: no model is asked. A model-written title and source are themselves document
text: they are in the file name, the opt-in notification and the spool manifest, and never in a log
line. The name may hold any digits the model writes, including numbers the page prints.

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

The two local readers can run in LM Studio or in this repository's own
engines. `engine/paddle/` and `engine/ovis/` are standalone Rust + Metal
(Apple's GPU programming interface) crates that run the same two models.
`scand` reaches them as the readers `engine:paddle` and `engine:ovis` (see
Engine readers). They are built for this program's exact
call pattern: one fixed prompt, greedy decoding (always the most likely next
token), all crops or pages known before the run starts, and batched decoding
of all of them at once. Generic features such as sampling, chat templates and
streaming are dropped. Each crate has an `ARCHITECTURE.md` with the forward
pass, the parity tests (token-for-token agreement with the reference) and the
timings.

They are licensed GPL-3.0-or-later, because they contain code adapted from the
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

The reader specs are `engine:paddle` (block scope, prompt `OCR:`) and
`engine:ovis` (page scope, the model card's prompt), each with an optional
`#model-dir` after it. They are opt-in. The default model directory is
scand's model folder, `~/Library/Application Support/scand/models/<engine>`,
which `scand install` provisions (see Models below); a missing one is a
start-up error that names the fix (`./install.sh`). LM Studio need not be
installed or running when only engine readers are used; `lmstudio:` readers
still work, and both kinds can be mixed (`src/reader/engine.rs`).

- **A child process.** Each engine is its own program, `paddle-serve` or
  `ovis-serve`, built from its GPL crate and never linked into `scand`. One
  server runs per reader, starts with the first batch (in the daemon, when a
  job's scan starts: `Reader::warm_up`) and keeps its model loaded until the
  process that started it ends: `scand process` or `scand scan`, or the
  daemon's job worker, which ends after its idle time (see The job worker).
  `scand` talks to
  it over stdin and stdout with a length-prefixed protocol: each frame is a
  4-byte length and a JSON object. A request is a frame followed by the
  images; the reply has one result per item. The server's first frame
  is a hello with the engine, the protocol version, the model fingerprint and
  its limits (items, bytes per item, bytes per request), and `scand` sends
  nothing above them. Images travel only through the pipe: no file is written.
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
  order, up to that many crops; OvisOCR2 is never joined. PaddleOCR-VL plans
  batches inside a request by its memory budget (about 48 letter-page crops
  each at the default 8 GiB) and runs the vision work of the next during the
  decode of the current one; across requests that overlap and its memory
  planning cannot engage. Each crop's tokens do not depend on its batch (the
  engine's determinism tests), so a healthy run reads the same text. It is
  off by default because it is not failure-equivalent: a request that fails
  as a whole loses every crop in it (up to 256 instead of 48); its deadline
  grows with it (23 min 20 s for 256 crops against 6 min for 48 at the
  default timeout), so a hung server is found later; the joined request runs
  before the other readers' batches queued between its parts, so the lane is
  no longer first in, first out; and the crop budget its crops hold is given
  back only when the whole request returns. The missed-words witness reads
  its bands in batches of 48 whatever the setting.
- **Failure.** One deadline covers both writing a request and getting its
  reply: the reader timeout plus 5 s a crop (PaddleOCR-VL) or 60 s a page
  (OvisOCR2) for each item of the request, so it grows with the request and
  one slow crop does not time out a large one. The request is written without
  blocking, so a server that stops reading cannot hold the caller. At most
  one reply frame may be pending, and a frame that nothing asked for is a
  failure. A failed or hung server (a missed deadline, a crash, a broken
  protocol, an unsolicited frame) fails that request only, so by default a
  hung engine costs at most one batch (48 crops or 64 pages) and is found
  within that request's deadline. Its process group is
  killed, and the next request starts a new server, at most once per document.
  An engine that panicked says so in its reply and exits, and that server is
  never reused. An item the engine cannot read fails alone. The document is
  still published, with Vision's text where no reader voted.
- **Stop.** Once the daemon's stop flag is set no request starts, and every
  wait of a call looks at the flag: the wait for the reader's state or for
  the GPU lock held by another call (every 5 ms), the server's start and the
  wait for the reply (every 0.1 s, `engine::STOP_SLICE`), and the write
  (before every write, an interrupted one included, and every wait for
  room). The request is given up, its server killed and reaped, and its
  items fail as stopped. A server killed for a stop has not failed: it does
  not use the document's restart. A stop therefore waits at most about 0.1 s
  for the lane, whatever the size of the request (the stopped document is
  not published, and the next start redoes it).
- **Timings.** Each server writes, per request, a line of phase timings and
  the request's own line on its stderr (counts and seconds). `scand` keeps the
  last 4 KiB of stderr for error details and, of each line, only the numbers
  of those two formats, matched exactly: the words and punctuation as the
  servers write them and every field a plain decimal number
  (`src/reader/engine/timings.rs`); any other line is never forwarded. The
  run logs one `engine request:` line per request, written from those numbers
  (items sent; preparation, vision, prefill, decode, steps, tokens, wall; the
  batches and patches of PaddleOCR-VL or the pages and rows of OvisOCR2; the
  server's and `scand`'s seconds), or says that the server gave none. With
  the stage timers (`timings:` lines: Vision pass 1, bleed-through,
  layout+crop+encode, the lane wait per reader, correction, missed-word
  planning and finish, PDF write, and for scans the blank check and naming)
  they go to stderr in `scand process` and `scand scan` and to the daemon's
  log. A server's line is kept only for a request the reader has sent and
  not yet logged, and at most 256 requests are kept per reader (older ones
  are dropped and the log says how many), so a server that writes lines for
  other ids, or a caller that never takes them, cannot grow the reader's
  memory. The limit of the guarantee: a logged line holds only numbers in the
  known format, but they are the server's numbers; a compromised engine
  process could still encode information in their digits.
- **Image limits.** The engine reads each item's image header before it decodes
  any pixel, and an image with a side over 40,000 pixels, over 250 megapixels
  or with an aspect ratio over 200:1 fails alone as a bad image.
- **Resolution.** `--paddle-max-dpi` (config `paddle_max_dpi`, default 200,
  50 to 2400) scales crops of a higher-resolution scan down to that
  resolution. `--ovis-max-pixels` (`ovis_max_pixels`, default 4,194,304, that
  is 2048 × 2048; 200,704 to 16,777,216) scales a larger page down to about
  that many pixels. Both defaults are provisional.
- **Strips.** Off by default, pending a check on real scans. `--paddle-min-pixels`
  (config `paddle_min_pixels`, default 112,896 = the model's own floor; 56,448
  to 112,896) is sent to the engine as the optional request option
  `min_pixels` only when it is below the default, so a default request is
  byte-identical to the requests of protocol 1 before the option existed (the
  version stays 1; an older server rejects the key as a bad request). The
  server's hello lists the optional options it accepts in `options`, and a
  client with a floor below the default refuses a server whose hello lacks
  `min_pixels` with `ReadError::EngineTooOld` (a message to rebuild and
  reinstall `paddle-serve` to match `scand`) before any page is sent; that
  refusal uses no restart, is remembered by the reader, and a default
  configuration ignores the field. The server takes `min_pixels` only in
  1 to 112,896, the model's own floor, so a request can only lower it.
  `--paddle-strip-lines` (config `paddle_strip_lines`, default 0 = off; 0 or 3
  to 6) makes the pipeline cut each layout block of a Paddle reader into
  full-width strips of about that many text lines (`pipeline/crop/strips.rs`,
  pure code, unit-tested on synthetic pixels). The principle is that when in
  doubt the block is not cut: a whole block is always a correct reading. Lines
  are Vision's boxes, with two boxes that overlap by more than half of the
  shorter one counted as one printed row. A block of n rows is aimed at
  `min(ceil(n / lines), max)` strips of balanced row counts, where
  `max = floor(scaled block area / min_pixels)`. The number of lines is the
  target, not a bound: a cut is made only in a run of at least two blank
  scanlines (ink is a grey 16 levels below the median grey of the crop, so
  light strokes count; a crop with a median under 128 is not looked at) that
  meets the gap between the upper line's box bottom and the lower line's box
  top widened by a fifth of the smaller line on each side, with a blank row on
  both sides of the cut, in the middle of that part of the run nearest the gap's
  middle. Boxes that overlap so much that the widened gap is empty are not cut
  between. A pixel column does not count as ink for a given gap only if it is a
  rule there: inked without a break over the whole widened gap and a line height
  above and below it, in a group of at most 6 adjacent columns (a stack of "1"
  stems, or a descender in their column, is not a rule). If the planned gap has
  no cut, the gap one line earlier and then the one one line later are tried,
  so a strip can hold N + 1 lines; if none has, that boundary is left out and
  its two groups are one strip, so a strip can hold more, and a block with no
  cut at all is read whole. Every strip is then checked: its area at the
  engine's resolution cap must be at least 1.15 times the floor (the engine
  rounds each side to a multiple of 28 px, and the main crate does not depend on
  the engine crate, so the margin is kept in `strips.rs`), and its long side at
  most 100 times its short side (the engine refuses 200:1); if any strip fails,
  the block is planned again with one strip fewer, down to the whole block. A
  block whose greyscale would be over 64 MiB is read whole without being
  looked at. Option validation refuses strips with a floor
  above 56,448, because a strip enlarged to the model's own floor corrupts digit
  columns. The strip cutter plans on the block's pixels as scanned, not
  painted: painting can break a table rule that the planner ignores only while
  it is unbroken, and a neighbour's ink in a gap only keeps that gap uncut.
  Each strip is then those rows of the block's crop painted with the block's
  mask, so a strip shows what the whole crop would. The strips of a block are batch items like any crop: they count
  against the 48-crop batch and request limits, the 256 MiB crop
  budget and the request deadline, and the run's crop counters (cut, failed, oversize) count the crops cut, the
  strips and not the block they came from; the lane (`pipeline/lane.rs`) joins
  the readings of a block's strips with newlines in strip order into the
  block's one reading before the correct, guard and tiebreak stages. If any
  strip fails, the block fails with the first error in strip order; a strip
  read as empty or whitespace (every strip holds a text line, so the model
  dropped it) fails the block with `ReadError::EmptyStrip`; a joined reading
  over the size limit is `TooLarge`. Known limitation: a Markdown emphasis
  marker pair (`**` or `*`) split across a strip boundary is not unwrapped by
  the line-sensitive sanitiser and can raise a dispute against Vision's text.
  Only readers that ask for strips (`Reader::strip_policy`) get them, and
  with none the flow of `queue_blocks` is unchanged. The page summary says,
  per strip reader, how many strips each block was cut into
  (`PageSummary::strips`: counts only, no text).
- **Page input.** Off by default, pending a check on real scans.
  `--ovis-compact` (config `ovis_compact`) and `--ovis-glyph-px N`
  (`ovis_glyph_px`, 0 = off or 14 to 32) are independent opt-ins of
  `engine:ovis` that reshape each page before the engine reads it
  (`Reader::page_policy`, `PagePolicy`; `pipeline/compact.rs` holds the pure
  policy, `pipeline/pages.rs` the queueing). With neither option the reader's
  requests are byte for byte what they were (a golden test in
  `tests/engine_reader.rs` checks the header and the page bytes).
  - *Ink and cuts.* A page whose median brightness is under 128 is never
    touched. Otherwise the paper is found per 64 × 64 pixel tile as the median
    of each of its red, green and blue values (so a locally white patch of a
    grey page has white paper), and a tile whose median brightness is under 128
    is ink as a whole. A pixel is ink if any channel is 16 or more from its
    tile's paper (pale pencil and coloured ink count, not only dark ink); it
    counts only if one of its 8 neighbours is ink too (dust is a single
    pixel). Vision's line boxes, grown on every side by a quarter of the larger
    of the line's text height (the mean of its two side edges, so a rotated
    line has its own height) and its box's height (at most 200 px), count as
    ink too, so the page is never cut through a line Vision saw. A row or
    column is ink if it holds one counted ink pixel (a 1-px rule and a
    two-pixel mark survive on both axes). The page is
    cropped to the ink plus one median line height (the median text height of
    Vision's lines with at least 3 characters); an interior blank run of rows
    is shrunk to 1.5 line heights and a blank run of columns to 2.0, keeping
    both ends of the run. No row or column of ink, and none inside a grown
    line box, is dropped. If the compacted page would keep more than 90 % of
    the area, compaction is skipped.
  - *Print size.* A word's height is the mean of the two side edges of its
    Vision quadrilateral (across its text, so a rotated word is measured by
    its thickness), or its box's height if the quadrilateral gives none. The
    smallest print is the 5th percentile of the word heights over words with
    at least 2 alphanumeric characters; fewer than 5 such words, or no words,
    leave the page as scanned. The scale is
    `min(1, max(N / smallest print, 12 / least))`, where `least` is the
    height of the smallest word with at least 1 alphanumeric character (a
    legibility floor: the scaling never takes a word under 12 px); the pixel
    count is the kept area times the scale squared, capped by
    `ovis_max_pixels`, and not below the model's 448 × 448.
  - *Exact grid.* The result is resized to a height and width that are
    multiples of 32, with an area in [448², `ovis_max_pixels`], an aspect ratio
    of at most 200:1, and that are a fixed point of the engine's own
    `smart_resize` (written again here from its description; no engine source is
    shared). `patchify` in the engine then finds the image already at the
    grid's size and does not resize it again. The model's rounding is tried
    first; if it misses, the four grids around the size asked for (each side
    rounded down and up) are tried and the exact one nearest the asked size is
    taken. No grid is larger than the kept pixels in either side, except that
    kept pixels fewer than 448 × 448 are enlarged to the model's minimum. If no
    such grid exists, the page is read as scanned. The kept rows and columns
    are gathered from the decoded page (a shape that only scales keeps the
    decoded raster as it is, no second copy) and scaled once with
    `CoreGraphics` (`kCGInterpolationHigh`), then encoded as PNG (`imageio.rs`,
    `RgbaImage`, `Cutter::reshape_page`).
  - *Flow.* A page reading is plain text matched to Vision's words by order,
    so no coordinate is mapped back. The policy needs Vision's words, so an
    opted-in page is queued after Vision answers (the other page readers' pages
    are queued before, so the engine starts while Vision works). The reshaping
    runs on its own thread, with its own feed of the batch lane, beside the
    cutting of the other readers' blocks, so neither waits for the other; its
    pages are reshaped in groups of 8 pages (a group's finished pages are
    counted in the crop budget only when the whole group is done), by up
    to 4 scoped threads. Before a page is decoded its header is read
    (`Cutter::page_header`, which gives the size as shown): a page whose
    header cannot be read, and one whose working bytes (width × height ×
    4 × 2) pass 512 MiB are queued as the other page readers get them
    (their file, without a decode, or for a tagged or turned page the page
    as shown, which is decoded once more within the budget); any other page
    reserves its working bytes from the run's crop budget (the producer waits
    for room, the reservation is given back when the page is done), so the
    pages reshaped at once are bounded by bytes as well as by threads. The
    reshaped bytes are charged to the crop budget like a block crop. A page that
    cannot be decoded or reshaped is queued as scanned. Once the run is
    stopped (checked before each page) no further page is started; the pages
    not started are queued as scanned, and the lane fails them as stopped
    without reading them. There are no extra engine calls.
  - *Diagnostics.* The page summary has a line per opted-in reader: the kept
    fraction of the area, the smallest print in source pixels, the scale and
    the grid, or the reason the page was left as scanned ("nothing to gain"
    says whether the print needs no shrinking or the scaled page lands on the
    same pixel limit as the page). The strips line of a strip reader counts only
    the blocks that were sent to it: a block whose crop could not be cut is not
    read whole.
  - *Limits.* Compaction can change the structure the model reports (a table may
    come back as separate lines). The ink test is local to a tile: scanner
    edge shadows and show-through are untested. A reshaped page is not
    the page Vision read, so nothing downstream may use the page's pixel
    geometry for it.
- **Speculative decoding** (`--ovis-spec` / `--no-ovis-spec`, config
  `ovis_spec`, default on). An `engine:ovis` reader of page scope with it
  says it wants hints (`Reader::wants_hints`); the pipeline then gives each
  page a hint cell (`reader::PageHint`), carried with the page's lane item.
  When the `recognize` call returns, every cell is settled: if the run is
  not stopping and a reader still wants hints, each page Vision read gets
  Vision's words (each line's words joined with spaces, lines with
  newlines, in Vision's order), built no further than 32 KiB and cut there
  at a character boundary; every other cell is closed (no hint will come).
  A page queued before Vision that Vision's answer turns is queued again
  as shown: its first cell is closed, and the request as shown (whose
  reading is kept) gets a new cell with the hint. A drop guard closes the
  cells if the run unwinds before that, so no wait
  outlives the run. The reader starts its server (the model loads) when
  its first batch arrives, as without hints, so a page queued before
  Vision (stored upright and unpaired, such as the one side left of a
  sheet whose other side was dropped as blank) has its server start
  while Vision reads. A request to a server whose hello lists `spec` is
  then built only once the cells of its own pages are settled: the call
  gives up the process's GPU lock, waits on the cells' condition variable
  (a stop flag is looked at every 0.1 s), and takes the lock again. The
  GPU it gives up serves another run's engine calls in the same process;
  the run's own lane is a single thread, so the batches queued behind
  the waiting call wait for it. A page queued after Vision (a file not
  stored upright, a side paired by `--duplex`, a reshaped page) does not
  wait at all. A page is sent without a hint when Vision did not read it
  or found no text on it, when the hints would push the header past
  1 MiB (below), when the wait reaches its last resort, or when the
  server does not list `spec`; every other page goes with its hint. Each
  request is the one `engine::next_request` makes of the items left and
  the server's limits, the same with or without the wait, and waits only
  for its own pages (a batch larger than the server's request limit is
  several requests). A stop ends the wait without a request (the items
  fail as stopped, the server lives on). As a last resort the wait ends
  600 s after the start of the batch call, counted before its waits for
  the reader's state and the GPU (`engine::HINT_TIMEOUT`): the cells
  still waiting are closed, their pages go without a hint, and the run's
  log gets a counts-only warning of the hints that did not come. The reader takes the cell's text when it builds the page's
  request, and that spends the cell: its text is released and a later
  fill keeps nothing. The request asks for `spec` and carries each page's
  `hint_text` only if the server's hello lists `spec`; once a server's
  hello has left it out (an older server, or `ovis-serve --no-spec`), its
  requests do not wait, the reader no longer wants hints, and the cells
  are closed. Hints that would push the header past the protocol's 1 MiB
  are left out from the last item back. `--no-ovis-spec` asks for no
  speculative decoding and makes, waits for and sends no hints: its pages
  go to the engine as soon as they are queued. The engine drafts the proposals
  from the hint and the page's own output while it decodes and keeps only
  the tokens of its own greedy decode, so the reading is the same as
  without the option; anything that fails in it (tokenizer, memory for its
  state, a drafter) leaves the pages decoding plain
  (`engine/ovis/ARCHITECTURE.md`, section 3.7).
- **Refusals.** An engine reader and another reader of the same model family
  (a name heuristic; see `scand process`) are refused as a pair. An `engine:`
  spec is refused as a tiebreak tier and as the name model.
- **Shutdown.** When `scand` ends by a return, an error or a panic, every
  engine server's process group is killed and reaped (a second daemon signal
  exits without it; see The daemon). After a stop, no new batch starts and the
  queued items fail without a call.

### Models (built)

`models.json` pins each engine's model: the Hugging Face repository, the
commit, and each file the engine loads with its size, SHA-256 and Hugging
Face blob id (`mlx-community/PaddleOCR-VL-1.8-8bit` at `4c7db27f…`,
`sahilchachra/ovisocr2-int8-mlx` at `71dfdc08…`). Those are the files in LM
Studio's folders on the development Mac, on which every accuracy figure was
measured: their SHA-256 match the LFS ids, and their git blob ids the small
files' ids, of those revisions' file lists (`/api/models/<repo>/tree/<rev>`;
for Ovis the two later commits list the same files, and the pin is the
latest, which LM Studio downloaded). `scand install` provisions them
(`src/models.rs`, `src/models/folder.rs`, `src/models/hub.rs`), and the
engines check them when they load (`src/models/pin.rs`). The threat model
is one user's Mac: accidents, stale state, ordinary tools working at the
same time and a changed upstream, not a hostile process of the same user.

- **One set of files.** It looks in scand's model folder, then LM Studio's
  (`~/.lmstudio/models`, then `~/.cache/lm-studio/models`), then the Hugging
  Face caches (`$HF_HUB_CACHE`, `$HUGGINGFACE_HUB_CACHE`, `$HF_HOME/hub`,
  `$XDG_CACHE_HOME/…`, `~/.cache/huggingface/hub`; the pinned snapshot
  first; a cache inside scand's model folder is refused). The first copy
  whose every file has the pinned size and SHA-256 is used; scand's folder
  refers to it file by file: an APFS clone (`clonefile`, which never copies
  bytes) on the same volume, else a symbolic link (another volume, or no
  clones). `F_LOG2PHYS_EXT` at the first, middle and last byte of clone and
  source is a sanity check, not a proof (a clone is kept only if those are
  the same valid device offsets; unsampled blocks are not looked at). A clone
  survives the other tool deleting its copy; a link does not, and `scand
  status` reports it broken. Each entry is hashed through the descriptor of
  the file the engine will open (the clone, or the link's target, with the
  link checked to lead to it), and the descriptor's identity before and after
  (size, `mtime`, device, inode; a file that changes while hashed is
  refused) goes into `.scand-source.json` with the revision and each
  SHA-256. The entries are built in `.<name>.new-<pid><random digits>`
  (made exclusively, holding the marker `.scand-staging`) and swapped in
  with `renamex_np(RENAME_SWAP)`. The two
  models are searched and hashed on two threads; the hashing (4 MiB reads,
  `ring`) took 0.4 s for 2.1 GB with the files in the file cache. Only "no
  valid copy found" leads to the download question: a folder of scand's that
  cannot be made, exchanged or recorded, or a panic in the search, is an
  error before anything is asked or fetched.
- **Fail closed.** The readers of the configuration (or of the one an install
  writes) that load from scand's folder (`engine:<name>` without `#dir`)
  name the models the install must provide; one still missing (declined,
  `--no-download`, no terminal) stops `scand install` before the programs or
  the service are touched. An engine loading from scand's model folder
  (however `--model-dir` names it) opens each pinned file once, compares the
  record with the compiled manifest and each opened descriptor's identity
  with the record (`fstat`, no hashing), and maps and reads those same
  descriptors; any difference refuses the load, naming `./install.sh`. It
  costs about 20 µs per model (measured: 44/33 µs to open the Paddle/Ovis
  files, 62/50 µs to open and check them). `engine:<name>#dir`,
  `PADDLE_MODEL_DIR` and `OVIS_MODEL_DIR` opt out of the pin.
- **Only what is scand's.** The install replaces a model folder, and
  uninstall removes entries from it, only when the record proves them
  scand's (`folder::made_by_scand`): an entry of one of the model's pinned
  names that the record lists with its full identity (size, `mtime`,
  device, inode) as a clone (a regular file, never followed, with that
  identity) or a link (a symbolic link with the recorded target, whose
  target has that identity); the record and its temporary copies; and in a
  staging folder with the strict name `.<model>.new-<digits>` that holds the
  marker, the marker, the record and what that record proves (an entry left
  before its record was written stays; the self-uninstall keeps staging
  folders whole). An entry of the earlier record format (a bare word, no
  identity), a file whose identity changed (replaced, or rewritten in
  place), files put there by hand (recorded as `own` when they verify: the
  install records a verified file it cannot prove as `own`, so a pinned file
  the owner replaced is used and kept) and anything else are left and
  listed; a model folder holding them is not replaced (the install stops
  with an error naming them). Each entry is looked at again (kind, device,
  inode, no link on the way) just before it is unlinked. Staging folders
  are made exclusively under `.<model>.new-<pid><20 random digits>`, so
  nothing already there is used or removed. Nothing is removed recursively,
  a folder only when empty, and a failed removal is an error. Uninstall
  refuses, before
  removing anything, if the support or model folder is a symbolic link or
  not an owned folder (the install's folder check, shared; the removal
  checks the same again where it removes).
- **Two locks, in order.** The whole install (not a dry run) and the whole
  uninstall take the command lock, `~/Library/Caches/scand/
  .scand-command.lock`; then the install's model step and the whole
  uninstall take the model lock beside it, `.scand-models.lock` (both
  `flock`, not waiting, outside every removed folder and never removed;
  after taking a lock, this one or a hub blob lock, the holder checks that
  the path still names the locked file). Both come before the service's
  locks (the daemon lock and the worker lease, which install and uninstall
  only probe): the install lets go of the model lock before it stages
  anything or looks at the service but keeps the command lock to its end,
  the uninstall holds both from before it stops the service to its end, and
  nothing that holds a service lock takes either.
- **No write when nothing changed.** A copy in scand's folder that verifies
  again as it was keeps its record: the record is written only if it would
  say something other than the one there, apart from when it was written.
- **Download.** Only for a model found nowhere, only by `scand install`, after
  it says how much and where and the owner agrees (`--yes`, `--no-download`;
  no terminal and no `--yes`: no download). The size counts only blobs whose
  size and SHA-256 verify, less scand's resumable partial bytes; a blob that is
  there and is not the pinned file is an error naming it, never overwritten. A
  snapshot whose blobs all verify and that only lacks its links is relinked
  without the network or a question. Free space is checked (an unknown figure
  is stated) and again before each file. The file list at the pinned revision
  is checked first (a missing revision or a changed file is an error naming
  the repository and revision; no mirror). Files go into the first hub cache
  in `huggingface_hub`'s layout (`blobs/<id>`, relative `snapshots/<rev>/<path>`
  links; no ref for a commit), each fetched and linked under the same `flock`
  that `huggingface_hub` takes (`.locks/…/<id>.lock`), held until the
  snapshot entry is in place. The tree's folders, the two lock folders
  included, are refused if they are links (a concurrent `mkdir` is fine). The
  partial file is scand's own, `<id>.scand-partial` (never `huggingface_hub`'s
  `.incomplete`): created exclusively, resumed only while it is a regular file
  of this user with one link, renamed to the blob (never over one) only when
  size and SHA-256 match and the path still names it. A snapshot entry
  already leading to the pinned bytes (a link or a regular file) is kept; a
  link that points nowhere, or a hub-made link to another blob, is replaced
  through a new link renamed over it; anything else is an error.
- **curl.** `/usr/bin/curl` runs with a fixed argument vector: `-q` (no
  `.curlrc`), `--fail`, `--proto =https --proto-redir =https --tlsv1.2`,
  `--max-time` (120 s plus one per 50 kB expected), `--continue-at` to
  resume, output to a pipe this program reads; no token, cookie or `.netrc`.
  Redirects may lead to any HTTPS host (no allow-list): content counts only
  with the pinned SHA-256. The environment's proxy variables are honoured, as
  `curl` does. A watchdog thread owns the child and kills and reaps it at the
  limit (plus 15 s), when the sink refuses or fails, or on SIGINT/SIGTERM
  during a transfer (handled only then; otherwise they keep their default
  action). A failed local write (a full disk) is a local error that keeps the
  partial file. Up to four failed transfers per file, resuming (a restart
  from the start after a resumed file did not verify is not counted, and
  happens once; it is asked first when it discards 16 MiB or more); a fresh
  file that does not verify is deleted and is an "upstream changed" error.
- **Status.** `scand status` (and `scand doctor`) check entries, link targets,
  sizes, the recorded revision and the identities, as the engines do;
  `--verify` hashes too.
- **Manifest safety.** Model names, repositories and file paths are checked
  when the manifest is read (relative, `/`-separated parts of letters, digits,
  `.`, `_`, `-`, no `.` or `..`, no part beginning with `.scand-`, no two paths
  equal or one the other's folder when case is ignored), since each becomes a
  path that is written or a URL that is fetched.

### PaddleOCR-VL engine

Built end to end: preprocessing, vision tower, projector and batched decoding,
behind one library call, `read_crops` (`engine/paddle/src/api.rs`). It takes
many crops, sorts them by expected answer length, packs them into batches
within a memory budget (8 GiB by default), overlaps the vision work of one
batch with the decoding of the previous one, and returns one result per crop in
input order. A crop that reaches the model's 512-token limit is returned as
truncated, never silently cut. Each crop's tokens do not depend on its batch.
Its greedy output is token-identical to mlx-vlm on 8 synthetic crops
(258 tokens), on 12 synthetic blocks with the test letter's block geometry
(553 tokens) and on two JPEG fixtures (46 tokens), every crop of a set in one
batch (`engine/paddle/ARCHITECTURE.md`, section 6).

Timings, quiet re-measure, 2026-12-06, on an Apple M3 Max with no other GPU
work: seconds per page of 12 block crops, for jobs of 1, 4 and 16 pages.

| system | 1 page | 4 pages | 16 pages |
|---|---|---|---|
| our engine | 2.75 | 2.45 | 2.70 |
| mlx-vlm, one crop at a time | 3.38 | 3.40 | 3.38 |

The engine is 1.2–1.4 times faster than mlx-vlm at full resolution. LM Studio
takes 3.0–3.6 s for one page (quiet re-measure, 2026-12-06). Capping the
crops (`--scale`, a cap on each crop's pixel count; the engine never takes a
crop below the model's documented minimum of 112,896 pixels) shortens one page
of 12 letter blocks from about 3.0 s to 1.9 s at `--scale 0.6667` (about 200
dpi) and 1.8 s at `--scale 0.5` (about 150 dpi). The capped timings for jobs of
4 and 16 pages have not been re-measured. The engine's peak memory on a
12-block page is 773 MB, because the weights are mapped from the model file;
mlx-vlm peaks at 2203 MB. Load time is 0.05–0.19 s against 0.41 s
(`engine/paddle/ARCHITECTURE.md`, section 6).

### OvisOCR2 engine

Built end to end, with no Python at run time: JPEG or PNG in, page text out,
behind one library call, `read_pages` (`engine/ovis/src/pipeline.rs`).
Preprocessing, the vision encoder, the visual-token embedding, the text
prefill and the batched greedy decoder run on Metal, with a detokeniser and the
model card's post-processing. A page's text does not depend on the other
pages in its job. The engine's greedy tokens are identical to mlx-vlm's on
every synthetic page tested, for decode batches of 1, 2, 3 and 8, and the
detokenised text is byte-identical. End to end, the text equals mlx-vlm's on
17 of 18 (page, resolution) pairs; in the other, mlx-vlm's default bf16
(16-bit float) path flips a near-tie, and its f32 path gives the engine's text
(`engine/ovis/ARCHITECTURE.md`, section 3.2).

The baseline is mlx-vlm at the resolution the model card documents (at most
2880 × 2880 pixels, 7956 image tokens for a 2545 × 3328 page), one page per
call. Timings, quiet re-measure, 2026-12-06, on an Apple M3 Max: seconds per
page, mlx-vlm one page at a time against the engine in jobs of 1, 8 and 32
pages, by `max_pixels` (the cap on the image's pixel count).

| `max_pixels` | mlx-vlm | engine, 1 page | engine, 8 pages | engine, 32 pages |
|---|---|---|---|---|
| 2880² (card) | 7.4–7.9 | 8.1 | 8.0 | 7.8 |
| 2048² | 4.0–4.5 | 4.0 | 3.0 | 2.8 |
| 1536² | 2.5–2.9 | 2.8 | 1.6 | 1.4 |

At the documented resolution the engine's image encoder is about 26 % slower
than mlx-vlm's; the gain comes only from batched decoding. Vision attention
grows with the square of the patch count, so resolution is the larger lever.
A sweep of mlx-vlm on three synthetic pages shows how the text changes
(`engine/ovis/ARCHITECTURE.md`, section 2.3):

| `max_pixels` | image tokens | text against the card's |
|---|---|---|
| 16,777,216 (bundled default) | 8320 | identical on all three pages |
| 8,294,400 (card, 2880²) | 7956 | the reference |
| 4,194,304 (2048²) | 4015 | identical on two pages; the codes page differs |
| 2,359,296 (1536²) | 2214 | identical on two pages; the codes page differs |
| 1,048,576 (1024²) | 972 | nearly identical on two pages; the codes page differs |

The codes page carries masked identifiers, and lower resolution is not simply
worse: the card resolution lost a card number that the lower settings kept.
(On that page at 2048², mlx-vlm's bf16 path differs, and the engine and
mlx-vlm's f32 path give the card's text.) LM Studio's output matches the
2048² setting, not the card's 2880², and it caches the vision features and
prompt of a repeated request, so it is not a like-for-like comparison with the
figures above. mlx-vlm's batched call is slower per page than one page at a
time and not deterministic across batch size.

### What the measurements show

- Batching is the gain that the standard tools lack. For PaddleOCR-VL it is
  batched decoding of all crops and a packed prefill across crops and pages; for
  OvisOCR2 it is batched decoding across pages. On one whole page, a single
  sequence, the PaddleOCR engine is not faster than mlx-vlm or LM Studio
  (2.08–2.19 s against 1.96 and 2.17 s, `engine/paddle/ARCHITECTURE.md`,
  section 6), and an OvisOCR2 job of one page is no faster than mlx-vlm.
- Raw kernels match MLX or trail it: the vision matrix multiplications
  (GEMMs) run at 9.5–10.5 TFLOP/s (trillions of arithmetic operations a
  second) against 9.0–10.9 for MLX on the same shapes, and the OvisOCR2
  encoder is slower, as above.
- Input resolution is the larger lever. Vision is about 60 % of the
  PaddleOCR engine's time. The minimum-size rule upscales small crops (a
  124 × 64 px word becomes 612 patches, about 15 times what its own pixels
  would give), and block crops stay near native 300 dpi, so 12 blocks cost
  14,528 patches against 4960 for the whole page. Capping crops at about 200
  dpi cuts the patches by 43 % on the synthetic set below (50,540 to 28,964)
  and by 37 % on the 12 letter blocks (14,528 to 9,160). For OvisOCR2, an
  8-page job takes 8.0 s per page at the card resolution and 1.6 s at 1536².

Accuracy evidence so far is synthetic, plus one real page:

- PaddleOCR-VL: 34 synthetic crops (987 words), summed word errors 10 of 987
  at full resolution, with `--scale 0.6667` and with `--scale 0.5`, the caps
  making the same errors in the same crops. The runs took about 8.1 s, 4.8 s
  and 3.9 s. The crops are clean synthetic text, so a cap needs a check on
  real pages first (`engine/paddle/ARCHITECTURE.md`, section 9).
- OvisOCR2: 6 synthetic pages (1395 words), 12 word errors at 2880², 11 at
  2048² and 10 at 1536², the lower resolutions keeping a masked card number
  that the card resolution loses (`engine/ovis/ARCHITECTURE.md`, section 2.4).
- On the one real test page, PaddleOCR-VL at about 200 dpi changed no word
  against full resolution, and OvisOCR2 at 2048² gave byte-identical output.
- Both models tend to print a masked number such as `***-**-NNNN` with a wrong
  asterisk count in some settings (OvisOCR2 consistently adds one); the digits
  are right. Vision reads these correctly, which the voting relies on.

Provisional defaults, pending more real pages: PaddleOCR-VL crops capped at
about 200 dpi, and OvisOCR2 at 2048² max pixels (the `--paddle-max-dpi` and
`--ovis-max-pixels` defaults). The page input options (`--ovis-compact`,
`--ovis-glyph-px`) are off by default; speculative decoding (`--ovis-spec`)
is on (same readings, faster decode). Each server calls its library entry point
(`read_crops`, `read_pages`) once per batch. Speed work continues.

## PDF output

### Plain PDF (Stage 1, built)

Per page: a picture fills the page (with `--pdf-images original`, the
scanner's JPEG embedded as-is, DCT stream, no re-encode, and on a page the
page geometry placed drawn through the placement and clipped to the page;
by default the layered picture described under Page pictures below). The text is invisible (PDF text rendering mode 3) and written one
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

### Page pictures (`--pdf-images`, built)

The scanner's JPEG is about 5 MB a side at 300 dpi, so a PDF that embeds it
is about 5 MB a page. `--pdf-images` (config `pdf_images`) chooses how each
page's picture is stored. Whatever the level, the picture is made from the
page the readers read (the scan as received, the placed page under `mac`,
or the cleaned page where the show-through was removed), and the text layer
is the same (`src/pageimage.rs`).

| Level | Picture | Synthetic page (31 measured pages) |
|---|---|---|
| `layered` (default) | mixed raster content, below | 70 kB mean with the guard alone (text pages 12 to 123 kB, a photo page 289 kB); with the reading check 29 of 31 pages stay layered |
| `recompressed` | one image at scan resolution, JPEG at `ImageIO` quality 0.5 or JPEG 2000 where smaller at that fidelity; grey unless the page has meaningful colour | 0.4 to 0.7 MB |
| `original` | the scanner's JPEG as received (with page geometry `mac`, its bytes unchanged but drawn through the page map and clipped to the page); a page whose show-through was removed is stored as its cleaned page, encoded no larger than that JPEG | 5.1 MB |

Without page geometry (`none`, `scanner`), `original` writes the PDF byte
for byte as before the levels existed (checked
against `main`'s `scand process` on the six-page letter: identical apart from
the random document `/ID` and the creation dates, which differ between any
two runs).

**Layered page.** Bottom to top (`PdfWriter::add_layered_page`):

1. **Background:** the page at 100 dpi, JPEG quality 0.5 or JPEG 2000 at
   that fidelity (below), grey unless the page has meaningful colour (One
   colour treatment a page, below). Each cell is the average of the pixels that are neither
   ink, nor within one pixel of ink (the soft rim of a stroke), nor in a
   picture region; a cell with none is filled from the cells around it
   (halved until every cell has a value, then filled back down). So the text
   is painted out with the paper around it and does not show twice. The
   background keeps the paper tone, shading, highlighter, any show-through
   the removal (Show-through removed) left or was not asked to lift,
   pencil-faint marks and anything not recognised as ink. Its cells are
   whole 3 x 3 squares of page pixels from the top left; the last row and
   column reach past the page, and the image is drawn at that size so the
   page clips it (stretched over the page instead, a cell would drift by up
   to two pixels at the far edge). `/Interpolate true`.
2. **Pictures:** photos and detailed logos, each cut from the scan at full
   resolution as its own image (JPEG quality 0.5 or JPEG 2000 at that
   fidelity, grey or colour as the page is) and placed exactly. A picture is a group of 16-pixel cells
   outside the text boxes where at least 60 % of the pixels are off the paper
   (24 levels of luminance or colourfulness), at least 40 % are mid-tones,
   and the luminance varies (standard deviation at least 10), at least 4
   cells on each axis, grown by a cell; overlapping groups merge. A flat tint
   (highlighter, a stain), a pen stroke or a line of handwriting is not a
   picture. Nothing in a picture is ever binarised. Vision's saliency request
   was not needed: on the 25 original measured pages this rule found the
   photo, the two logos and a barcode (kept as a picture, which is fine), and
   nothing else. Pictures are also made by repair (below).
3. **Inks:** the ink pixels at full resolution, split by colour into at most
   eight inks (and up to four more for ruled lines, below), each a flat
   colour painted through a mask (`--pdf-edges`, below, Ink edges): by
   default (`sharp`) a 1-bit stencil at scan resolution, CCITT Group 4
   (`/ImageMask`); with `soft` (or `soft2`) a soft mask, each pixel's share
   of the ink measured on the scan in 16 (or 4) levels, Flate, over the
   rectangle the ink reaches (an image of one pixel of the ink's colour with
   an `/SMask` of that rectangle's size, drawn over the rectangle), so
   strokes keep the scan's soft edges and thin grey strokes their own tone.
   Black text, a red stamp, a blue signature and grey-blue letterhead each
   keep their colour, and no two inks paint the same pixel.
4. The invisible text layer, unchanged.

**JPEG 2000.** The background, each picture region and the recompressed
page are coded twice: as JPEG at their quality (0.5), then as JPEG 2000
(`ImageIO`, `JPXDecode`), which is kept when it is smaller and at least as
faithful (the mean squared error of its luminance against the pixels coded
no larger than the JPEG's); otherwise, or when `ImageIO` cannot write it, the
JPEG is kept, image by image. `ImageIO`'s JPEG 2000 quality sets a size, not
a fidelity (0.37 bytes a pixel per unit of quality, grey or colour, whatever
the content), so the first try is 0.8 of the JPEG's size, then 1.2 times
larger, three tries at most. Measured first on images alone (luminance PSNR
and 8 x 8 SSIM matched): a 100 dpi background 18 to 24 % smaller (44.3 kB
JPEG, 36.2 kB JPEG 2000 at equal PSNR 46.1 dB), a 1950 x 1250 photo about 10
% smaller, a 600 x 220 logo no smaller, a whole page 24 % (grey) to 43 % (colour) smaller; JPEG 2000
takes 10 to 30 times as long to write (0.04 s for a background, 0.3 to 0.5
s for a page). On the 31 measured pages, as stored: the layered pictures are
5 to 21 % smaller (letter 65.7 to 60.0 kB, highlighter 83.9 to 66.0 kB,
digits 86.3 to 69.9 kB; 2.40 to 2.19 MB in all), grey recompressed pages
about 22 % (721 to 561 kB) and colour ones about 5 % (the search stops at
three tries near the JPEG's size); every page passes the guard as before
(the worst tile SSIM of a recompressed page drops from 0.97 to 0.94, inside
the bound). Encoding takes 0.05 to 0.1 s more for a layered page and 0.5 to
1.6 s more for a recompressed one. `ImageIO` writes the JP2 file format
(signature, file type and header boxes, then the codestream; PDF needs that
format or a bare codestream, and the writer checks the signature box and the
image header against the size and kind it claims), with an enumerated
colour specification (method 1: 16 sRGB for colour, 17 greyscale for grey;
no ICC profile, and `ImageIO`'s JPEGs carry none either). The PDF gives
`/ColorSpace /DeviceRGB` or `/DeviceGray` as well, which takes precedence;
the writer refuses a JP2 file whose colour specification is not the
enumerated space of its components (a profile a viewer might prefer), and
the encoder then keeps the JPEG. `CoreGraphics` decodes such a file as sRGB
or Generic Gray Gamma 2.2 and its PDF renderer draws it exactly as `ImageIO`
decodes it (no pixel differs, grey and colour), into a device RGB, sRGB or
Display P3 context alike, and so does the test that compares a written
layered page with the guard's composition; Quick Look's thumbnails show the
pages. `JPXDecode` is a PDF 1.5 filter: a document with such an
image has `/Version /1.5` in its catalog (the header stays 1.4, so a
document of scans as received is byte for byte as before). Not tested here:
Chrome (pdfium decodes JPEG 2000 with its bundled OpenJPEG), Firefox (pdf.js
decodes it, with OpenJPEG built to WebAssembly in current versions), Acrobat
(reads `JPXDecode` since Acrobat 6, PDF 1.5). PDF/A-1 does not allow
`JPXDecode` (PDF/A-2 does); these documents do not claim PDF/A.

**One colour treatment a page.** The background and every picture region
of a layered page are all colour images when the page has meaningful colour
(at least 16 of its 4 x 4 cells with a blue or red difference from their
luminance over 16; the rule of the recompressed page), and all grey
otherwise; the PDF writer refuses a layered page that mixes the two. They
were decided image by image, and a real page showed why that is wrong:
coloured in a few places, so its background was a colour image of its
tinted paper, while its 15 picture regions (around text and the other
side's show-through, where repair places them) held no colour of their own
and were grey images. A viewer
drew each of them as a rectangle of neutral grey on the tinted paper, a
patch like highlighter on a page whose paper is one tone. The guard passed
it: the tint was under its tile colour bound (14) and is not a mark. On a
synthetic colour page of paper 236/232/222 with repair regions (the test
below), the paper in the repair regions was drawn 231.9/231.2/229.4 for the
scan's 236.0/232.0/221.0, 4.1 levels less red and 8.4 more blue, while the
background's paper was drawn within 0.2 of the scan; by `CoreGraphics` into
device RGB, sRGB and Display P3 alike, and by `sips` (Display P3:
236.3/233.2/223.2 around, 231.7 neutral inside). Now every region's paper
is drawn within 0.4 of the scan's on that page, on a page of cool paper
226/231/240, and with either edge. A grey page loses its paper's tint
everywhere alike (236/232/221 drawn 231 grey: within the tile bounds, and
no patch). Neither the JPEG 2000 files (they carry no profile) nor the grey
tone curve (Generic Gray Gamma 2.2 against sRGB: under one level on paper)
had a part in it.

Its size, with the guard alone and sharp edges, against the per-image
decision: the 31 measured pages 2.19 to 2.17 MB, the 66 degraded pages
2.64 MB either way, the 18 code and ruled-table pages (Ink edges) 1.09 to
1.07 MB, the 11 fringed statement and digit-column pages (Colour at the
scale of a stroke) 2.25 to 2.30 MB, the six-page letter 0.45 to 0.44 MB;
with the reading check the 31 pages are 3.06 MB (Measurements), the 66
6.11 MB, the 18 1.80 MB and the 11 7.03 MB. A colour page with many picture regions grows (its
pictures are colour now): the W-2 by 15 %, the 5 pt page by 13 %, the
digit-column pages by 5 to 6 %. A text page with no colour shrinks by about
2.7 kB (4 to 7 %): its background was a colour image (enough of its 100 dpi
cells, with the ink taken out, passed the colour test that the page's own
4 x 4 cells do not; letter pages 2 to 6 among them), and is grey now,
so its paper's light tint is drawn neutral grey (241/238/230 drawn 237
grey, evenly over the page).

**Black-and-white pages.** A page with no colour whose luminance has a dark
peak (at most 80) and a light peak (at least 200) and few pixels between
them (no more than 0.8 times as many as are dark: the JPEG's ringing at the
edges) was scanned in black and white and stored as a JPEG. It is tried
first as one stencil of every pixel darker than halfway between the peaks,
in the dark peak's grey, over a background of one pixel of the light peak's
grey stretched over the page: dither patterns, one-pixel dots and broken
pen strokes are kept pixel for pixel. The guard decides as for any page;
when it fails, the page is built layered as usual. Two synthetic pages
scanned this way (a letter page and a W-2 form, each with a dithered grey
field, broken one-pixel strokes and dots, stored as grey JPEGs at quality
0.6, 574 and 474 kB) are 79 and 70 kB this way; before, the layered page
lost 49 and 12 marks and failed, and the recompressed page was larger than
the scan. 21 of the 66 degraded `tools/synth` pages (below) take this form.

**Repair.** After the guard (below) a layered page that fails is not given
up at once: each place the guard found wanting (a failing tile, the box
around a lost, added, thinned or recoloured mark, a group of changed
pixels in a word box), grown by 12 pixels, becomes a picture region cut from
the scan, with no ink drawn over it, and the page is built and checked again,
at most three times, while the regions number at most 64 and cover at most
35 % of the page (the places are joined on a 16-pixel grid, so this is linear
in the page whatever their number). The guard is the same on every round: a
repaired page passes only where its pictures are faithful. On the 31
measured pages, repair is what makes the highlighter, stamp, 5 pt, W-2,
digits and marks pages pass (9 to 48 regions; on the W-2, 48 regions add
about 40 kB).

**Ink.** Sauvola's adaptive threshold (window 31 px, `k` 0.2, from running
column sums, linear in the pixels) inside Vision's word boxes, grown by 15 %
of the word height sideways and 30 % up and down: a pixel is ink when it is
under the threshold and 16 levels darker than its window, or darker than half
the paper (the inside of large letters). Outside the boxes a pixel is ink
only when it is under the threshold and 48 levels darker than its window:
pen strokes, signatures, handwriting, ruled lines and table borders go into
the inks; pencil-faint marks (15 to 40 levels) stay in the background and
stay visible there; dust and specks that pass the threshold are ink too (a
speck filter that left them to the blurred background lost real thin marks
on real pages; as ink they cost a few bytes each). A straight run
across or down the page of at least 60 pixels (5 mm) of pixels that pass the
test inside the boxes is ink too: a thin ruled line under a table's bold
header, whose window the letters darken, was otherwise ink only where it
passed under a word box and background between. Measured against leaving
everything outside the boxes to the background (with 1-bit stencils):

| Page | Ink outside the boxes in | Bytes | Non-text ink contrast, scan / drawn | Guard |
|---|---|---|---|---|
| table (ruled) | background | 80 kB | 159 / 120 | pass |
| table (ruled) | stencil (built) | 69 kB | 159 / 149 | pass |
| hand (pen notes, signatures) | background | 64 kB | 176 / 157 | pass |
| hand | stencil (built) | 62 kB | 176 / 178 | pass |
| W-2 form (rules, boxes) | background | 83 kB | 192 / 160 | fails, 1 group lost |
| W-2 form | stencil (built) | 71 kB | 192 / 199 | pass |

**Ink colour.** Each cell of 6 x 6 pixels (50 dpi) averages its ink pixels,
each weighing the square of its darkness, so the colour is the strokes'
cores' and not their pale rims'. A palette of at most eight ink colours is
taken from the cells well covered by ink (a quarter or more; distance: colour
differences in full, luminance at a third; colours within 24 are one), every
cell gets the nearest palette colour (a thinly covered cell the colour of its
best-covered neighbour), and a cell outvoted more than two to one in the 5 x
5 cells around it by a lighter or darker shade of the same hue takes that
shade. Each ink pixel takes its cell's colour, except in a cell where inks of
different hues meet (black text crossing a red stamp): there each pixel takes
whichever of the inks of the cells around it is nearest to its own colour
(its 3 x 3 ink neighbours, weighed the same way), so the crossing is drawn
pixel by pixel. On the synthetic page of the tests, under the stamp, fewer
than 1 in 200 clearly red or clearly black pixels are drawn in the other
ink. An ink colour the palette lacks (a ninth colour) is drawn in its nearest
neighbour, and the guard's mark colour check sends the page down a level.

**Ruled lines keep their colour** (`lines_keep_their_colour`). The cells
gave a thin rule the colour of the text next to it: a 2 to 5 pixel rule
under a table's header shares its 6-pixel cells with the header's letters,
so a mid-grey rule was outvoted by the black of the letters (same hue), and
a gold or brown rule, never a well covered cell of its own, took the
nearest palette colour or the black of its neighbour cells, in pieces where
the letters were; with the line half background, half stencil (above). On
synthetic ruled tables (rules of 2 to 5 pixels in brown, two golds, blue,
red and mid-grey under and between rows of black text, 3 or 10 pixels below
the letters) the mid-grey rule under the header's bold letters was drawn in
the text's ink (luminance 54 for the scan's 152) in pieces 12 to 24 pixels
long, which the guard rejected (marks added, thinned). Now every run of ink
pixels at least 60 pixels long across or down the page is a line pixel; each
8-connected group of them has its own colour, the mean of its core (the
pixels within 0.7 of the darkness at which its darkest quarter begins, so
neither its pale rim nor the letters touching it count), which takes the
nearest palette ink only within 12 (half the palette's merge distance: the
palette's colours are cell averages, and those of a thin line's cells are
part letter, which a soft mask draws in the line's tone but duller), else a
new ink (up to four beyond the eight). A line pixel keeps the ink it had
when its own colour is nearer to that one (a black letter crossing a red
rule stays black). On those pages at JPEG quality 95 (4:4:4) every rule is
drawn whole in its colour and the guard passes (before: fails on marks
added and thinned). At quality 35 with halved colour resolution (4:2:0)
the pages still fail the word-box colour measure: the scan's colour bleeds
a pixel or two past the rules' edges into the black digits beside them,
which the drawing does not copy (see What the layered page does poorly).

**Ink edges** (`src/pageimage/edge.rs`). Real pages rejected by the reading
check (20 of 58 with 1-bit stencils only) were dense with 15 to 18 character codes of
capitals and digits in light grey sans-serif print of 9 to 10 pt; their
crops showed every character present and legible, drawn as a hard-edged
1-bit stencil filled with one flat grey: stair-stepped edges, strokes a
little heavier and darker than the scan's soft grey ones. Synthetic pages
reproduce it: 14 pages of tables and lists of such codes (Avenir, a light
sans-serif, at 8, 9 and 10 pt; black, and grey of luminance 110 and 130 on
paper 240; the look-alikes 0/O, 1/I, 5/S, 8/B, 2/Z, 6/G favoured), with the
scanner model above, saved as JPEG quality 95 4:4:4 and 35 4:2:0. With
1-bit stencils only, every one passes the guard and fails the reading check, with 4 to
19 digit words read differently (162 in all); Vision reading the scan
saved as PNG changes 0 or 1 (8 pages pass), as JPEG 0.9 0 to 4 (3 pages
pass). Each candidate on those 14 pages, encoded once without repair
(`page_diag`'s encoding; the guard and Vision as a run has them); stroke
weight is measured inside the word boxes against the scan (darkness in all,
and the area darker than halfway between each box's paper and its darkest
pixels); "codes read exactly" counts the codes whose text Vision reads
character for character (the generator's own list; on the scan as PNG 694 of
1088, as JPEG 0.9 695):

| Edge | kB a page (inks) | Encode s | Guard | Digit words read differently | Codes read exactly | Darkness / area against the scan |
|---|---|---|---|---|---|---|
| 1-bit stencil | 59.0 (41.2) | 0.52 | 14 | 162 | 663 | −4.7 % / +14.2 % |
| stencil, colour the mean of its pixels | 59.0 | 0.53 | 14 | 158 | – | −15.1 % / +14.2 % |
| stencil, Sauvola `k` 0.1 | 59.7 | 0.54 | 14 | 160 | 666 | +3.7 % / +27.6 % |
| stencil, Sauvola `k` 0.3 | 59.1 | 0.53 | 8 | 183 | 677 | −12.9 % / +0.1 % |
| stencil at 600 dpi (Catmull-Rom 2x of the luminance, thresholded there) | 95.0 (78.1) | 0.61 | 14 | 121 | 678 | −5.7 % / +5.3 % |
| 600 dpi, colour the mean | 95.0 | 0.64 | 14 | 119 | – | −16.3 % / +5.2 % |
| 600 dpi, Sauvola `k` 0.3 | 97.8 | 0.63 | 11 | 129 | 665 | −14.7 % / −7.6 % |
| soft mask, 2 bits | 154.6 | 0.68 | 14 | 125 | 695 | −1.8 % / −2.5 % |
| **soft mask, 4 bits (built)** | 289.2 (271.4) | 0.71 | 14 | 87 | 685 | −3.0 % / −0.5 % |
| soft mask, 8 bits | 625.4 | 0.85 | 14 | 98 | – | −5.8 % / +0.1 % |

Compared character for character, no page passed the reading check with
any of them: the bound allows no digit word read differently, and Vision's
reading of these codes is on a knife edge (it reads only 64 % of them
exactly even on the scan). With look-alike folding (Reading check, below)
the soft mask passes on 11 of the 14 pages (8 digit words read differently
in all) and the 1-bit stencil on 3 (34). The differences are mostly
Vision's choice among wrong readings changing: with
the soft mask, 87 digit words read differently but 9 fewer codes read
exactly (0.8 % of them). The soft mask halves the differences, keeps the
strokes' weight and tone (the stencil makes every stroke 14 % larger at
half darkness), and draws what the scan shows. What remains is the paper:
on the same 14 pages, the scan's own pixels within 0, 2 and 5 pixels of the
ink over the drawn background give 95, 66 and 43 digit words read
differently; the drawing with the scan's own paper grain added back, 39;
with made-up grain of the same strength, 85. Vision responds to the
particular grain near the letters, which no smaller page keeps; so the
reading check on such pages measures Vision's instability as much as the
page. Rejected: the 600 dpi stencil (bytes +60 %, differences −25 %, still
stair-stepped at quarter pixels and 5 % heavier); thresholds that change
the weight (`k` 0.3 thins the strokes to the scan's area but breaks thin
ones: the guard fails 6 pages); colour as the mean of the stencil's pixels
(lighter, no fewer differences); 2-bit masks (half the bytes, the 600 dpi
stencil's differences); 8-bit masks (twice the bytes, no better). A
threshold at the local midpoint between ink and paper was not built: with
the soft mask the threshold only chooses which pixels carry a share, and
the area is the scan's already.

The cost is size: a text page's soft masks are 4 to 5 times its stencils
(the six-page letter is 1.79 MB instead of 0.44 MB; with 2-bit masks 0.98
MB), a mean of 238 kB a page with the guard alone on the 31 measured pages
instead of 70 kB. Encoding takes about 0.2 s more a page; the peak memory of
a page grows by about 10 MB. Encoded once without repair (an earlier form of
the masks, whose colour was the palette's), the soft mask passed the guard
on 28 of the 31 pages and 56 of the 66 (the stencil 24 and 48: repair is
needed less often) and the reading check on 25 and 41 (stencil 23 and 38;
Vision on the scan as PNG 29 and 55), with 6 and 122 digit words read
differently (stencil 14 and 166). As a run stores them with the stencils
(Measurements, below, the reading check as it is now): on the 31 pages 29
are layered, on the 66 pages 52; of the 14 code pages 12 are layered (two on
an inconclusive reading), one is recompressed (three digit words not read
on the layered page, more than the reading check allows) and one keeps its
scan (not smaller than it), and the four ruled-table pages are layered: the
18 pages take 1.80 MB (48.3 MB of scans). The soft masks were measured as a
run stores them only under the earlier reading check (fewer layered pages
than the stencils on the 31 and more on the 66; on the 14 code pages the 7
at quality 95 layered and the 7 at quality 35 kept as their smaller scans;
4.75 MB for the 18 pages).

**The edge is a setting** (`--pdf-edges`, config `pdf_edges`): `sharp`
(the default, the owner's choice after comparing both on real pages:
easier to read and smaller) the 1-bit Group 4 stencils at scan resolution
(each ink a page-sized stencil filled with its colour), `soft` the 4-bit
soft masks, `soft2` 2-bit soft masks (the same masks in 4 levels). A page
scanned in black and white keeps its one stencil under every setting. The
guard, repair and the reading check are the same for all; the per-document
summary line names the edge used. With one colour treatment a page (Page
pictures) the soft settings draw the paper in one tone as `sharp` does (the
region test below covers `sharp` and `soft`).

How the soft mask is made: each ink pixel, and each pixel next to one
(outside picture regions; it takes the ink of its darkest ink neighbour),
gets `(B − L) / (B − I)`, where `L` is its luminance on the scan, `B` the
background's at that pixel as drawn (the coded background, interpolated)
and `I` the ink's; under 0.12 is none and over 0.88 all (sensor grain), the
rest in 16 levels. The ink's colour is moved on from the paper through its
palette colour to the tone of its darkest 5 % of pixels (at most 1.25 times
as far), so a stroke's darkest pixels are reached and a pixel's share of
the ink gives it its colour too (a gold line stays gold, not darker and
duller). An ink barely darker than the background (under 8 levels) is
painted whole where it is. The mask covers only the rectangle its ink
reaches. Coding: 4-bit samples packed as a PDF image's and Flate at best
compression; PNG predictors (Up, Sub) and 8-bit samples were 10 to 30 %
larger on four pages. Black-and-white pages keep the 1-bit Group 4 stencil
(dither and dots pixel for pixel).

**Lossless 1-bit coding** (black-and-white pages). Group 4, written by hand in
`src/pageimage/g4.rs` (T.4 tables, T.6 coding, EOFB). Its bytes are
identical to libtiff's Group 4 coder (`magick … -compress Group4`, strip
bytes compared) on two vectors kept in the tests (short runs in every mode;
a 6000-pixel-wide bitmap with runs of 64 and more, 1728 and more and past
2560 in both colours), and on seven full-size stencils measured once. A test
writes a layered page (inks, a background whose cells reach past the page),
once with 1-bit stencils and once with soft masks, and draws it with
`CoreGraphics`' PDF renderer (the one under PDFKit, Preview and Quick Look)
into sRGB, colour-managed as a viewer draws: it must match `scand`'s own
composition within an RMSE of 4 levels (it is within 0.15 with either), so
a wrong matrix, `/Decode`, `/BlackIs1`, `/Columns`, a soft mask's rectangle
or depth, or a blend other than the viewer's fails it. A second test draws
colour pages of warm (236/232/222) and cool (226/231/240) tinted paper and
a grey page, each with a photo found as a picture, picture regions made by
repair over the show-through and the margin, JPEG 2000 and JPEG images,
with either edge, and compares region by region (the background's paper,
the photo region's, the repaired regions', the ink, the photo) the mean
colour drawn with the scan's and the composition's: drawn within 1.5 of
the composition, within the guard's tile tone and colour bounds of the
scan, and the paper drawn alike in every region (each region's change from
the scan within 2 levels of the background's); at the old per-image
colour decision it fails (the repaired regions' paper drawn −4.1, −0.8,
+8.4 off the scan, the background's 0.1, 0.0, 0.1). Every mask is decoded
again before the page is used and must equal the mask. Measured on the stencils of the synthetic pages (one
stencil a page, before the split by colour; the soft masks are larger, see
Ink edges):

| Page | Group 4 | Flate | Flate, PNG Up | JBIG2 generic (estimate) |
|---|---|---|---|---|
| letter | 33.9 kB | 57.4 kB | 62.5 kB | 25.7 kB |
| small print (6.5 to 7 pt) | 91.1 kB | 129.4 kB | 138.5 kB | 64.7 kB |
| table | 27.5 kB | 47.3 kB | 50.0 kB | 20.2 kB |
| W-2 form | 34.5 kB | 54.0 kB | 58.5 kB | 26.6 kB |
| blank | 0.4 kB | 1.1 kB | 4.2 kB | 0.04 kB |

The JBIG2 column is the ideal code length of an adaptive model over the
16-pixel template-0 context (computed once for this table); a real MQ coder lands
a few per cent above it. Lossless JBIG2 would make stencils about a quarter
smaller, 7 to 26 kB a page, about a tenth of a layered page. That is not
enough to write and prove a second coder now (open question below). Flate is
worse than Group 4 on every page. No lossy JBIG2: its symbol reuse can swap
digits.

**Fidelity guard** (`src/pageimage/guard.rs`). Every page is decoded back
from the exact files that go into the PDF (the JPEGs through `ImageIO`, the
soft masks inflated, a stencil through the Group 4 decoder) and drawn at
scan resolution as a viewer draws it (the background with bilinear
interpolation over the pixels it covers, pictures at their place, each
ink's colour blended over them by each pixel's share in its mask). Measures on
the drawing and the scan halved (2 x 2 averages, so sensor grain is not
counted as detail):

- **tile structure:** SSIM of the luminance in every tile of 32 x 32 halved
  pixels (5.4 mm); the worst tile must reach 0.5;
- **tile tone and colour:** a tile's mean luminance may move at most 16
  levels and its mean colour differences (blue and red less luminance) at
  most 14;
- **marks:** every 8-connected group of at least 3 halved pixels 30 levels
  darker than the mean of the 25 x 25 halved pixels around it, on the scan
  and on the drawing. No mark of the scan may keep less than half its
  darkness in all (lost), nor a mark of the drawing have less than half of
  it in the scan (added: ink where there is none); in a mark of 12 pixels or
  more, at most half the pixels may keep less than half their darkness with
  no pixel of the other image within one halved pixel keeping it (thinned
  or thickened); and a mark's colour, weighed by its darkness, may move at
  most 30.

Measures inside every word box of the text layer (grown as the ink finder
grows it), at full resolution, against the mean of the 31 x 31 window around
each pixel on each image (`src/pageimage/guard.rs`, `word_boxes`): a pixel of
the scan 12 or more levels darker than its window (or lighter: white text on
a dark ground), and at least half as dark as the darkest pixel within two
pixels (a stroke's core, not its rim), is **lost** when no pixel of the
drawing within one pixel keeps half of it; a pixel of the drawing is
**gained** the same way where the scan has under 6; a pixel whose colour
(blue and red differences from its window's, as the mean over the 7 x 7
pixels around it: the scale of a stroke, below) is 24 or more from its
window's is **recoloured** when no pixel of the other image within one
pixel is within half that distance of its colour. Groups of such pixels (8-connected, 6 or more) are measured in
squares of the word's height, since a stroke grows with both the text's
height and its weight: a box fails when a group of lost or gained darkness or
lightness exceeds 0.015 of the height squared (24 pixels in a 40-pixel 10 pt
box, 6 in a 20-pixel 5 pt box) or a recoloured group 0.03. Faint marks
(yellow or pastel text, faded thermal print, light grey) are judged here at
a delta of 12 where the halved marks need 30.

The bounds were measured (on drawings with 1-bit stencils, which miss the
scan's soft edges; the bounds are unchanged with the soft masks): faithful
drawings of the 31 pages reach at most
0.015 (lost darkness, the digits page), 0.014 (gained lightness, small print
and the W-2) and 0.017 (colour, where JPEG's halved colour resolution bleeds
inside a highlighter's picture region); the damage below gives 0.024 and up
for the measure that catches it, and colour damage 0.16 and up. Marks thinned
reach 0.46 on a faithful page (bound 0.5); a mark's colour 18.4 (bound 30)
against 44 and up for recoloured marks.

**Colour at the scale of a stroke** (`guard::registered`, `Settings::fringe`,
3 pixels at 300 dpi, scaled with the resolution). Real fresh colour scans of
plain black text failed the word-box colour measure at 0.30 to 0.51 (bound
0.03) and once the mark colour: the scanner's lens draws red and blue a
fraction of a pixel to either side of a black stroke's green (orange on one
side, blue on the other; JPEG's halved colour spreads it), while the layered
page draws the glyph in clean neutral ink, the better picture. So before
any colour measure the scan's red and blue are moved back onto its green:
in each square of 192 pixels, the least-squares fit of `C − G = a + b G +
c Gx + d Gy` (`Gx`, `Gy` the green's gradient; `a` takes the paper's tint,
`b` an ink's own colour, which lies on both sides of a stroke alike and not
along the gradient) gives each plane's shift `(−c, −d)`, at most 3 pixels
either way (a square without edges fits none: the gradient terms are damped
by one level squared a pixel); the shift is interpolated between the
squares' centres and each plane sampled bilinearly. The luminance measures
keep the scan as it is. The word boxes then compare colour as means over 7
x 7 pixels, where what JPEG left of a fringe cancels. Measured on synthetic
fresh scans (`ImageMagick`: a statement page of black Arial 9 to 18 pt,
bold, rules and a table; red shifted by +s and blue by −s pixels, then
paper, scanner blur, noise, JPEG): word-box colour / mark colour, before
(pixel by pixel) → now:

| Page | Before | Now |
|---|---|---|
| s 0.5 across, JPEG 95 4:4:4 | 0.146 / 11.8 (fails) | 0.000 / 13.2 |
| s 1.0 across, JPEG 90 4:2:0 | 0.287 / 28.4 (fails) | 0.019 / 23.2 |
| s 0.75 down, JPEG 90 4:2:0 | 0.490 / 23.0 (fails) | 0.002 / 20.8 |
| s 0.75 both ways, JPEG 95 4:2:0 | 0.556 / 21.7 (fails) | 0.021 / 18.7 |

The seven digit-column pages (below), fringed by 0.5 pixel across, went
from 0.21 to 0.57 to 0.000.

With the planes moved but compared pixel by pixel these pages still reached
0.017 to 0.37; with means alone (no moving), 0.02 to 0.35: the two together
are needed. Colour damage stays far outside: on the damaged pages (below)
red marks drawn black reach 0.56 (before 0.23) and mark colour 100, the
stamp's red marks drawn black 0.30 and 107, yellow text removed 0.14 to
0.74, coloured rules drawn in the text's ink 0.89 to 0.93 and 94 to 107;
the faithful pages reach at most 0.029 (the stamp page, as before) and mark
colour 27.3. The moved copy of the scan takes 4 bytes a pixel more while a
page is checked.

**Reading check** (`src/pageimage/verify.rs`). The pixel guard measures
distance; the reading check measures what matters in an archive. Every
picture that passed the guard is drawn, written as a PNG (a recompressed page
is its JPEG or JPEG 2000 file) and read by Vision, all pages of a run in one
batch (in batches of at most 256 MB of files, the files handed over, not
copied, and dropped before anything is encoded again), under the daemon's
stop flag. Each word of the text layer that Vision found (its box; the text
layer's text and Vision's own reading of the scan, which a reader may have
corrected; built from the places the text layer holds, in linear time) is
matched with the drawing's words whose boxes overlap it by a third of the
smaller box: one reads the same, or several side by side read the same
together, or one reads the same as several words of the scan side by side. A
word read differently with a digit in it fails the page, and so does a digit
word not read at its place whose string the drawing lacks while the drawing
has a digit string the scan lacks that no word read differently at its place
accounts for (read differently with its box elsewhere: `N of them away from
their place` in the message); more than 2 digit words not read at all fail
it too; other words may miss up to 2 a page or 4 % of its words (a word gone
from the drawing is a change the pixel guard sees). The pages that fall back
are encoded again together, on the encoder's threads, the stop flag checked
before each. When Vision reads none of a batch's drawings (two or more, or
the run's first), it is down: the check stops, and every page left keeps the
picture the guard accepted, said on its own line and counted in the summary
(`N not read back`). A recompressed page is read like a layered one, though
no reading changes its picture, because one Vision cannot read keeps the
scan (below).
Vision does not read the same picture twice alike: reading each scan again
as a PNG, it changed digit words on 10 of the 66 degraded pages (36 words)
and on 1 of the 31 measured pages (2 words on the W-2), and missed up to 2.6
% of the words of an undegraded page. A layered page that fails is built
again once with the words not read the same as picture regions and read
again; then it is stored recompressed and read again; when that fails too,
the better read of the two is stored (below): the reading check never sends
a page to the scan.

**Words found near their place** (`verify::readings`, `verify::near`). Real
pages with columns of short digit tokens (dates NN/NN, amounts) had digit
words "read differently" with an edit distance of 4 or 5 of 5 characters, a
wholly different string at the place, while Vision's reading of the scan
as PNG read them the same and the crops showed them drawn cleanly. If
Vision put a word's box on the drawing in the next row or column, matching
by place pairs it with the wrong token. So a word of the scan not read the
same at its place is then looked for among the drawing's words near it,
its centre at most 2.5 of its heights up or down (its line or the next one,
at a line pitch up to 2.5 heights) and the gap between the boxes at most 3
of its widths across (a word at least two heights wide), among the words of
the drawing that no word of the scan read the same at its place, each of
them taken for one word of the scan at most (the most words found, nearest
first: augmenting paths). So a dropped token is still missing by count, and
a token changed into another class of characters is still read
differently. The reading's counts say how many words were found only near
their place, and compare the digit words of the scan and of the drawing as
two multisets of folded strings wherever they are (missing, extra).

Synthetic digit-column pages (`ImageMagick`: a ledger of nine columns of
dates NN/NN, 4-digit references, quantities, prices and amounts in Arial 8
and 9 pt and Avenir 7 to 10 pt, rows 1.2 to 1.6 times the type size apart,
a light grey grid, fringed by 0.5 pixel, JPEG 92 4:2:0; seven pages, 3,723
digit words): Vision put a box in the next row once (one word found near
its place). What reproduced the real pattern instead was Vision reading a
block of digit-only tokens as text turned 180 degrees, on the scan of one
page ("1773" as "ELLI", "1447" as "LEtL", read so on its PNG too) and on the
drawing of others ("7020" as "OZOL", "19/01" as "10/61": 4 of 5
characters, while the scan and its PNG read them right): of the 101 digit
words read differently on the seven drawings, 38 (on four pages) are
within a character of the scan's reading turned upside down (27 of 67 on
the worst page). `page_diag` counts these words, so real pages can tell the two
causes apart; the check itself does not accept turned readings. (These
pages also fail the guard on dark lost: their 1-pixel grid, 44 levels under
the paper, goes into the background and is lost where it crosses a word
box.)

**When both pictures fail the reading check.** When the layered page fails
the reading check the recompressed page usually fails it too, and such a
page kept its 2 to 5 MB scan for Vision's instability rather than its own:
on 58 real pages every page kept as scanned got there so, its recompressed
page typically with 1 to 3 digit words read differently, and Vision's own
re-reading of a JPEG 0.9 copy of the scan differs from its reading of the
scan by as many on many of them. A plain re-compression that passes the
pixel guard cannot be expected to read every digit word alike, so the
reading check only chooses between the two pictures; it never sends a page
to the scan. Each layered picture that passed the guard and was read keeps
its verdict, word by word (the best read of the first try and the repaired
one: fewest digit words read differently, then fewest words missed). When
the recompressed picture then fails the reading check too:

- when it reads no word better than the layered one (every word the layered
  picture does not read the same, it does not either, and every digit word
  the layered picture reads differently, it reads differently too; the words
  are compared, not their counts, so two pictures that misread different
  words are not alike), the layered picture is stored (an inconclusive
  reading), and stderr says `reading check inconclusive: the plain
  re-compression reads no better (layered: N digit words read differently,
  M words missed; recompressed: N', M')`;
- otherwise the recompressed picture is stored, and stderr says `reading
  check: both forms differ from the scan's reading; the plain
  re-compression reads better (layered: N digit words read differently, M
  words missed; recompressed: N', M')`, or, when no layered picture was
  read (it failed the guard or Vision could not read it), `reading check:
  the plain re-compression differs from the scan's reading and no layered
  form was read (recompressed: N' digit words read differently, M' words
  missed)`.

The summary line counts both kinds. The pixel guard still stands over
whatever is stored: a layered page failing it never takes the first path,
and a recompressed page that fails it, or that Vision cannot read, leaves
the scan. On the damaged pages no damage would be stored layered by
either path (the `inconclusive` and `stored` columns of `guard_damage`:
the damage the reading check alone catches reads worse than the
recompressed page, so the recompressed page is stored).

**Look-alike folding** (`verify::fold`). Before two readings of a word are
compared, characters that print alike are folded into one class each, so a
substitution within a class is not a difference. Measured first: Vision's
reading of each synthetic page's scan against its reading of the same scan
saved as PNG and as JPEG 0.9 (Vision's own instability; the differing
stretches of each word aligned by edit distance, counted by characters
only). On the 14 code-dense pages 27 of the 29 differing stretches are
substitutions within the classes below (0/O 9, 1/I 6, `|` for `I` 4, `Q`
for `0` or `O` 4, 2/Z 3, l/I 1), the other two a bullet read as digits and `f` read as `t`;
on the 31 measured pages 2 of 86 (the rest are letters of words without
digits misread: `n`/`r`, `t`/`f`, `i`/`t`, letters more or less); on the 66
degraded pages 12 of 300 (`.`/`,` 4, 1/I, 0/O, Q/D, 8/B, 1/!, l/i; the rest
real misreadings of degraded print: `S`/`B` 5, `8`/`0`, `8`/`5`, `6`/`0`,
`$`/`8`, digits lost or added, which stay differences). On the drawings
Vision also writes a Latin `T`, `Y`, `P`, `K`, `e` as the Cyrillic letter of
the same glyph. The classes are those seen plus the obvious print
look-alikes, kept conservative:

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
the case of a letter whose capital has another shape. Measured with the
checks as a run has them (guard bounds, no digit word read differently), on
the 14 code pages, strict / folded: the scan as PNG passes on 8 / 14 pages
(6 / 0 digit words read differently in all), as JPEG 0.9 on 3 / 14 (20 / 0);
drawn with soft masks 0 / 11 (89 / 8), with 1-bit stencils 0 / 3 (162 / 34);
codes read as the generator wrote them, of 1088: on the scan 692 exactly,
1068 folded; on the soft drawing 695 / 1077, the stencil drawing 663 /
1047. On the 31 measured pages the soft drawing passes on 24 / 25 (the scan
as PNG 29 / 29), on the 66 degraded pages 43 / 44 (PNG 56 / 56): there
Vision's differences are real misreadings, which folding leaves alone. A
second run of the code pages gave 9 of 14 folded for the soft drawing (3 for
the stencils): the outcome moves with Vision's reading.

What the reading check catches that the pixel guard (as first built) did
not: on the faded thermal receipt of the digits page, Vision read "093861" as
"093361" and "500G" as "500€" on the drawing; on the 5 pt page, "$50.00" as
"$30.00" and "84150-0418" as "84130-0918". The guard's word-box measure in
squares of the word's height was added after these and now catches the
receipt as well (the page is repaired and reads the same); the 5 pt page
still reads differently after repair, and its recompressed page no better,
so it is kept layered on an inconclusive reading. Its cost: Vision
reads every stored page once more, a PNG of the drawing is written, and a
failed page is built again: with the check, the 31 measured pages took 43.7 s
of wall time instead of 9.2 s (1.4 s a page instead of 0.30 s), the 66
degraded pages 90.0 s instead of 20.0 s.

A page that fails the pixel guard is stored at the next level (one that
fails the reading check goes no lower than recompressed, above); so is a
page whose picture
would not be smaller than the scan as received, that the PDF writer would
refuse (its own checks, made before anything is written), or whose encoder
panicked (the panic is caught in the encoding thread, and so is one in the
reading check's weighing of a page; the page keeps its scan). When the
daemon's stop flag is set, the pages not yet stored keep their scans. If the
writer still refuses a stored picture it writes the scan for that page
instead, so one picture never fails a document, and says so (`page N: the
PDF writer refused the L picture; wrote the scan as received`, the page's
report marked, and a count). One line on stderr per fallback and per page
stored although both pictures failed the reading check, numbers and names
of measures only, and one line per document, `page pictures: N layered with
E edges (M black and white; K on an inconclusive reading check), N
recompressed (K on a failed reading check), N kept original; A MB -> B MB in
S s; N not read back (Vision read none of the drawings); fallbacks: guard N,
vision N, failed N, larger N, memory N, stopped N` (E is the `--pdf-edges`
setting, said when a layered page other than a black-and-white one drew its
inks with it; the parts with a count of 0 are left out).

**Damaged pages** (`examples/guard_damage.rs`). Layered pages damaged on
purpose; each must be rejected. Which check rejects it (both checks on the
digits page, which has every feature; the same cases on the invoice, the
stamp, the highlighter, the pencil and the black-and-white form pages agree):

| Damage | Pixel guard | Reading check |
|---|---|---|
| a digit's counter filled | rejects (dark gained 0.05 to 0.08, light lost) | no change read |
| an "8" thinned to a "3" | rejects (light gained 0.024 to 0.10) | a digit read differently |
| an amount's decimal point removed | rejects (marks lost) | a digit word read differently |
| an amount's comma's tail removed (a full stop left) | does not reject | a digit word read differently (`,` and `.` are not one class in a word with a digit) |
| a minus sign removed (bank statement and utility bill pages) | rejects (marks lost, dark lost) | a digit word read differently |
| a word deleted from the ink masks | rejects (everything) | word not read |
| a word moved 4 pixels | rejects (marks lost and added, box groups) | no change read |
| red marks drawn black | rejects (mark colour 103, colour 0.28) | no change read |
| a line of yellow text removed | rejects (colour, tile, marks) | words not read |
| a faded receipt blurred as a 100 dpi background | rejects (marks lost, dark lost 0.048) | digits read differently |
| a 9 pt reverse-video line blurred the same way | rejects (marks lost, dark gained) | no change read |
| a 15 pt bold reverse-video heading blurred the same way | rejects with sharp edges (light gained); **not rejected** with soft masks (it stays legible; Vision reads it the same) | no change read |
| every ink mask inverted | rejects (everything) | nothing read |
| the background moved 4 pixels | rejects where the background holds marks (digits, pencil, highlighter, stamp) | no change read |

On the invoice, whose background is paper tone only, and the black-and-white
form, whose background is one flat tone, moving the background changes
nothing the guard sees (nor a reader). With the soft masks every case the
pixel guard rejected with the stencils it still rejects, on all six pages;
the undamaged digits page now passes the reading check (with the stencils
Vision read it differently, so every damage to it counted as caught by the
reading check too, the 15 pt heading included). With look-alike folding
(Reading check) each of the 40 damage cases on the six pages is caught by
the same check or checks as without it: the "8" thinned to a "3" is still a
digit read differently on the digits, stamp and black-and-white form pages
(and the pixel guard's on all of them). With colour compared at the scale
of a stroke, words found near their place and the inconclusive reading,
every case caught before is still caught, by the pixel guard wherever it
caught it before (the stamp page's cases count as caught by the pixel guard
alone when Vision happens to read its undamaged drawing the same); none
would be kept on an inconclusive reading (each damage that the reading
check alone catches reads worse than the page recompressed). The four
ruled-table pages (`rules_*`, below) add 40 cases, among them the coloured
rules drawn in the text's black ink (word-box colour 0.89 to 0.93, mark
colour 94 to 107) and the mid-grey rule drawn in it (marks added and
thickened); all are caught but the background moved 4 pixels on the three
whose background is paper only. With the reading check choosing between
the layered and the recompressed page (never the scan), each of the 80
cases on the ten pages is caught by the same check or checks as before,
and every caught case would be stored recompressed (the `stored` column).
With sharp edges and one colour treatment a page, every case caught with
the soft masks is still caught by the same checks, and the pixel guard
catches three more: the 15 pt heading (light gained) and the background
moved on two of the ruled-table pages (light lost and colour, marks
lost); only the background moved on the invoice and on one ruled-table
page, both paper only, is caught by neither and would be stored layered
(78 of the 80 caught; Vision happened to read the undamaged digits and
black-and-white form drawings differently in that run, so their cases
count as caught by the reading check too). With the punctuation of amounts
kept, moved digit words counted as read differently, the inconclusive
reading weighed word by word, and the encoder's work done once a page,
each of the 80 cases is caught by the same checks and stored as before,
and the ten new ones are caught: an amount's decimal point removed (seven
pages) by both checks, its comma's tail removed (three pages: the digits,
the invoice and the black-and-white form) by the reading check alone, which
reads a full stop where the scan has a comma (folded together, as before,
the drawing would read the same and nothing would catch it); each would be
stored recompressed. No page of the set has a negative amount; on seven
more `tools/synth` pages (bank statement, paystub, EOB, utility bill, W-2,
dense table, 5 pt print) the decimal point is caught on all seven (by both
checks, or the reading check alone on the 5 pt page), the comma's tail on
all seven (by the reading check, and on the EOB the pixel guard too), and a
minus sign removed, on the two pages that have one, by both checks; of
their other cases only the background moved, on these paper-only pages, is
caught by neither (on the 5 pt page, whose undamaged drawing is kept on an
inconclusive reading, it would be stored layered).

**Measurements** (`examples/pdf_images.rs`, `PIPELINE=1`: the encoder as a
run uses it). 31 synthetic pages, 300 dpi 2550 x 3300, paper tone and
texture, scanner blur, sensor noise, JPEG quality 95 4:4:4 (4.7 to 5.5 MB
each) unless said: 17 made with ImageMagick (a letter with a colour logo and
a blue signature and its five text pages; 6.5 to 7 pt print; a red stamp
over text with a logo; highlighter in three colours over text; a photo;
coloured text; a ruled table; handwriting, an ellipse and two signatures in
blue and black; pencil-faint marks 15 to 40 levels under the paper; a page
skewed 1.6°; a blank page with two specks; show-through of a mirrored page),
8 clean pages of `tools/synth` through the same scanner model (invoice, bank
statement, paystub, W-2, utility bill, EOB, a dense table, 5 pt print), and
6 for the marks of real paper: amounts and dates with a reverse-video
heading and line, a thin red pen check and underline, a line of yellow text
and a faded thermal receipt (`digits`); 220 dust specks, two punch holes, a
dark edge shadow, a fold line, three lines of light grey text and a halftone
logo (`marks`, and the same as a quality 35 4:2:0 JPEG of 0.3 MB,
`marks_lowq`); a darker band of paper under a faint broken line (`band`);
and two pages scanned in black and white (above). Bytes of the page picture
(sharp edges, the default) with the pixel guard alone, then as stored with
the reading check, and the reading check's counts (words not read the same
/ words; digit words read differently + not read / digit words):

| Page | Guard alone | Seconds | Stored with the reading check | Bytes | Reading |
|---|---|---|---|---|---|
| letter (logo, signature) | 60.0 kB | 0.88 | layered | 60.0 kB | 0/287, 0+0/9 |
| letter pages 2 to 6 | 61.9 to 66.3 kB | 0.90 to 0.93 | layered | 61.9 to 66.3 kB | 1/2055, 0+1/7 |
| small print | 109.2 kB | 1.30 | layered | 109.2 kB | 7/1409, 0+0/18 |
| stamp over text | 78.3 kB | 1.70 | layered | 78.3 kB | 4/304, 0+0/1 |
| highlighter | 66.0 kB | 0.91 | layered | 66.0 kB | 0/341 |
| photo | 288.7 kB | 1.28 | layered | 288.7 kB | 0/187 |
| coloured text | 59.4 kB | 0.93 | layered | 59.4 kB | 0/296, 0+0/1 |
| ruled table | 43.4 kB | 0.68 | layered | 43.4 kB | 0/179, 0+0/63 |
| handwriting, signatures | 50.5 kB | 0.83 | layered | 50.5 kB | 0/252, 0+0/1 |
| pencil marks | 58.2 kB | 0.88 | layered | 58.2 kB | 2/364, 0+0/1 |
| skewed 1.6° | 68.0 kB | 0.93 | layered | 68.0 kB | 0/391 |
| blank | 11.7 kB | 0.48 | layered | 11.7 kB | 0/0 |
| show-through | 49.7 kB | 1.04 | recompressed on a failed reading check (the mirrored words of the other side are not read on the drawing, after repair, nor on the recompressed page, which reads three of the other words the layered page misses) | 462.6 kB | 140/312, 4+0/4 |
| invoice, EOB, utility | 46.0 to 51.8 kB | 0.70 to 0.76 | layered | 46.0 to 51.8 kB | 2/719, 0+1/167 |
| bank statement | 45.6 kB | 2.02 | layered on an inconclusive reading (a digit word read differently, after repair; the recompressed page reads the same word differently) | 49.0 kB | 1/171, 1+0/61 |
| paystub | 40.5 kB | 0.65 | layered, after repaired words | 43.3 kB | 0/156, 0+0/49 |
| dense table | 28.6 kB | 0.59 | recompressed on a failed reading check (a digit word read differently on the layered page, after repair; the recompressed page reads another one differently) | 437.8 kB | 1/121, 1+0/54 |
| 5 pt print | 45.7 kB | 1.10 | layered on an inconclusive reading (a digit word read differently; the recompressed page reads no better) | 45.7 kB | 2/108, 1+0/25 |
| W-2 | 113.0 kB | 2.23 | layered on an inconclusive reading (a digit word read differently, after repair; the recompressed page reads no better) | 123.5 kB | 2/439, 1+0/59 |
| digits | 66.1 kB | 1.98 | layered, after repaired words | 65.6 kB | 0/175, 0+0/27 |
| marks / marks_lowq | 107.5 / 106.6 kB | 1.79 / 1.80 | layered / layered | 107.5 / 106.6 kB | 11/389, 8/389 |
| band | 58.4 kB | 0.85 | layered | 58.4 kB | 2/354 |
| black and white: letter / form | 79.0 / 69.9 kB | 0.68 / 1.40 | layered / layered, after repaired words | 79.0 / 121.6 kB | 1/393, 3/438 |

With the guard alone all 31 pages are layered, 2.17 MB in all; with the
reading check 29 are layered (3 on an inconclusive reading) and 2
recompressed on a failed reading check, 3.06 MB in 25.0 s (35.2 s before
the guard's scan side was made once a page and the failed pages encoded
again in parallel): the show-through page and the dense table are stored
recompressed although both their pictures fail the reading check, because
the recompressed page reads a word the layered one misses (weighed by
counts, the show-through page was kept layered on an inconclusive
reading); the bank statement is now layered on an inconclusive reading,
its two pictures misreading the same digit word.
Seconds are one page's encoding on one of four threads (a shared Apple
silicon Mac under load), the guard, repairs and JPEG 2000 search included.
The reading check's outcome on a page varies from run to run as Vision's
reading does.

The six pages of real-paper marks, with the old guard (before this one): the
digits, marks and marks_lowq pages failed the old guard (11, 14 and 20
marks lost) and the black-and-white pages failed it (49 and 12 marks lost);
only band passed. Now all six are layered. The band page does not reproduce
what real pages showed (marks 34 to 41 levels dark along a line, lost to the
blurred background): four variants of it (a continuous or broken line, 2 to
5 pixels, 35 to 65 levels) passed the old guard as well, because the old
encoder put the line into the stencil.

On 66 pages of the degraded `tools/synth` set (one variant per page family,
older 0.3 to 1 MB JPEGs): with the guard alone all 66 are layered, 2.64 MB
in all; with the reading check 52 are layered (13 black and white, 5 on an
inconclusive reading), 14 recompressed (12 on a failed reading check) and
none kept original, 6.11 MB in 54.3 s (the build before the changes above,
run just before on the same machine: 58 layered (9 inconclusive), 8
recompressed (7), 5.17 MB in 78.0 s). Every fallback there is the reading
check's (64 times). The six pages that went from layered to recompressed
are five where the recompressed page, failing too, reads some word the
layered page misses (four dot-matrix or 5 pt pages with 4 to 23 digit words
read differently on the layered page and as many or more on the
recompressed one, and a restaurant receipt with one each, different words),
and one whose recompressed page now passes; seven pages count a digit word
read differently away from its place in some reading. The inconclusive
reading keeps layered the pages whose two pictures are misread on the same
words; no page keeps its scan. Vision is unsteady on these pages: reading each
scan again as a PNG changed digit words on 10 of them (36 words; up to 8 on
one dot-matrix page) and missed up to 30 % of the words of a dot-matrix
page, so many of these fallbacks are Vision's noise and some are real (dot
matrix and 5 pt print read differently on the drawing more often than on the
re-read scan). With the old guard, 14 of the 66 failed it and none was
read back.

**Compressed text layer.** A page's content stream (the drawing of its
picture and its invisible text, about 41 kB a page of hex strings) is
compressed with Flate (`flate2`, its pure-Rust `miniz_oxide` backend, best
compression) in every document where a page picture is re-encoded; a
document whose pages all keep their scans is written exactly as before
(byte for byte apart from the random `/ID` and the dates, checked on the
six-page letter against the writer before this change). PDFKit
(`tools/pdf-text-check.swift`) extracts the same text from the compressed
layered and recompressed letters as from the original, page for page.

**Six-page letter** (the letter and its five text pages, 31.1 MB of JPEGs),
as the measurement tool writes it (the pixel guard alone):

| Level | Size |
|---|---|
| `layered` (1-bit stencils, the default) | 0.44 MB |
| `layered` with 4-bit soft masks | 1.79 MB |
| `layered` with 2-bit soft masks | 0.98 MB |
| `recompressed` | 3.59 MB |
| `original` | 31.3 MB |

(JPEG 2000 and the compressed text layer included; without them the
stencils' letter was 0.69 MB and the recompressed one 4.64 MB.)

**Time.** Pages are encoded in parallel on at most four threads, no more
than `--workers` or the cores, and no more than fit in 1 GiB at about 20
bytes a pixel (a 300 dpi page takes about 170 MB at its peak, so four at 300
dpi, one at 600 dpi; the soft masks add about 10 MB, each ink's mask checked
against its coded form and dropped before the layers are decoded). The same
1 GiB bounds the threads that draw the pages for the reading check and those
that encode again the pages that fail it; it does not count the drawn pages
handed to Vision (at most 256 MB of files a call) nor Vision's own memory. A
page that alone would need more than 1 GiB (above about 53 megapixels, a
letter page past about 750 dpi) is not encoded and keeps its scan (`fallbacks:
memory`). The guard's side of the scan (its colour registered, its halved
planes and marks, each word box's darkness and colour offsets) is computed
once a page and used by every check of it (the black-and-white candidate,
each round of repair, the recompressed page); a word box's part is kept when
the boxes' regions take no more than the registered scan would (4 bytes a
pixel), else recomputed for each check from it. The 31 pages took
25.0 s of wall time with the reading check (0.8 s a page: the drawn pages
written as PNGs and read by Vision, failed pages built again in parallel,
recompressed with the JPEG 2000 search, and read again), the 66 degraded
pages 54.3 s (78.0 s with the scan side made at every check and the failed
pages encoded again one by one), the 18 code and ruled-table pages 19.1 s,
the 11 fringed pages 22.0 s, the six-page letter 3.6 s; with the guard alone
the 66 pages' encoding takes 49.8 s of thread time instead of 57.9 s (the
scan side once a page gives the same reports bit for bit; the one bilinear
stretch moves a few bytes of a background here and there). A layered page takes 0.5 to 2.2 s to encode
on one of four threads, the guard and repair included (soft masks about 0.2
s more).

**Viewers.** Tests draw written layered pages with `CoreGraphics`' PDF
renderer and compare them with `scand`'s own composition and, region by
region, with the scan (above). The guard's composition decodes the images
through `ImageIO` into device RGB as the renderer does, and on the test
pages each region's mean colour is drawn within 0.2 of it, so the run does
not draw its pages through the renderer as well: that costs about 0.1 s
and 34 MB a 300 dpi page (`page_diag --encode` does it for one page, from
the PDF bytes), and the case it caught here (grey and colour images of one
page) the PDF writer now refuses. PDFKit
drew the earlier single-mask layered pages within 0.0004 to 0.0074 RMSE
(0..1) of the composition, and Quick Look's thumbnail of the layered letter
was within 0.018 RMSE of its thumbnail of the original letter.
`tools/pdf-text-check.swift` reports the same words, positions and line
selections on the six-page letter at every level, and `lopdf` reads a
layered page's text and images (`tests/pdf_roundtrip.rs`). Not tested:
Chrome's and Acrobat's renderers; the constructs used (`DCTDecode`,
`CCITTFaxDecode` with `/K -1`, stencil masks filled with a colour,
`/Interpolate`, an image drawn past the `MediaBox`) are PDF 1.3, an image's
`/SMask` (a soft mask image of another size than its image, 4 bits a
sample, `FlateDecode`) PDF 1.4, and `JPXDecode` PDF 1.5 (above).
`CoreGraphics` draws the soft-masked inks as `scand` composes them (within
0.15 RMSE of 255 levels on the test page).

**What the layered page does poorly.** Size: with `--pdf-edges soft` a
text page is 0.2 to 0.3 MB (0.5 MB of small print), four times the 1-bit
stencils of the default, and a page scanned as a small, low-quality JPEG
(0.2 to 0.3 MB) can no longer get smaller and keeps its scan. A grey page
draws its paper's light tint as neutral grey, everywhere alike (within the
guard's tile bounds). On pages dense
with codes Vision changes its reading of some characters for any change of
the pixels, even of the paper's grain (Ink edges); with look-alike folding
most such pages pass with soft masks, and a page whose recompressed form
reads no better is kept layered on an inconclusive reading; so the reading
check no longer tells a page whose inks changed a digit from one Vision
misreads on both pictures alike, and only the pixel guard stands between
them. Vision also reads blocks of digit-only tokens as text turned 180
degrees now and then (Words found near their place). Faint pencil (kept,
about a quarter fainter and softer at 100 dpi, unless a straight run of it
is ink); grey text next to black text of the same hue may take the black
(the palette merges inks within 24; ruled lines are kept apart); at halved
colour resolution (4:2:0 JPEG) a coloured rule's colour bleeds into the
black letters next to it in the scan, which the drawing does not copy, so
such a page needs repair; 5 pt print and dot-matrix print read differently
often, on the recompressed page as well, and such pages are now mostly kept
layered on an inconclusive reading; a light grey 1-pixel grid (about 44
levels under the paper) goes into the background and fails the guard's
dark-lost measure where it crosses a word box; with `--pdf-edges soft`, a
15 pt bold reverse-video heading blurred to 100 dpi would pass the guard (it
stays legible; with the default stencils the guard rejects it, light
gained). Photos are stored at full resolution and quality 0.5, so a photo
page is about 0.4 MB. The checks are validated at 300 dpi only: their sizes
in pixels scale with the resolution (the guard's tiles, windows, smallest
marks and clusters, the repair grid, the colour cells), but their one-pixel
tolerances (a stroke may be a pixel off; the 3 x 3 and 5 x 5 neighbourhoods
of the word-box measures and of the inks' colours) do not, and no page at
another resolution was measured.

## Handwriting and rotated text (Stage 4)

The Vision module keeps the four corners of every line and word, which give
the line angle, and the PDF writer writes a line along its baseline when it is
tilted by more than about 2°. A whole page turned by a quarter turn is
brought upright before layout (Page orientation, above). This section is
about text at other angles within a page, and about a turned block on an
otherwise upright page, which Page orientation leaves as it is. Not yet
handled: the layout grouping assumes horizontal lines, and the readers'
crops are upright rectangles. Required changes:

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
5. **Handwriting in the page picture.** The layered page (Page pictures,
   below) puts pen strokes outside Vision's boxes in its stencil, with their
   colour, and pencil-faint ones in its 100 dpi background; a page whose
   marks the guard finds lost is stored recompressed. Handwriting read as
   text keeps its OCR text over it like any other word.
6. **Strongly rotated text.** On whole synthetic pages Vision read text tilted
   by 15° as well as level text, and text tilted by 45° not at all (0 to 4
   characters a page; Page orientation, above). For notes beyond some angle,
   add a fallback: detect ink outside known text, try rotations, and run
   Vision again on the rotated crop. Where that angle lies between 15° and
   45°, and whether a small note behaves like a whole page, is not measured.

## Resolution experiments (Stage 4)

The layered page already stores each layer at its own resolution (stencil
and pictures at scan resolution, background 100 dpi, ink colour 50 dpi; Page
pictures, below). Open: whether scanning at 600 dpi and keeping the stencil
at 600 dpi is worth its size. Test pages: typed letter, tiny print (receipt or footnotes), diagonal handwritten
note in pen and in pencil. Scan each at 300 and 600 dpi; compare OCR error rate
per method, scan time per side, and final PDF size. Expected default: 300 dpi;
600 dpi only if handwriting or sub-6-pt print measurably improves.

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

What was observed here, without touching the owner's settings: a release
build is signed ad hoc by the linker (`flags=0x20002(adhoc,linker-signed)`,
identifier `scand-<hash>`), and its designated requirement is its own cdhash,
so each build that changes the code is a new program to the privacy checks,
which key Files and Folders grants on that requirement. Signing with an
identity under a fixed identifier makes the requirement the identifier and
the certificate, the same for every build. `scand install` signs the whole
bundle, inside out, ad hoc by default and with an identity when one is named
or one called `scand local signing` exists (then with the hardened runtime;
README, "Signing"); it never creates one. Whether local network privacy
keeps its grant across an update signed with a self-signed identity, whose
UUID changes with the code, was not tried (it would mean changing the
owner's grants).

The login job starts `scand daemon` at login from the stable path
`/Applications/Scand.app/Contents/MacOS/scand`; macOS shows the job as
Scand's under Login Items & Extensions and says once that Scand can run in
the background (the SMAppService trial asked for no approval, ad hoc or
with a certificate). The daemon checks that it can write the output
directory when it starts, so the Desktop prompt comes at start-up, not
after the first scan. Notifications are posted through `osascript`, so they
appear as coming from Script Editor and may need allowing there; native
notifications from the bundle are a later decision.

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
- Tiebreaking: candidate building, picture geometry, request planning and
  limits, answer parsing and the tier flow, with fake tiers (built).
- The spool (partial sides, the manifest, memory bounds), the blank-side rule
  (synthetic JPEGs) and the `scand scan` job with a fake scanner, covering
  complete, partial and failed scans (built).
- The daemon loop with a virtual clock and scripted discovery, status and job
  timelines; start-up recovery of a real spool directory; the config file; the
  plist text (built). The eSCL status client against an in-process TLS server
  with a generated certificate: first contact pins it, a different certificate
  is refused before any request byte is sent, and bad replies and timeouts are
  errors (built). None of this has met the real scanner: the handshake with its
  real certificate, the literal loaded-feeder status and any real scan are not
  yet verified on hardware.
- A manual PDFKit check, `tools/pdf-text-check.swift` (a Swift script), reads
  a PDF back as Preview would: each word's extracted string and selection
  bounds, then the owner's drag from the first to the last word of every line,
  which must select exactly that line's words, single-spaced.
- ESC/I-2 framing and token parsing, tested against recorded byte fixtures
  (built). A fake scanner that replays a recorded session transcript, for
  end-to-end tests without hardware (built for the session layer; a replay of
  a real scan is still to be recorded).
- Engine readers: the protocol, the trusted-path checks, the deadline and the
  restart rule against fake servers, and the batch lane's order, budget and
  stop behaviour (built, `src/reader/engine/tests.rs`,
  `tests/engine_reader.rs`, `src/pipeline/tests/batch.rs`). Model-written names: the request (a long number reaches the prompt as printed),
  title and source cleaning, the name's length budget, the request, the recorded name and recovery (built,
  `src/namegen/`, `src/scan/job/tests.rs`). One test, `tests/engine_real.rs`,
  runs the real servers and models on a synthetic page; it skips itself where
  Metal is unavailable, such as inside the Claude command sandbox.
- Atomic save and name-collision logic (built, `src/publish.rs`).
- The trigger state machine (appear, loaded, settle, scan, empty, loaded
  again; jam and Blocked) as a pure function with unit tests (built).
- A first hardware run, in order: the observe-only daemon (`scand daemon
  --observe-only --duration 60`) while paper is put in and taken out and the
  scanner is switched off and on; then one `scand scan` with a recorded
  transcript, to become the end-to-end fixture; then the daemon in the
  foreground. Not done yet.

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

- Blank-side ink threshold (default 0.0001 of the pixels), tuned on real
  blank sides.
- How the own-mark guard's thresholds behave on real blank backs and real
  faint marks: they rest on synthetic paper only (see Bleed-through, Blank
  backs of the synthetic set).
- eSCL `AdfState` values for loaded, jam and open cover on this device. Only
  `ScannerAdfEmpty` has been seen.
- Whether the daemon's pinned certificate handshake works against the real
  scanner, and whether the first real scan behaves as the fake scanner does.
- Whether the scanner re-announcing itself (for example after a Wi-Fi drop)
  with paper still loaded would start an unwanted scan.
- The `PARA` token for double-feed detection, and whether to enable it.
- Whether real scans show pages that Page orientation leaves as scanned
  (mixed-orientation pages, pages of tiny print) often enough to need more
  than the 180° probe; only synthetic pages have been measured.
- Local Network permission and notifications for a launchd-started binary
  (see macOS permissions).
- The fidelity guard's bounds and the layered page's numbers rest on
  synthetic pages only (see Page pictures). Real pages failed the earlier
  guard mostly on faint marks outside the word boxes; how often they fall
  back now, and how often the reading check sends them down for Vision's own
  noise, is not measured.
- Whether a lossless JBIG2 generic-region coder (about a quarter smaller
  stencils than Group 4, estimated) is worth writing; see Page pictures.
- Sign-in of the hosted models from a LaunchAgent (see Language-model
  access).
- Jam behaviour: a partial PDF marked incomplete (the default today), or hold
  the scanned pages and append the rescanned ones (see Failure rules).
- Whether a power cycle should clear a jam. After a jam the machine is
  Blocked, and a scanner that disappears and re-announces with paper still
  loaded lets it scan again (see State machine).
- Whether the Start button is visible over the network (see Trigger).
- Whether the two local readers share blind spots: two readers that misread a
  word in the same way would agree, and a similar wrong text would replace
  Vision's word.
- The production input resolution for each local model (see Local model
  engines). The provisional defaults (PaddleOCR-VL crops at about 200 dpi,
  OvisOCR2 at 2048² max pixels) await more real pages.
- Log rotation: nothing rotates `~/Library/Logs/scand/scand.log`.
- Manual `scand scan HOST` still resolves a host name itself; only the daemon
  takes a numeric address.
- The recovery worker's abandonment after the shutdown wait (a stop arrives
  and recovery does not end in time) has no direct test.
- `scand install` runs `launchctl bootout`, `open -g`, the main program's
  `--register-service`, `--service-status` and `--unregister-service`,
  `defaults delete`, signals the old window by its exact executable path,
  and parses `launchctl print`; the property lists are checked with `plutil
  -lint` and the signed bundle with `codesign --verify --strict --deep`, and
  the window's exact-path quit and the verbs' time limit run against real
  processes the tests start, but these steps, the main program's
  registration and repair and the service's self-uninstall (its
  unregistering and `launchctl bootout`) have run only against fakes and
  scratch folders, never against launchd and `SMAppService` with the real
  bundle. The trial kits proved each mechanism
  separately; the job label equal to the bundle identifier, the
  `ProgramArguments` beside `BundleProgram` and the unregistering from a
  second process of the bundle (rather than the job itself) were not part
  of them.
- If `statvfs` fails, the free-space check passes and the scan goes on. Only a
  failed write ends it.

## Prototype

An earlier TypeScript/Swift prototype (`scan.ts`, `probe.ts`, `ocr/`) was the
working reference for the scan driver and the OCR pipeline. What was ported:

| Prototype | Becomes |
|---|---|
| `scan.ts`: working ESC/I-2 duplex scan driver | The Rust ESC/I-2 session above |
| `probe.ts`: read-only `INFO`/`CAPA`/`RESA`/`STAT` probe (never sends `PARA` or `TRDT`, so it cannot feed paper) | A `scand probe` diagnostic command |
| `ocr/vision-words.swift`: Vision word boxes and candidates as JSON | The Vision module, `src/vision.rs` (Rust, `objc2`) |
| `ocr/align.ts` + tests: word-level edit-distance alignment, with similar-word substitution cheaper than delete + insert so "B-l" pairs with "B-1"; line change ratio | Rust aligner, tests ported (`src/correct/align.rs`) |
| `ocr/pipeline.ts`: columns, windows, blind reads, votes, disputes, guardrail, report | Stage 2 correction: layout blocks replace the columns and windows (`src/layout.rs`), then `src/pipeline.rs` and `src/correct.rs`; tiebreaking of disputes is `src/tiebreak/` |

The port differs from the prototype in one behaviour of the scan driver: the
prototype looked for a lowercase `#err` in the `STAT` reply header only, and
the scanner reports `#ERR` in the data block, so its check never fired. The
port checks both spellings in both places.
