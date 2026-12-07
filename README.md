# scand

`scand` is a macOS background program that watches an Epson ES-C320W on the
LAN, scans whatever is loaded in the feeder over ESC/I-2, runs OCR, and writes
searchable PDFs to the Desktop. The design, measured scanner facts, and open
questions are in [DESIGN.md](DESIGN.md).

## Probe

`scand probe <host> [--record <file>]` connects to `<host>:1865`, runs `INFO`,
`CAPA` and `STAT` (read-only; it never sends `PARA` or `TRDT`), prints every
token, and exits non-zero on error. `--record` also writes a byte transcript of
the session (format in `src/esci2/transcript.rs`) for the fake-scanner tests.

## PDF writer

`scand::pdf::PdfWriter` streams a multi-page PDF to any `io::Write`, one
`add_page` call per scanned side: the scanner JPEG is embedded as-is
(`DCTDecode`) and the OCR text becomes invisible text (render mode 3) in an
embedded glyphless font, so search and selection work in any language. Module
docs in `src/pdf.rs`; the font is documented in `src/pdf/font.rs`.

The text layer is built from lines, not loose words (`Page::lines`, each a
`Line` with its words in reading order, a baseline and a text height). All the
words of a line share one font size and one baseline, each word is stretched to
its own box width, and a real space character spans the gap between words, so
Preview selects along the line and extraction gives `word word word`. Baseline
and height come from the OCR engine's line corners when the caller has them
(`Line::new`), or are fitted to the word boxes (`Line::from_boxes`, method in
`src/pdf/baseline.rs`: descender and comma outliers are ignored, and a tilt
under 2 degrees is written level, because PDFKit cannot select along even a
slightly rotated line).

- `cargo run --example sample_pdf -- OUT.pdf PAGE.jpg WORDS.json ...` builds a
  PDF from a JPEG and word boxes (the JSON that `vision-words.swift` writes;
  Vision's fragments of one printed row are merged into one line unless
  `MERGE_ROWS=0`). It also writes `OUT.pdf.expected.json`; `FIT_REPORT=1`
  prints each line's fitted baseline.
- `swift tools/pdf-text-check.swift [--quiet] OUT.pdf OUT.pdf.expected.json`
  reads the PDF back with PDFKit (the engine behind Preview). It checks each
  word's extracted string and selection bounds, then repeats the owner's drag
  (`PDFPage.selection(from:to:)`, first word to last word) on every line and
  requires exactly that line's words, single-spaced, with no words leaking
  between columns. Manual tool, not part of `cargo test`.

## Process pages into a corrected PDF

```sh
scand process --out FILE.pdf [--reader SPEC]... [--workers N] [--dpi N] \
    [--expected FILE.json] [--dump-readings DIR] [--reader-timeout SECS] \
    [--allow-remote-readers] [--show-text] [--strict] \
    [--tiebreak SPEC]... [--tiebreak-context document|paragraph|none] PAGE.jpg...
```

Runs the whole OCR pipeline on scanner JPEGs and writes one searchable PDF
(macOS only: it uses Apple Vision). Per page, Vision reads the words, the
layout step orders them into blocks, each `--reader` transcribes the page or
its blocks blind (see scope below), and `correct` merges the readings into
Vision's words: a word is replaced only where two readers agree and the new text
is similar to Vision's (normalised edit distance of at most 0.5); a
disagreement, or an agreement on a dissimilar text, is a dispute and keeps
Vision's word unless a `--tiebreak` tier settles it (see below); a word with an
ASCII digit needs two agreeing readers. With no `--reader` the text layer is
Vision's own, in block order. A per-page summary goes to stderr: words,
replaced, disputed, held (by the digit rule, or as dissimilar), discarded
readings and why, the crops cut, and per reader the scope, calls made, calls
failed, readings the guardrail dropped, and wall time. Details are in the module
docs of `src/pipeline.rs`.

The guardrail drops a reading only if it differs from Vision's words in more
than 30 % of them **and** in more than 2 words, so one good fix in a short
heading survives. Lines that are stacked in one row (each overlapping the one
before by more than half of the narrower line) are read top first, whatever
their left edges.

### Tiebreaking disputes

`--tiebreak SPEC` (repeatable, in order) names a larger model that settles the
words the readers disputed. `SPEC` has the reader grammar below without a scope
prefix, and the same loopback rule (`--allow-remote-readers` opens a host other
than this machine). With no `--tiebreak`, nothing is tiebroken and nothing
extra leaves the machine. Per tier, over the disputes no earlier tier settled:

- **Candidates.** Vision's text, then every distinct text that a reader read in
  that place, including a replacement the correction step held back (dissimilar,
  or by the digit rule). "Nothing is printed here" is a candidate only if at
  least two readers read nothing there; choosing it removes the word from the
  text layer. The tiebreaker may pick only among the candidates, or say "?"
  (cannot tell); anything else is invalid and leaves the dispute open.
- **Requests.** The disputes of the document are asked in requests of at most
  40 disputes and 40 pictures, at most 16 MiB of encoded pictures and at most
  256 KiB of text. The fixed instructions are the *system* part of the request
  (the Claude CLI's `--system-prompt`; an OpenAI `system` message). The *user*
  part is data: the context text between `<document-text>` or
  `<paragraph-text>` tags, then, per dispute, its number, its picture's number
  and its lettered candidates. In the context text every disputed word is
  replaced by a numbered gap such as `[[7]]`: a word that was ever disputed is
  a gap in the text of every tier, asked or not and settled or not, so no
  candidate is ever shown in place of a gap and a later tier cannot see an
  earlier tier's answer. `--tiebreak-context` sets the text: `document` (the
  default), `paragraph` (only the layout block that holds each dispute) or
  `none` (no text). A request whose text would pass 256 KiB falls back from
  `document` to `paragraph` to `none` for that request only (counted in the
  summary, and the request line says so); if even the `none` text does not fit,
  its disputes are not asked.
- **Digit masking.** At the `document` and `paragraph` levels every ASCII
  digit in the context text is replaced by `#` (`12/31/2025` is `##/##/####`,
  `B-1` is `B-#`), and the instructions say so. The candidates and the
  pictures are not masked.
- **Digit rule.** A dispute whose Vision text or any candidate holds an ASCII
  digit is asked in its own request with no context text at all, at every
  context level, so that meaning cannot decide a digit.
- **Pictures.** The word's whole printed line: the union of the line's word
  boxes, padded by a quarter of the page's median line height. Horizontal
  padding is clamped to the page; vertical padding stops midway in the gap to
  any other line that overlaps the picture's columns, and is zero where lines
  touch or overlap. Cut from the original JPEG as a lossless grayscale PNG and
  enlarged by the smallest whole factor (at most 4) that makes the text 48 px
  high, lowered (to 1) until no side passes 4000 px. The word in question is
  marked by a solid black bar in a white band that is *added* under the
  picture (24 px high; no scanned pixel is drawn over), as wide as the word;
  the instructions say "the word in question is the one above the black bar".
  A dispute is not asked, and is counted with its reason, if its word's box is
  degenerate or mostly outside its line or the page, if another line's box
  reaches into the picture by more than a tenth of the median line height, if
  the picture is over 4000 px on a side even at 1x, or if one picture alone is
  over 16 MiB. Pictures are cut for one batch of requests at a time and
  dropped when the request returns.
- **Answer.** One JSON object that maps each dispute number to a candidate
  letter or `"?"`. One surrounding code fence is tolerated; anything else is
  invalid and leaves every dispute of that request open for the next tier. A
  failed or timed-out request never fails the document: its disputes go to the
  next tier, and a dispute no tier settles keeps Vision's word.
- **Applying.** A dispute settled on another candidate changes the word's text,
  one settled on "nothing" removes the word; word positions stay Vision's. The
  summary lists, per page and tier, the disputes sent, settled to Vision's word,
  settled to another candidate, removed, cannot-tell, invalid and failed, the
  request count and the wall time. Words removed on purpose are not counted as
  missing from the text layer.

A `claude:` tier runs the Claude Code CLI with the images in one stream-json
user message; an `openai:` or `lmstudio:` tier sends the images as several
`image_url` parts. Both keep the reader timeout, size caps and cleanup, and
the timeout also covers building the request.

What a tier receives. At every context level the tiebreaker receives the
candidate readings and an image of each disputed word's line. `--tiebreak-context`
only sets the surrounding text: `document` sends the text of the whole document
(disputed words as gaps, digits as `#`), `paragraph` the text of the blocks that
hold the disputes, and `none` omits only the surrounding text. The images of the
lines still show the neighbouring words of those lines. To keep everything on
this Mac use a local tier or no `--tiebreak`.

Page text is untrusted: a scan could contain words that look like
instructions. The fixed instructions are therefore the system part, the page
text is a delimited data section in the user part, the characters `<`, `>`,
`[` and `]` of the page are written as `&lt;`, `&gt;`, `&#91;` and `&#93;`
so that page text can neither close the data section nor forge a gap, and an
answer may only pick one of the dispute's own candidates. This reduces the risk
that a page steers the model; it does not remove it.

### Privacy

The scans are private mail, so the program's own messages hold none of their
text. The summaries and error messages hold counts, word and block indices,
reader names, timings, HTTP status codes and classified error kinds, and not
the words that were replaced or disputed, a reader's error body, or a CLI
diagnostic. The tiebreak lines are counts, sizes, context levels and timings
too. `--show-text` adds the words (replaced and disputed words, each
tiebreak dispute with its candidates and outcome, raw reader diagnostics, the
word and line of a Vision error) for debugging. Raw readings are held in memory
only with `--dump-readings`.

### What is written, and where

Nothing is replaced, ever. Before any OCR or upload the command reads every
page image and checks it (a JPEG without its end-of-image marker is a cut-off
transfer and is refused; `--dpi` must be 50 to 2400), resolves `--out`,
`--expected`, `--dump-readings` and the inputs to real files and refuses any
two that are the same file (by relative path, `..`, symlink or hard link),
refuses an `--out` or `--expected` that exists, and proves that each destination
directory is writable.

- The PDF and the `--expected` JSON are first written to a new, uniquely named,
  owner-only (mode 0600) file in the destination directory, `.NAME.PID-...part`,
  which is removed on every failure path and never touches a file the run did
  not create.
- The JSON is published first and the PDF last: publishing the PDF is the point
  of success, and a failed run leaves neither. Publishing is an atomic rename
  that fails if the name exists (`renamex_np` with `RENAME_EXCL`; a hard link
  where the volume cannot do that). The library function
  `scand::publish::Staging::publish_numbered` tries `NAME (2).pdf`,
  `NAME (3).pdf` for a caller (the daemon) that must not fail on a name clash;
  the command does not use it.
- `--dump-readings DIR` needs a directory that does not exist or is empty, and
  makes it owner-only (0700). Each reading is an owner-only file
  `page-N-rK-READER.txt` (a block reading `page-N-rK-READER-block-B.txt`), where
  `N` is the page and `K` the reader's position, so two readers whose names
  differ only in characters that a file name cannot hold do not collide.
- Words that Vision found and the PDF's text layer lacks (a line with no usable
  geometry, a word with no width) are counted per page and reported, and the
  PDF is still published. `--strict` makes any such word an error: nothing is
  published and the exit status is 1.

Exit status: 0 on success, 1 on a failed run, 2 on a usage error.

Readers (`SPEC`):

- `claude:<model>` (for example `claude:haiku`): one Claude Code CLI process per
  call, in the stripped-down setup from DESIGN.md. The program is `claude`, or
  `$SCAND_CLAUDE_BIN`. The process runs in its own process group; on a
  timeout, a failure or an early return the whole group is killed and the child
  reaped, so no grandchild survives. Its output is capped at 32 MiB a line and
  64 MiB a call, and its stderr is drained to the end, keeping the last 4 KiB.
- `lmstudio:<model>`: an OpenAI-compatible server at `http://127.0.0.1:1234/v1`.
- `openai:<base-url>#<model>`: the same at another plain-HTTP base URL. The
  spec is split at the first `#`, so a model id may hold more of them. The URL
  must be `http://HOST[:PORT][/PATH]` with a host name, IPv4 or bracketed IPv6
  address, a port from 1 to 65535, and no user name, password, query, fragment,
  percent escape or `.`/`..` segment; the path is extended by segments
  (`/chat/completions`), never by string joining. Redirects are never followed.
  A host other than this machine (`localhost`, `127.0.0.0/8`, `::1`) is refused
  unless `--allow-remote-readers` is given, because the page image goes to it.
- The same reader may not be listed twice, however it is spelled:
  `lmstudio:X`, `openai:http://127.0.0.1:1234/v1#X` and
  `openai:http://localhost:1234/v1/#X` are one reader, and one reader's answer
  would otherwise count as two agreeing votes. The scope prefix is not part of
  the identity.
- An OpenAI-compatible reply is accepted only if its `finish_reason` is `stop`
  (or absent), its content is a string or an array of text parts, it is valid
  UTF-8, and it is under 16 MiB. An error status is reported before its body is
  read, and only a 500-byte excerpt of the body is kept.

A reading is cleaned before alignment, removing only markup that the OCR models
emit and nothing that could be printed: Markdown images, the HTML tags `img`,
`table`, `thead`, `tbody`, `tr`, `td`, `th`, `br`, `p`, `div`, `span`, `b`, `i`,
`u`, `sup`, `sub` (a table keeps one row to a line), code fence lines, and
paired `**bold**` / `__bold__` wrappers. `<account number>`, a leading `#`,
`-`, `*` or `+`, single `*` and `_`, and `***-**-1234` stay. The cleaning is
idempotent and linear in the reading, and a reading over 1 MiB is a failed
call. A reading that is too large for the aligner (16 million table cells) is
dropped alone, with a reason in the summary.

Scope: a reader reads either whole pages (`page`) or one cropped image per
layout block (`block`). A model id that contains `paddleocr` reads blocks (the
model is documented for one region per call); every other model reads pages.
A prefix overrides the default: `block=lmstudio:ovisocr2-mlx`,
`page=lmstudio:paddleocr-vl-1.8`; the prefix is not part of the reader's label.
Prompts: `paddleocr` gets `OCR:`; `ovisocr` gets the prompt documented at
<https://huggingface.co/ATH-MaaS/OvisOCR2>, verbatim; any other model gets the
transcription instruction in `src/reader.rs`.

Block crops are the block's bounds padded by half the page's median line height
and clamped to the page, cut from the original JPEG at full resolution and sent
as lossless PNG. Each page is decoded once (ImageIO), and every block of it is
cut from that one decode. A block with no words is not cut or read. A block that
cannot be cut, or a failed block call, costs only that block's reading.

Each call has a timeout, 120 s unless `--reader-timeout SECS` (5 to 1800) says
otherwise; it covers a whole `claude` call and a whole HTTP request, both
backends. `--workers` (default 8) bounds reader calls in flight, page and block
calls together. `--dpi` (default 300) is the scan resolution. `--expected` also
writes the JSON for `tools/pdf-text-check.swift`. The page image or a crop of it
goes to each configured reader, and the tiebreak request (above: candidates,
pictures of the disputed lines and, by level, masked text) to each
`--tiebreak` tier, and nowhere else.

## Scan one job from the feeder

```sh
scand scan HOST [--port 1865] [--dpi 300] [--out-dir DIR] [--spool-dir DIR] \
    [--name NAME] [--record FILE] [--keep-spool] [--on-failure publish-partial|keep-spool] \
    [--blank-check ocr|pixels] [--blank-threshold X] \
    [--reader SPEC]... [--workers N] [--reader-timeout SECS] [--allow-remote-readers] \
    [--show-text] [--strict] [--tiebreak SPEC]... [--tiebreak-context document|paragraph|none]
```

Opens one ESC/I-2 session (the scanner's network scan protocol) with the
scanner at `HOST`, scans every sheet in the feeder in duplex, in colour, as
JPEG at `--dpi` (200, 300 or 600), and turns the pages into one searchable
PDF in `--out-dir` (default `~/Desktop`). The scanner is released at the end
on every path, success or failure. An empty feeder is a distinct exit status
and nothing is scanned.

**Spool.** Every side is written to disk before any OCR, in a new owner-only
directory `SPOOL-ROOT/<job-id>` (default root
`~/Library/Application Support/scand/spool`, or `--spool-dir`): `side-NNNN.jpg`
per complete side (written as `side-NNNN.jpg.part`, checked to be a whole JPEG,
`fsync`ed, then renamed), and `manifest.json` (the scan parameters, the job's
phase `scanning`, `scanned` or `failed`, the failure kind if any, the published
path once there is one, and per side its number, sheet, face, size,
`complete` and `blank`; counts and kinds only, never page text). Memory stays
bounded while scanning: each chunk goes straight to disk. After the scan, as
with `scand process`, the kept sides are held in memory together for OCR and
the PDF writer.

**Blank sides.** A side is a candidate when its grey thumbnail (1400 pixels on
the long side, the outer 3 % margin ignored) has a paper-coloured median and
less than `--blank-threshold` (default 0.0001, at most 0.05) of its pixels
darker than 80 % of that median. With `--blank-check ocr` (the default) Vision
must also find no text on a candidate before it is dropped; with `pixels` the
pixel test alone decides. A failed test or a failed OCR keeps the side. The
count and numbers of dropped sides go to stderr.

**Publishing.** Pages go through the same code as `scand process` and are
published with `Staging::publish_numbered`, so a name that exists becomes
`NAME (2).pdf`, never a replacement. The name is `--name`, or
`Scan YYYY-MM-DD HH.MM.SS` in local time; a partial document gets
` (incomplete)` added. (`src/scan/name.rs` has a marked place for a
model-suggested name; none is built.) The path of the published PDF is the
only line on stdout. The spool is deleted after a successful publish unless
`--keep-spool`; on any failure before a publish it is kept and its path is
printed.

**When a scan ends early** (a jam, a cancel at the scanner, a stall, a lost
connection): with the default `--on-failure publish-partial` the complete
sides scanned so far are published as `... (incomplete).pdf`; with
`--on-failure keep-spool` nothing is published and the spool stays. The
scanner is released either way.

**Exit status.** 0 a complete document was published; 1 the scan was fine but no
document was made (OCR or publish failed, or every side was blank; spool
kept); 2 usage error; 3 feeder empty, nothing scanned; 4 scanner unreachable or
locked by another client, nothing scanned; 5 the scan ended early and an
incomplete PDF was published; 6 the scan ended early and nothing was published.
The library type `scand::scan::JobResult` tells a caller (the trigger) whether
the job finished or failed, whether the scanner is still reachable, and the
feeder state if known.

**Privacy.** Stderr holds counts, side numbers, timings and paths only; page
text appears only with `--show-text`.

### First hardware test

Run this against the real scanner with the local readers you use for `process`
(here, one LM Studio reader), with a scratch output directory so that no
Desktop file is touched, and the spool and transcript kept for inspection:

```sh
mkdir -p ~/scand-test-out
scand scan 192.0.2.220 --record ~/scand-test.transcript --keep-spool \
    --out-dir ~/scand-test-out --reader lmstudio:MODEL
```

Put two or three sheets, including one blank back, in the feeder. Afterwards:

- the exit status is 0 and stdout is the PDF's path;
- stderr says `scanned N sides`, the blank sides dropped, and the spool path;
- open the PDF: page order, no blank backs, text selectable;
- in the spool directory, `manifest.json` has `"phase": "scanned"` and a
  `published` path, and each `side-NNNN.jpg` opens;
- run the same command with the feeder empty: exit status 3, no files.

`--record FILE` writes every byte of the session and **the transcript contains
the page images**: it is as private as the scans themselves. The file is
created new (an existing file is never overwritten) with mode 0600. Delete it,
and the kept spool, when done.

## Run in the background: `scand daemon`

```sh
scand daemon [--config FILE] [--print-config] [--observe-only] [--duration SECS] \
    [--host HOST] [--settle SECS] [--notify | --no-notify] [--pin-file FILE] \
    [--shutdown-wait SECS] [the settings of scand scan: --dpi, --out-dir, --spool-dir,
    --reader, --tiebreak, --tiebreak-context, --workers, --reader-timeout,
    --allow-remote-readers, --keep-spool, --on-failure, --blank-check,
    --blank-threshold, --strict]
```

The daemon is the whole job of "put paper in the scanner and turn it on". It
runs until it gets `SIGTERM` or `SIGINT` (Ctrl-C) and does this:

1. **Finds the scanner** by Bonjour (`_uscan._tcp` for the status service,
   `_scanner._tcp` for the scan service), using a small pure-Rust mDNS browser
   (`mdns-sd`). `--host HOST` skips discovery: the scanner is then present
   while its status answers.
2. **Recovers.** Before it watches anything, it finishes every job left in the
   spool by an earlier run (sides scanned, nothing published): the sides are
   processed and published, marked `(incomplete)` if the scan itself did not
   finish. A job whose `manifest.json` cannot be read is left alone and
   reported by path. A job that another program has open right now is left
   alone.
3. **Watches the feeder** by asking the scanner's eSCL status page
   (`GET /eSCL/ScannerStatus` over HTTPS) every 2 seconds, without taking the
   scanner's lock. Three failed polls in a row (with waits growing to 30
   seconds) mean the scanner went away. It reads `pwg:State` and
   `scan:AdfState`: `ScannerAdfEmpty` and `ScannerAdfLoaded` are known; any
   other value is logged once, as the literal protocol token, and counts as no
   reading.
4. **Runs the state machine** in `src/trigger.rs`: paper that stays in the
   feeder for the settle delay (`--settle`, default 5 seconds) starts one scan
   job (the same job as `scand scan`, on its own thread). One job runs at a
   time. After a job, a document that finished and left the feeder empty waits
   for the next paper; a failed job with paper still in the feeder blocks
   further scans until the feeder is emptied, and the owner is told.
5. **Stops cleanly.** On `SIGTERM` or `SIGINT` it stops polling. A running scan
   is allowed to finish and release the scanner (up to `--shutdown-wait`, 600
   seconds); if it has not been processed yet, its spool stays on disk and the
   next start finishes it. A second signal ends the process at once.

**The certificate.** The scanner's HTTPS certificate is self-signed. The status
client does not check names, dates or a certificate authority. Instead it
*pins* the certificate: the first time a status request gets a good answer, the
SHA-256 hash of the scanner's certificate is saved in `--pin-file` (default
`~/Library/Application Support/scand/escl-pin.json`, mode 0600); afterwards a
different certificate is refused during the handshake, before any request is
sent, and the daemon says so in its log. The handshake signature is still
verified, so a peer must hold the private key of the pinned certificate. The
only request this client sends is `GET /eSCL/ScannerStatus`; it follows no
redirects. This is separate from the readers' HTTP client, which still has no
TLS at all. To trust a replaced scanner certificate, delete the pin file.

### Try it, in order

1. **Look, never scan.** `scand daemon --observe-only --duration 60` runs the
   discovery and the status polling and prints every state-machine step to
   stderr (`ScannerAppeared(Empty)`, `FeederLoaded`, `StartSettleTimer`,
   `SettleExpired`, ...). No job starts and the scanner's scan service is never
   contacted. It does not touch the spool or the output directory; the only file
it can write is the certificate pin file (see above). Put paper in, take it out, switch
   the scanner off and on, and watch the log. (macOS asks once to allow
   finding devices on the local network; see below.)
2. **Run it in the foreground.** `scand daemon --out-dir ~/scand-test-out` with
   paper in the feeder: after the settle delay one scan runs and one PDF
   appears. Ctrl-C stops it.
3. **Install it** (below).

### The config file

`~/Library/Application Support/scand/config.json` (or `--config FILE`, which
must exist) holds the settings so that the background program needs no flags.
Flags override the file; the file overrides the defaults. An unknown key is an
error, and so is a wrong type. `scand daemon --print-config` prints the
effective configuration as JSON and exits (there are no secrets in it; reader
specs name models, never keys).

```json
{
  "readers": ["lmstudio:MODEL"],
  "tiebreaks": [],
  "tiebreak_context": "document",
  "out_dir": "/Users/Shared/Scans",
  "dpi": 300,
  "settle_seconds": 5,
  "notify": false
}
```

The keys are `readers`, `tiebreaks`, `tiebreak_context`, `out_dir`,
`spool_dir`, `dpi`, `settle_seconds`, `notify`, `workers`,
`reader_timeout_seconds`, `allow_remote_readers`, `blank_check`,
`blank_threshold`, `on_failure`, `keep_spool`, `strict`, `host`, `escl_port`,
`esci2_port`, `scanner_name`, `pin_file` and `shutdown_wait_seconds`. Each
key is the flag of the same name (`settle_seconds` is `--settle`,
`reader_timeout_seconds` is `--reader-timeout`, and so on), and the scan
settings mean what they mean for `scand scan`; `host` is `--host` (`null` for
discovery); `escl_port` and
`esci2_port` default to 443 and 1865; `scanner_name` (default `ES-C320W`) is
the Bonjour name to look for.

### Install as a LaunchAgent

```sh
scand install-agent --dry-run      # prints the plist and the commands; writes nothing
scand install-agent                # writes ~/Library/LaunchAgents/com.hughescr.scand.plist
```

The agent runs `<this program> daemon` with `RunAtLoad` and `KeepAlive`, and
sends standard output and error to `~/Library/Logs/scand/scand.log`.
`install-agent` writes the file and prints the `launchctl bootstrap` command
to load it; it never loads it for you, so you decide when it starts. Install a
copy of the binary somewhere stable first (not `target/`): a rebuild would
change the program the agent runs, and macOS ties its permissions to the
program. `scand uninstall-agent` removes the plist and prints the
`launchctl bootout` command; the logs are kept. With `--config FILE`, the
agent is told to read that file.

### Logs

One line per event, each with a local time stamp: the state-machine steps
(state, event, new state, action), poll failures, job counts, recovery
results, and paths. A log line never holds document text. Unknown `AdfState`
values are logged as the scanner sent them (a protocol token, not a page). In
the foreground the lines go to stderr; under launchd they land in
`~/Library/Logs/scand/scand.log`. Nothing rotates the file yet.

### macOS permissions

The first time the daemon runs, macOS asks (the exact wording varies by
version):

- **Local Network**: "scand would like to find and connect to devices on your
  local network". Allow it: the Bonjour search, the status poll and the scan
  connection all need it. Without it the daemon sees no scanner and its status
  polls fail. If it has been refused, turn it on in System Settings, Privacy &
  Security, Local Network.
- **Desktop folder**: "scand would like to access files in your Desktop
  folder". The daemon checks that it can write the output directory when it
  starts (it creates and removes a hidden file), so the question comes at
  start-up, not after the first scan.
- **Notifications** (only with `--notify`): a notice is posted with
  `osascript`, so it appears as coming from the Script Editor and may need
  allowing there. The text is fixed (what happened, and the document's file
  name; never its words). The design notes that real notifications may need
  an app bundle later; none is built, and the log line is always written.

These grants attach to the program's code signature, so a binary that is
rebuilt unsigned or with a different identity may be asked again.

## Development gate

All five must pass before a change is done:

```sh
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
```

The Apple Vision tests skip themselves inside the Claude command sandbox and
print `SKIPPED:` lines; run `cargo test` outside it and expect none.
