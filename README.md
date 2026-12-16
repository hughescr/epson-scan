# scand

Put a document in the feeder of an Epson ES-C320W scanner, and a named,
searchable PDF appears on your Desktop. `scand` is a background program for
macOS that notices the loaded feeder, scans both faces of every sheet over the
local network, cleans each page (placement, show-through, blank sides), reads
it with Apple Vision, checks that reading with two local OCR models
(PaddleOCR-VL and OvisOCR2, which a fresh install configures) and names the
file with the language model that macOS runs locally. Everything runs on the
Mac: no page, text or name goes to a cloud service unless you choose a hosted
model. [How it works](#how-it-works) follows one document through.

`scand` talks to the scanner over ESC/I-2. How it is built, with the measured
scanner facts, is in [DESIGN.md](DESIGN.md); licences and credits are at the
end of this file ([Credits and licences](#credits-and-licences)).

To install it as an app (`/Applications/Scand.app`) whose scanner monitor
starts at login, or to update it after `git pull`, run `./install.sh` in the
checkout; to uninstall, delete Scand from the Applications folder ([Install,
update, uninstall](#install-update-uninstall)). What to expect, with measured
memory, is in [Compatibility and what to
expect](#compatibility-and-what-to-expect).

## How it works

```mermaid
flowchart TD
    scanner["Scanner on, pages in the feeder"] --> daemon["The waiting service notices and starts the scan"]
    daemon --> scan["Both faces of every sheet arrive as JPEGs"]
    scan --> plan["Plan each sheet on its exact paper size"]
    plan --> clean["Find fold creases, register the faces, remove show-through"]
    clean --> render["Render the cleaned page through the placement"]
    render --> blank["Judge each sheet for blank sides"]
    blank -->|blank| dropped["Blank sides are dropped"]
    blank -->|content| vision["Apple Vision reads each kept page: orientation and word positions"]
    vision --> bleed["Remove words still read from leftover show-through"]
    bleed --> engines["engine:paddle reads block crops, engine:ovis reads the whole page"]
    engines --> vote["A word changes only where both engines agree on the same different text"]
    vote --> missed["Add words Vision missed"]
    missed --> pdf["Build the PDF: cleaned page picture and invisible text layer"]
    pdf --> name["Name the file"]
    name --> save["Save it atomically to the Desktop"]
    save --> unload["The worker exits after 60 s idle and frees the models"]
```

1. **Wait.** The service idles as one small process (about 13 MB). It follows
   the scanner's Bonjour announcement and asks it one thing, whether paper is
   in the feeder. When the scanner is on and a stack is inserted, it starts
   the scan itself. The job runs in a worker process, which loads Apple
   Vision's model and the two OCR engines while the first sheet is being
   scanned.
2. **Scan.** Both faces of each sheet come back as JPEGs of the scanner's
   whole frame, with the scanner's own deskew and crop switched off. Every
   side is kept in a spool on disk until the PDF is saved.
3. **Place and clean.** For each sheet `scand` plans where the paper lies on
   the frame (one angle and one uniform scale of at most 1, onto the exact
   paper size, Letter by default). It finds fold creases, registers the two
   faces against each other and removes the other face's print showing
   through the paper, in the scanner's frame and before any rotation
   ([Show-through removed](#show-through-removed---bleed-through-remove)). The
   cleaned frame is then rendered through the placement. This is the page
   every later step reads.
4. **Drop blank sides.** The two faces of a sheet are judged together on the
   cleaned pages, with the scanner's backing, its edge and the shading of
   creases subtracted. A side is kept if a coherent stroke, a coloured mark or
   more than a few dark pixels is left, or if Vision reads any word on it that
   is not the other face showing through. Only blank sides are dropped; a side
   that cannot be judged is kept.
5. **Read.** Apple Vision reads each kept page, finds which way up it is
   (pages are turned upright) and positions every word. A word-level rule then
   removes any word that is still read from leftover show-through.
6. **Check.** Two local engines read the page too
   ([Local engine readers](#local-engine-readers-enginepaddle-engineovis)).
   `engine:paddle` reads block crops, independently of Vision's text;
   `engine:ovis` reads the whole page and is given Vision's text only as a
   drafting hint for speculative decoding, which does not change its output.
   A word of Vision's is replaced only where both engines agree on the same
   different text; otherwise Vision's word stays, and where the readers
   disagree with it the word is recorded as disputed. Positions always come from
   Vision. A second Vision pass over ink that no word covers then adds the
   words it can confirm ([Words Vision
   missed](#words-vision-missed-on-by-default---no-recover-missed)). A
   language model can settle disputes too ([Tiebreaking
   disputes](#tiebreaking-disputes)), but none is configured by default.
7. **Build the PDF.** The visible picture of each page is the cleaned, placed,
   upright page. By default it is layered: a low-resolution background, any
   picture regions at full resolution, and the ink as one-bit masks in its own
   colours, with the text layer on top, invisible and positioned by Vision's
   word boxes ([Page pictures](#page-pictures---pdf-images)). Two guards
   protect each page. A size guard keeps a layered or re-encoded picture only
   where it is smaller than the cleaned page's own JPEG (itself no larger than
   the scanner's). A fidelity guard draws the page back from what goes into
   the PDF and compares it with the cleaned page; a layered page that fails is
   stored as one re-encoded picture, and one that still fails as the cleaned
   page's JPEG.
8. **Name and save.** Apple's on-device model names the file from the first
   page ([Document names](#document-names-from-a-model---name-model)). The PDF
   is written under a hidden name and renamed into place in one step, so a
   file appears whole or not at all; a notice appears only on failure.
9. **Unload.** The worker, with Vision's model and both engine servers, exits
   `idle_unload_seconds` (60 by default) after the last job.

### What is unusual about it

- **Hands-off scanning.** Turn the scanner on and insert pages; there is
  nothing else to press.
- **Show-through is removed from the pixels,** not only from the text: the
  readers and the PDF's picture use the cleaned page.
- **Blank sides of duplex sheets are found and dropped,** with creases and the
  scanner's backing accounted for.
- **Three readers check the text:** Vision, `engine:paddle` and `engine:ovis`
  vote on every word.
- **Small PDFs.** The default PDF of a real 20-side set at 300 dpi is 6.29 MB,
  about 314 KB per page.
- **Light while waiting.** About 13 MB of memory with no scan running; the
  models are loaded only during jobs.

## Compatibility and what to expect

The memory figures below were measured on one Mac with an Apple M3 Max.

### What is expected to work

An Apple silicon Mac and an Epson ES-C320W on the same local network. `scand`
finds the scanner by its Bonjour (mDNS) announcement, not by a fixed address,
so a changed address needs no change here. The network must pass mDNS
between the Mac and the scanner (see [Run in the background: `scand
daemon`](#run-in-the-background-scand-daemon)).

macOS: the app declares macOS 14 as its minimum. The author runs it on macOS
27; other versions are untested. The menu bar item bounces on macOS 15 and
later and is a still icon on macOS 14 or with Reduce Motion ([The menu bar
item](#the-menu-bar-item)). The naming helper is built for macOS 26.4 and
later and needs Apple Intelligence; without it documents get the default
name ([Document names from a model](#document-names-from-a-model---name-model)).

macOS asks for access to the local network (to find the scanner and talk to
it) and to the Desktop folder (where the PDFs are saved), and tells you that
Scand can run in the background ([macOS permissions](#macos-permissions)).

The scanner offers 200, 300 and 600 dpi from the feeder. The default is 300
(the `dpi` key, [The config file](#the-config-file)).

Untested:

- Other Epson scanners that speak the same ESC/I-2 network protocol. The
  scanner is chosen by name: the key `scanner_name` (default `ES-C320W`)
  must be part of the Bonjour instance name, in any letter case.
- Intel Macs. The build does not refuse an Intel target, but the two local
  reading engines are Metal programs written for Apple silicon.
- A USB connection. It is not supported: `scand` talks to the scanner over
  the network only.

### It takes over the scanner

While the service runs, it starts a scan as soon as the scanner reports
paper in the feeder (after the `settle_seconds` delay, 2 s by default), before
any other scanning app (Image Capture, Epson's software) gets the chance. To
use another app, stop the service first:
`launchctl kill TERM gui/$(id -u)/com.rungie.scand`. A scan in progress is
given up to `shutdown_wait_seconds` (default 600) to finish; its pages not yet
processed are processed at the next start. A service stopped this way stays
stopped (macOS restarts one that crashed, not one that was stopped) until you
open Scand from the Applications folder or log in again. Quitting the Scand
window does not stop it, and `scand` has no pause command of its own (the same
stop and start are in [The config file](#the-config-file)).

To uninstall, delete Scand from the Applications folder, or run `scand
uninstall` ([Install, update, uninstall](#install-update-uninstall)).

### Memory

- Idle, waiting for paper: one small process, about 13 MB. No model is
  loaded.
- During a job the models are loaded: Apple Vision in the job worker, and the
  two engine servers when `"readers": ["engine:paddle", "engine:ovis"]` (which
  a fresh install writes to the configuration). The whole-page engine,
  `ovis-serve`, peaks at 5.6 to 5.9 GB. The job worker also holds each sheet
  it is placing on its page, judging for blank sides and cleaning of
  show-through, at most 4 sheets at a time: the code budgets about 140 MB for
  each sheet at 300 dpi (Letter), and about 560 MB more while its blank
  decision and show-through removal run.
- After the job the models leave memory: with no job for `idle_unload_seconds`
  (default 60) the job worker and the engine servers exit, and the footprint
  returns to idle ([Models are loaded only while
  needed](#run-in-the-background-scand-daemon)).

### Time

A job's time goes to feeding, placing each sheet on its page, the blank check
and show-through removal (the removal takes about 0.7 to 0.8 s a sheet at 300
dpi, on all cores), reading, naming and writing the PDF. The log has a
`timings:` line for each stage ([Process pages into a corrected
PDF](#process-pages-into-a-corrected-pdf)); the feeding line says whether the
scanner or `scand` limits the feeding.

### Wi-Fi

The scanner supports 2.4 GHz and 5 GHz, not 6 GHz. During Wi-Fi setup it
lists each access point radio separately and binds to the one you choose, not
to the network name, so it stays on that radio and band and does not roam.

## Probe

`scand probe <host> [--record <file>]` connects to `<host>:1865`, runs `INFO`,
`CAPA` and `STAT` (read-only; it never sends `PARA` or `TRDT`, so it cannot
feed paper), prints every token, and exits non-zero on error. `--record` also
writes a byte transcript of the session (format in `src/esci2/transcript.rs`)
for the fake-scanner tests; it never overwrites an existing file.

## PDF writer

`scand::pdf::PdfWriter` streams a multi-page PDF to any `io::Write`, one
call per scanned side. The page's picture is written by one of four methods:

- `add_page` embeds a JPEG as it is (`DCTDecode`);
- `add_placed_page` does the same for a scanner JPEG whose sheet `scand` placed
  on its page, drawing it through the placement's map and clipping it to the
  page;
- `add_picture_page` writes one re-encoded picture (JPEG or JPEG 2000,
  `JPXDecode`);
- `add_layered_page` draws a layered page: a background, picture regions, and
  the ink, one flat colour per ink through a 1-bit CCITT Group 4 stencil (the
  default, and every black-and-white page) or through a soft mask, `/SMask`
  (`--pdf-edges soft` or `soft2`).

Which one a page gets is decided by `--pdf-images` (see [Page pictures
(`--pdf-images`)](#page-pictures---pdf-images)). The OCR text becomes
invisible text (render mode 3) in an embedded glyphless font, so search and
selection work in any language. Module docs are in `src/pdf.rs`, the font in
`src/pdf/font.rs`, the page pictures in `src/pageimage.rs`.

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
  PDF from a JPEG and word boxes (`{"lines":[{"words":[{"text","x","y","w","h"}]}]}`,
  boxes in image pixels from the top left; Vision's fragments of one printed
  row are merged into one line unless `MERGE_ROWS=0`). It also writes
  `OUT.pdf.expected.json`; `FIT_REPORT=1` prints each line's fitted baseline.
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
    [--orientation auto|off|0|90|180|270] [--allow-damaged-vision] \
    [--recover-missed | --no-recover-missed] [--vision-timeout SECS] \
    [--duplex] [--bleed-through remove|keep] \
    [--page-geometry mac|none] [--paper-size letter|legal|a4] \
    [--pdf-images layered|recompressed|original] [--pdf-edges sharp|soft|soft2] \
    [--tiebreak SPEC]... [--tiebreak-context document|paragraph|none] \
    [--tiebreak-omissions] [--engine-dir DIR] [--paddle-max-dpi N] \
    [--ovis-max-pixels N] [--paddle-min-pixels N] [--paddle-strip-lines N] \
    [--paddle-request-items N] [--ovis-glyph-px N] [--ovis-compact] \
    [--ovis-spec | --no-ovis-spec] PAGE.jpg...
```

`scand process` runs the whole OCR pipeline on scanner JPEGs and writes one
searchable PDF (macOS only: it uses Apple Vision). The engine options
(`--engine-dir` and the `--paddle-*` and `--ovis-*` flags) are described under
[Local engine readers](#local-engine-readers-enginepaddle-engineovis), the
`SPEC` grammar under Readers (`SPEC`) below. Defaults:

| Option | Default |
| --- | --- |
| `--workers N` | 8 (1 to 64): reader calls in flight at once |
| `--dpi N` | 300 (50 to 2400): the resolution of the images |
| `--reader-timeout SECS` | 120 (5 to 1800) |
| `--vision-timeout SECS` | 120 (10 to 3600), plus 5 s per megapixel |
| `--orientation` | `auto` |
| `--recover-missed` | on |
| `--duplex` | off |
| `--bleed-through` | `remove` |
| `--page-geometry` | `none` |
| `--paper-size` | `letter` |
| `--pdf-images` | `layered` |
| `--pdf-edges` | `sharp` |
| `--tiebreak` | none (nothing is tiebroken) |
| `--tiebreak-context` | `document` |
| `--tiebreak-omissions` | off |

`--expected FILE.json` also writes the JSON that `tools/pdf-text-check.swift`
takes. `--dump-readings DIR` writes each reader's raw text to its own file in
a new or empty directory. `--show-text` puts recognised text into the
summaries and error messages (by default they hold counts, indices and names
only). `--strict` refuses to publish a PDF whose text layer lacks any of
Vision's words (by default such words are reported and the PDF is published).
`--allow-damaged-vision` reads with a Vision model that failed its self-check,
with a warning. A run never replaces a file: `--out` and `--expected` must not
exist.

**What a run does**, in order:

1. With `--page-geometry mac`, each sheet is placed on an exact `--paper-size`
   page (one `page geometry:` line per sheet). `mac` says the images are the
   scanner's whole frames (taken with its deskew and crop off, as `scand scan`
   takes them by default); with `--duplex` a front and the back after it are
   straightened and placed together. `none` (the default here, since the
   images may be pages already) reads the images as they are.
2. With `--duplex` and `--bleed-through remove`, the other face's show-through
   is removed from the pixels of each face ([Show-through
   removed](#show-through-removed---bleed-through-remove)).
3. Vision reads the words, and each page is brought upright (Page
   orientation, below).
4. With `--duplex` and `--bleed-through remove`, words Vision still reads from
   leftover show-through are dropped ([Bleed-through of the other
   side](#bleed-through-of-the-other-side---duplex---bleed-through)).
5. The layout step orders the words into blocks.
6. Each `--reader` transcribes the pages or their blocks (see below), and
   `correct` merges the readings into Vision's words.
7. Each `--tiebreak` tier settles the disputes the readers left
   ([Tiebreaking disputes](#tiebreaking-disputes)).
8. The missed-words stage adds words Vision left out ([Words Vision
   missed](#words-vision-missed-on-by-default---no-recover-missed)).
9. The PDF is written. With no `--reader` its text layer is Vision's own, in
   block order.

**Readers.** A reader's scope says what one call reads: `page` (the whole page)
or `block` (one lossless crop per layout block). The default follows the
model: a model with `paddleocr` in its id reads blocks, any other reads pages;
a `page=` or `block=` prefix on the spec overrides it. No reader sees another
reader's text. `engine:paddle` never sees Vision's text. `engine:ovis` is sent
each page's Vision text only as a hint that lets it decode faster
(`--ovis-spec`, the default; `--no-ovis-spec` decodes plain): its text is the
same as without the hint. A page reader normally reads while Vision works; a
page that Vision then turns upright is read again as shown, and the first
reading is dropped. A page reader is not asked about a page on which Vision
found no words, when the page is sent only after Vision answers (a side whose
other side is checked for bleed-through, a turned or tagged page, a reader of
reshaped pages): its reading could only confirm or dispute words the page does
not have. The reader's summary line says `not asked: Vision found no words to
confirm or dispute`, which is no failure. Details are in the module docs of
`src/pipeline.rs`.

**Correction.** A word of Vision's is replaced only where at least two readers
agree on the same different text, no reader agrees with Vision's word, and the
new text is similar to Vision's (normalised edit distance of at most 0.5).
Every other difference is a *dispute* and keeps Vision's word unless a
`--tiebreak` tier settles it: one reader differs, readers differ from each
other, or the agreed text is dissimilar. Texts are compared trimmed,
case-sensitive and by exact Unicode character, with no normalization. Further
rules:

- *Count rule.* A word where two of the texts (Vision's and the readers') differ
  only in how many times a character repeats (`***-**-5336` and
  `***-***-5336`, `1000` and `10000`, `Helo` and `Hello`: equal once every run
  of one character is collapsed to one) is never replaced, however many
  readers agree: readers miscount such runs, and two can agree on the same
  wrong count. It is a *count dispute*, labelled `(count)` in the summary. A
  repeated group (`*-*-*`) is not a run, and a run spread over several words
  (`. . .`) is aligned word by word as any text is. A count slip together with
  any other difference (a different dash, a case, punctuation) is an ordinary
  difference.
- *Fill runs.* A reader's word that differs from Vision's only in a fill run
  (three or more dots, underscores, dashes, rules, `=` or `~`, of one family on
  both sides, with identical text around it) counts as the same word:
  `Total.....100` against `Total...100`, `Name:____` against
  `Name:__________`. Vision's text is kept and nothing is rewritten or deleted
  because of fill. `wait...` against `wait`, dots against underscores,
  `A---B` against `A----B` (dashes between letters or digits are a separator)
  and masks (`••••1234`) are not fill.
- *Guardrail.* A reading is dropped only if it differs from Vision's words in
  more than 30 % of them and in more than 2 words, so one good fix in a short
  heading survives. A reading that fails only because it takes Vision's lines
  in another order (a table read row by row where Vision has a block per
  column) is tried once more in its own order; if it passes it is kept
  *re-ordered*, reported as such, and may only confirm Vision's words or raise
  disputes. Its text can reach the PDF only if the tiebreaker, looking at the
  image, picks it, so re-ordered readings can cause extra tiebreaker requests
  (word crops sent to the configured hosted tier).
- *Moved texts and insertions.* A reader's text does not count toward the two
  readers a replacement needs, though it still disputes, when it is another
  Vision word's text read in that word's place (a table read in another cell
  order: *moved*) or when the reader has a word that matches no Vision word
  right beside it (a reader that splits `$1,000` into `$1, 0000` can slip a
  count across the split: *beside an insertion*). A fix whose text the reader
  also reads in its own place still replaces.

DESIGN.md (Local readers and correction) has the full rules and their limits.

**Summary and timings.** A per-page summary goes to stderr: words, lines and
blocks; replaced; disputed (and how many on a count); held (by the digit rule,
or as dissimilar); discarded readings and why; readings kept re-ordered; the
crops cut; and the `orientation:`, `bleed-through:`, tiebreak and `missed
words:` lines, and per reader the scope, calls made and failed, readings
dropped by the guardrail or kept re-ordered, and wall time. Stage timings go to
stderr too (and to the daemon's log), numbers and reader labels only: one
`engine request:` line per engine request (items sent and the server's own
phase timings), then

```
timings: vision pass 1 S s; bleed-through S s; layout+crop+encode S s; correction S s
timings: lane wait after the cutting: READER S s (N items in C lane calls, busy S s); ...
timings: missed words: planning S s (S s of it on N pages beside the readers); waited S s for it after the readers; witness S s; finish S s
timings: PDF write S s
```

with page geometry `mac` `timings: page geometry S s`, and with `scand scan`
and the daemon `timings: blank check S s` and `timings: naming S s`, and,
right after `scanned N sides`, one line on the feeding:

```
timings: feeding S s: M MB in N data polls (R MB/s over receive time), reply wait S s (max S s), receive S s, storing S s (max S s), idle S s and reply wait S s in N empty polls; sides M/M/M MB, S/S/S s (min/median/max)
```

The feeding line says whether the scanner or `scand` limits the feeding. The
feeding time runs from the first `IMG ` request to the end of the polling loop.
Reply wait is the time from sending an `IMG ` request to reading its reply
head, summed over the polls that brought data (the second `reply wait` is that
of the empty polls). Receive is the data read of those polls, less the time the
spool took inside it; the rate is the image bytes over it. Storing is the time
inside every spool call. Idle is the time in the sleeps after polls with no
data (`--scanner-idle-poll-ms`, none by default). The sides are the spread of
each side's size and of its time from its first data block to its page end. The
lane wait is how long the run waited for each reader after the last crop was
cut; a lane call is one batch call of the reader, which an engine may send as
more than one request. `bleed-through` is left out when the step is off, and
the missed-words line when the stage is.

**Page orientation.** Each page is brought upright, when its text says
clearly which way is up, before layout. A JPEG's EXIF orientation tag (all
eight values, mirrored ones included) is applied first. Then the direction of
the text Vision found decides whether the page is turned 90°, 180° or 270°:
each line's corners give the direction its text runs, and the direction that
holds the most of the page's characters wins. With `--orientation auto` (the
default) a page is turned only when at least 20 characters run in that
direction and they are at least 80 % of the page's characters (the
confidence), and only if the turned page then reads upright; otherwise it is
left as scanned, because a wrong turn is worse than none. A page with fewer
than 20 characters in all is read once more upside down, which finds pages
whose upside-down text Vision does not read. A turned page is read a second
time, upright, and layout, crops, masks, the readers, the tiebreaker's
pictures and the PDF all use the page as Vision read it last: the PDF page is
shown upright and its text layer lies on the printed words.
`--orientation off` leaves pages as scanned (the EXIF tag is still applied),
and `--orientation 90|180|270` turns every page that much clockwise, for
testing (`0` is the same as `off`, but still reports what detection found).
Each page's summary has an `orientation:` line (`turned 90° clockwise;
detected 90° turn, confidence 1.00, 983 characters`, or why the page was
left as scanned), and one line before the pages counts the pages upright,
turned and left as scanned. Limits: mirrored pages are handled only through
the EXIF tag, and a page whose text runs two ways without an 80 % majority (a
turned table beside upright text) is left as scanned. Measurements are in
`DESIGN.md` (Page orientation).

### Tiebreaking disputes

`--tiebreak SPEC` (repeatable, in order; config `tiebreaks`) names a larger
model that settles the words the readers disputed, after every page is read
and before the PDF is written. `SPEC` is a `claude:`, `openai:` or `lmstudio:`
reader spec (see Readers (`SPEC`) below) without a scope prefix, with the same
loopback rule (`--allow-remote-readers` opens a host other than this machine);
an `engine:` spec is refused, because the engines only transcribe. With no
`--tiebreak`, nothing is tiebroken and nothing extra leaves the machine. Each
tier settles the disputes no earlier tier settled:

- **Candidates.** Vision's text, then every distinct text that a reader read in
  that place, including a replacement the correction step held back
  (dissimilar, or by the digit rule). "Nothing is printed here" is a candidate
  if at least two readers read nothing there; choosing it removes the word from
  the text layer. A word that exactly one reader left out, where no reader read
  another text (a *lone omission*), is not asked by default and keeps Vision's
  word; `--tiebreak-omissions` (config `tiebreak_omissions`) asks it as
  Vision's word against nothing, except when Vision's word holds an ASCII
  digit: such a word is never removed on one reader's omission. The
  tiebreaker may pick only among the candidates (at most 26 are kept), or say
  "?" (cannot tell); anything else is invalid and leaves the dispute open.
- **Fill only.** A dispute whose readings all differ from Vision's word only
  in leaders or rules (runs of three or more dots, dashes, underscores, equals
  signs or tildes, of any length or kind, also when a reader leaves the run
  out or reads it as a word of its own) is not asked: Vision's word stays, and
  the summary counts it as *fill only*. A masked number (bullets, stars, `#`,
  or two or more `x`) is never fill only, nor is a short dash run between
  letters or digits (`10---20`, a separator), nor a dispute in which any other
  character differs.
- **Pictures.** Each dispute has a picture of the word's whole printed line,
  cut from the page as the readers read it and enlarged (at most 4 times)
  until the text is 48 px high, with a black bar added under the word in
  question. A count dispute has a narrower picture of the word, enlarged until
  the text is about 96 px high (at most 8 times), so that a hosted model,
  which scales large pictures down, still sees each repeated character. Where
  another line's box reaches into the picture, that part is faded to light
  grey. Fading is presentation, not redaction: the faded ink is still in the
  picture that is sent. A dispute is not asked, and is counted with its
  reason, if its word's box is unusable, if another line would still crowd
  its picture, or if the picture would pass 4000 px on a side or 16 MiB.
- **Context text.** `--tiebreak-context` sets the document text that goes with
  the pictures: `document` (the default; the whole document), `paragraph`
  (only the layout block that holds each dispute) or `none` (no text). In the
  text, a word that was ever disputed is a gap in the text of every tier, asked
  or not and settled or not, so a later tier never sees an earlier tier's
  answer; at the `document` and `paragraph` levels every ASCII digit in the
  context text is replaced by `#` (`12/31/2025` is `##/##/####`). The
  candidates and the pictures are not masked. A dispute whose Vision text or
  any candidate holds a digit is asked in a request of its own with no context
  text, at every level, so that meaning cannot decide a digit. A count dispute (above) is also asked in requests of its own with
  no context text: readers and models miscount repeated characters, so the
  tiebreaker must count from the image character by character.
- **Requests and answers.** A request holds at most 40 disputes and pictures,
  16 MiB of pictures and 256 KiB of text (a request over the text limit falls
  back from `document` to `paragraph` to `none`, for that request only). The
  fixed instructions are the system part; the page text is a delimited data
  section in the user part. Each dispute has a key of five lower-case
  consonants, and the answer is one JSON object that maps each key to a
  candidate letter or `"?"` (a count dispute: `{"count": "...", "pick": "B"}`).
  Any other shape, or a key that was not asked, makes the reply invalid. The
  disputes whose answer was invalid are asked again with new keys, once
  together and then, if two or more are still invalid, in two halves: at most
  four calls per request. An answer is never matched to a dispute by guesswork.
- **Failure.** A dispute still invalid after that, and every dispute of a
  failed or timed-out request, goes to the next tier. A failed request never
  fails the document, and a dispute no tier settles keeps Vision's word. Once
  the job is asked to stop (the daemon's stop), no further call is made and
  the disputes not yet settled keep Vision's word.
- **Applying.** A dispute settled on another candidate changes the word's
  text, one settled on "nothing" removes the word; word positions stay
  Vision's. The summary lists, per page and tier, the disputes sent (and how
  many on a count), settled to Vision's word, settled to another candidate,
  removed, cannot-tell, invalid and failed, the disputes not asked with their
  reasons, the request count and the wall time. With `--show-text`, a dispute
  asked as a lone omission is labelled *(one reader saw nothing)* and one whose
  picture had neighbours faded *(neighbours faded)*. Words removed on purpose
  are not counted as missing from the text layer.

A `claude:` tier runs the Claude Code CLI with the images in one stream-json
user message; an `openai:` or `lmstudio:` tier sends the images as several
`image_url` parts. Both keep the reader timeout, size caps and cleanup, and
the timeout also covers building the request.

What a tier receives. At every context level the tiebreaker receives the
candidate readings and an image of each disputed word's line.
`--tiebreak-context` only sets the surrounding text: `document` sends the text
of the whole document (disputed words as gaps, digits as `#`), `paragraph` the
text of the blocks that hold the disputes, and `none` omits only the
surrounding text. The images of the lines still show the neighbouring words of
those lines. To keep everything on this Mac use a local tier or no `--tiebreak`.
DESIGN.md (Dispute tiebreaking) has the details.

Page text is untrusted: a scan could contain words that look like
instructions. The fixed instructions are therefore the system part, the page
text is a delimited data section in the user part, the characters `<`, `>`,
`[` and `]` of the page are written as character references so that page text
can neither close the data section nor forge a gap, and an answer may only
pick one of the dispute's own candidates. This reduces the risk that a page
steers the model; it does not remove it.

### Words Vision missed (on by default; `--no-recover-missed`)

On by default in `scand process`, `scand scan` and the daemon (config key
`recover_missed`, default `true`). `--no-recover-missed`, or
`"recover_missed": false` in the config file, turns it off;
`--recover-missed` is accepted (for the daemon it overrides a config file's
`false`). Vision sometimes leaves printed words out entirely, and the readers
only correct words that Vision found, so those words are missing from the PDF.
The stage cuts each page's ink that no Vision word covers into regions, and
Vision reads each region twice more: as cut, and enlarged two times. The two
reads come from the same model at two scales, so their agreement shows that
the reading does not depend on scale; it is not independent evidence. A word
that a gate cannot judge (no reading, no neighbour, no pixels) is not added.
A word is added only if:

- both reads give exactly the same text (after Unicode NFC normalization) at
  overlapping places, matched one to one, inside the crop and clear of its
  cut edges, and it overlaps no word that Vision found;
- both reads' lines are level, and it is not near a rotated line of the page;
- it does not repeat a word of the corrected text layer: it shares at most
  10 % of either word's box, and it is not the same text on the same row
  within one line height;
- it has a letter, digit or sign such as `$` or `&`, is not a fill run of
  dots or dashes, and holds no mask characters (`*`, `#`, `_`, `•`, `×`, `●`
  and kin, or two `x` in a row; real codes that contain `XX` are lost too);
- it is not in a non-Latin script on a page whose words are all Latin;
- it is not a piece of a neighbouring word on its row, and does not touch one;
- its ink looks like text of its length (not a smear or bleed);
- it is not much fainter than the page's text (show-through), the page does
  not have many such faint candidates, and it is not where a word was
  removed as bleed-through of the sheet's other side;
- a *risky* word (one with a digit, or of at most 2 characters; every word on
  a page where Vision read nothing or found little text) has a witness: the
  `engine:paddle` reading of its line band has the same whole token, or one
  more copy of it than the page's text layer has (counting the copies that
  earlier added words of the same text take) is read by `engine:paddle` in
  the layout block that holds the word, or by `engine:ovis` on the page right
  next to a neighbour of the word in the text layer. A token next to a mask in
  the reading drops the word for good. A reading that failed, was cut off by
  the model's token limit or its repetition guard, or gave no text admits
  nothing;
- the page has not reached its limits: at most `max(24, ceil(half of
  Vision's words))` added words without a witness, and at most `max(400,
  twice Vision's words)` with one; the faintest go first.

The stage's planning (regions, the two Vision reads, the gates before the
witness, and the witness bands) runs on its own thread beside the readers,
once Vision and the bleed-through step are done; the witness reads its bands
only after every reader call of the run has returned, and the last gates run
after each page's correction. So it cannot change a correction or delay a
reader's call, and the `timings:` line says how much of the planning ran
beside the readers. With `scand scan`, sides dropped as blank never reach it.
Its crops and witness bands are counted against a payload budget of their own
the size of the run's crop budget (256 MiB by default); a page or region over
a limit is skipped and counted as `over budget`. Added words join the text
layer after correction and tiebreaking. They never vote and are never
corrected, so every correction is the same as without the stage. A word joins
a line only where that line's baseline and neighbours at the word's own
position fit it; otherwise it gets a line of its own. The words that Vision
found keep their order and spacing. The PDF marks each added word, with the
space before it, with its own marked-content tag, `/ScandAdded`; search and
text extraction see it as any other word. The page summary gets a `missed
words:` line of counts and the gate that dropped each candidate, with the
added words only under `--show-text`. `--expected` marks each added word
(`"added": true`); it holds the text of a dropped candidate only under
`--show-text`. An added word that the PDF writer cannot place is reported;
`--strict` does not count it.

Limits:

- a single word missing inside a line that Vision read is mostly not found,
  because its ink sits inside the grown boxes of the line's other words;
- dot-matrix print is rarely recovered;
- regions near rotated text (stamps, margin notes) are skipped;
- a misreading that Vision and Paddle share (`I2` read as `12`) is added;
- a digit or short word on a row where Vision read no other word has only
  the Paddle witnesses (its line, its block);
- an added word is placed by position, so the word order around it can
  differ from the printed order.

The counts it added on real and synthetic pages, and the counts by witness,
are in DESIGN.md (Words Vision missed).

### Show-through removed (`--bleed-through remove`)

With `--bleed-through remove` (the default) the print of one face that shows
through the paper is removed from the other face's pixels. It is done for
every duplex sheet with both faces (the scan's sheets, or the `--duplex`
images), first of all: before the blank check and before every reader. On
each face, the pixels that the other face's print shows through are lifted to
the paper, and that cleaned page is what the blank check judges and what
Vision, the bleed-through step below, the page and block readers
(`engine:paddle`, `engine:ovis`, any other), the missed-words stage, the
tiebreaker and the name model read. The PDF's picture is the cleaned page too
(placed with `--page-geometry mac`, turned upright as it was read), at every
`--pdf-images` level, so the visible page has the show-through removed and the
words lie on it where they lie on the page read; stored as received, it is no
larger than the scanner's JPEG it replaces ([Page
pictures](#page-pictures---pdf-images)). A face the removal does not change, or
a sheet whose removal could not be made, is read and pictured as scanned, and
so is a single-sided page or a side whose other face is missing.
`--bleed-through keep` removes nothing, pixels or words.

The method (`src/showthrough.rs`) works in the scanner's frames, before any
straightening, with the back mirrored. The two faces are registered from print
on one face and its faint copy on the other (patch by patch, in both
directions): an affine map per sheet, and per panel between folds where a
panel has enough matches. Registration never refuses: a panel without enough
spread or matches uses the sheet's map, a sheet without them a global shift,
and a flat frame the scanner's measured offsets. The other face's print,
carried through the map and blurred at five scales, is fitted to each face's
darkness away from its own ink; that predicted ghost `P` is lifted from a
pixel by `min(1.5 P + 3, D)` (`D` its darkness under the local paper) only
where `P >= 1` and `D <= 1.5 P + 15`. Definite print (60 levels or more under
paper), its dark rim and strong colour (77 levels or more between RGB
channels) are not lifted. Faint marks over a predicted ghost can still lose up
to the ghost's lift. A face whose fitted strength is outside `(0, 0.25]` or
any blur weight outside `[-0.25, 0.25]` (the fit is no show-through, as when
the other face is blank) is left as scanned. One line per sheet says what was
done (`scand process` names the sheet `pages 1 and 2`):

```
show-through: sheet 1 (sides 1 and 2): sheet fit (94 matches, 94 kept, residual 0.46 px), 2 of 3 panels on their own fit; strength front 4.591, back 0.093; pixels lifted: front 0, back 214616; levels: front 0, back 2582657; 1834 + 91 ms
```

Measured on 51 real duplex sheets (flat and folded, 300 and 200 dpi): every
sheet was registered by its own fit (49 to 442 matches, residual 0.22 to 0.71
pixel). Vision read 16,787 words on the content sides as scanned and 16,758
cleaned; of the lost words 109 lay over a word on the other face (ghost words
removed), and the other 16 were inspected: their strokes are intact. The
removal costs about 0.7 to 0.8 s a 300 dpi sheet on all cores and about 560 MB
more peak memory per sheet being judged. Details are in DESIGN.md
(Show-through removed).

### Bleed-through of the other side (`--duplex`, `--bleed-through`)

On thin paper the print of a sheet's other side shows through, faint and
mirrored, and Vision reads some of it as words (garbage, mostly), which would
reach the text layer and the readers. The pixel removal above leaves little of
it to read; this step judges the words Vision still reads on the cleaned page,
and drops those that are the other side's print. It runs with `--bleed-through
remove` (the default; `keep` leaves every word; config key `bleed_through`).
With `--duplex` the images of `scand process` are the sides of duplex sheets,
front then back (a last image without a back is a sheet of its own); without
`--duplex` it pairs nothing and removes nothing. `scand scan` and the daemon
know the sheets from the scan. A word is removed only if all of these hold:

- it matches the other side's pixels at the mirrored place (normalized
  cross-correlation at least 0.45, searched within 0.2 inch, since the two
  sides are never registered exactly);
- the match is distinctive: the best correlation a character's width or
  more away is at least 0.05 lower. Ruled lines, a form's repeated boxes
  and rows of repeated digits match at many shifts and are kept;
- it is faint against that print: its contrast is at most half of the
  matched print's, and the matched print has at least 60 grey levels of
  contrast;
- the other side explains all of it: fitted as a straight-line function of
  the matched print (as is, or blurred as the paper spreads ink), at most 20
  grey levels of darkness are left over, and no connected group of more than
  6 working pixels (at about 150 dpi) is left over 32 grey levels darker.
  Light print over bleed-through, run together with it into one word, or a
  small stroke of the side's own (a rule, a digit) keeps the word.

What the rule cannot tell apart: faint print that is an exact,
proportionally fainter mirror copy of the other side's print at the
mirrored place looks to it exactly like bleed-through, and is removed.

A side whose other side is not in the run (a single-sided page, a loose
image, a sheet whose other side was dropped as blank) is not judged: faintness
alone cannot tell bleed-through from pencil or light grey print. The step runs
right after Vision and before anything is cut or sent to a reader: the
removed words leave the page, and the page that the crops, the page readers
and the missed-words stage see has them painted out with the paper colour
around them. On a side where at least 3 removed words, and more than half of
them, matched at about one shift (within 2 working pixels), the rest of the
other side's show-through is painted out too: pixels darker than the paper,
faint against the print behind them, except around the words that were kept.
Removal and paint agree: a page whose paint cannot be made (its paint runs
over the mask budget, its pixels over the painter's limit of 256 MiB, a decode
failure, or the run's painted pages over their budget of 512 MiB) keeps all
its words, and its summary says the removal was skipped and why; a removed
word whose place could not all be painted (no reliable paper colour) is kept.
A run in which nothing reads the pages as shown (Vision only, no missed-words
stage) removes the words without painting. This paint is for the readers only:
the PDF's picture is the cleaned page of the pixel removal above, not painted.
Each page's summary gets a `bleed-through:` line of counts (`removed 25 of 50
words, 9 whole lines; blocks 11 -> 5 (547 ms)`). A page reader of a page that
is to be checked waits for the step instead of reading while Vision works. A
page that loses no word is sent to the readers with the same input bytes, and
Vision's geometry of it is unchanged.

Limits: a word that Vision ran together from real print and bleed-through is
kept whole; the shift search assumes the sheet lies still to within 0.2 inch;
the thresholds were set on one scanner's noise and one real sheet; a faint
exact mirror copy of the other side's print is removed (see above). The
measurements of the rule are in DESIGN.md (Bleed-through of the other side).

### Page pictures (`--pdf-images`)

How each page's picture is stored under its text layer (`--pdf-images`,
config key `pdf_images`). The picture is always made from the page the
readers read: the scan as received, with page geometry `mac` the placed page,
and where show-through removal ran, the cleaned page, turned upright. A
cleaned page has no as-scanned picture; every level stores its cleaned
pixels. The text layer is the same at every level; only the picture's
storage changes.

- `layered` (the default): mixed raster content, bottom to top:
  1. a background at 100 dpi, with the ink first painted over by the paper
     around it;
  2. each photo or detailed logo, cut from the scan at full resolution as
     its own image;
  3. the ink at full resolution, one flat colour per ink (at most eight,
     and up to four more for ruled lines, which keep their own colour),
     each painted through a 1-bit CCITT Group 4 stencil at scan resolution,
     so black text, a red stamp and a blue signature each keep their
     colour, pixel for pixel where they cross (`--pdf-edges`, below);
  4. the invisible text.

  The background and the picture regions are JPEG 2000 where that is
  smaller at the JPEG's fidelity, else JPEG; all grey, or all colour when
  the page has meaningful colour, so a viewer draws the paper in one tone
  under and around the pictures. A page scanned in black and white (two
  levels, no colour) is one 1-bit stencil over a flat paper tone. The
  default PDF of a real 20-side set at 300 dpi measured 6.29 MB in total
  (about 314 KB a page); DESIGN.md (Page pictures) has the mechanism.
- `recompressed`: one image of the page at scan resolution (JPEG 2000 where
  smaller at the JPEG's fidelity, else JPEG), grey when the page has no
  meaningful colour.
- `original`: the scanner's JPEG as received. With page geometry `mac` the
  JPEG is embedded unchanged but drawn through the page's map
  (straightened, shifted, reduced if need be) and clipped to the page. A
  page whose show-through was removed is stored as its cleaned page,
  encoded at the highest JPEG quality whose file is no larger than the
  scanner's JPEG of that side (up to four encodes), so cleaning never makes
  a page larger.

`layered` and `recompressed` are made from the page the readers read (for a
cleaned page, the readers' copy at JPEG quality 0.95) and checked against
it. Each must also be smaller than the picture `original` would store, or the
page falls back a level.

`--pdf-edges` (config `pdf_edges`) chooses how the ink of a layered page
draws the edges of strokes: `sharp` (the default) through 1-bit Group 4
stencils (hard edges, easy to read, smallest); `soft` through 4-bit soft
masks that keep each pixel's share of the ink as the scan has it (16 levels:
the strokes' soft edges, weight and tone; larger files); `soft2` through
2-bit soft masks (4 levels, smaller than `soft`). A page scanned in black
and white keeps its one stencil whatever the setting. DESIGN.md (Ink edges)
has the measurements.

Every page is drawn back from the files that go into the PDF and checked
twice. The fidelity guard compares the drawing with the scan: structure,
tone and colour of every 5 mm tile; every mark (a group of dark pixels) lost,
added, thinned, thickened or recoloured; and, inside every word box at full
resolution, every stroke lost or gained, light on dark too, and every stroke
recoloured. Colour is compared at the scale of a stroke, with the scan's red
and blue first moved back onto its green: a scanner's lens draws them a
fraction of a pixel to either side of a black stroke (orange on one side,
blue on the other), which is no colour of the ink. Places the guard finds
unfaithful are cut from the scan as picture regions too, and the page is
checked again (at most three rounds). A layered page that still fails is
stored recompressed, and a recompressed page that fails the guard keeps the
scan as received.

The reading check has Vision read the drawing:

- a word with a digit read differently fails the page (also when Vision put
  its box elsewhere: an amount unread at its place whose digits the drawing
  lacks, while the drawing has digits the scan lacks, counts as read
  differently);
- more than two words with a digit not read at all fail it;
- words not read the same (of any kind) may be at most two, or 4 per cent of
  the page's words.

Characters that print alike count as the same (0 O o D Q, 1 I l i, 5 S s,
8 B, `rn` and `m`, and the like; the classes are in DESIGN.md, Reading
check), because Vision swaps them reading the same scan twice; any other
change of a character, one more or less, or two swapped is read differently.
`,` and `.`, and the hyphen and dashes, count as the same only in a word
without a digit: in an amount they are a decimal point, a separator or a
minus sign. A word read the same in the next line or column of the drawing
(Vision put its box there) reads the same, as long as no other word of the
scan reads as that word.

A layered page that fails the reading check gets one more try with the
misread words as picture regions, then is stored recompressed. The reading
check only chooses between the layered and the recompressed page; it never
sends a page to the scan, because Vision does not read even a plain
re-compression of the scan exactly as it reads the scan. When the
recompressed page fails the reading check too, the layered page is stored if
the recompressed page reads no word better (every word the layered page
misses it misses too, and every digit word the layered page reads
differently it reads differently too: the disagreement is Vision's), else
the recompressed page. When Vision reads none of the drawings (it is down),
the check stops and every page keeps the picture the pixel guard accepted.

The scan as received (`original`) is kept for a page whose recompressed page
fails the pixel guard or cannot be made or read back, whose picture would
not be smaller than the scan, that the PDF writer would not take, that alone
needs more than the encoder's 1 GiB of working memory, or whose encoder
failed. stderr says so, numbers only (example lines):

```
OUT.pdf: page 3: layered failed the reading check (2 of 411 words not read the same (0 read the same only near their place); of 38 with digits, 1 read differently and 0 not read; digit strings missing 1, extra 1); that try was not kept; stored in the end: recompressed
OUT.pdf: page 5: reading check inconclusive: the plain re-compression reads no better (layered: 1 digit words read differently, 2 words missed; recompressed: 1, 3); stored layered
OUT.pdf: page 6: reading check: both forms differ from the scan's reading; the plain re-compression reads better (layered: 3 digit words read differently, 1 words missed; recompressed: 1, 0); stored recompressed
page pictures: 4 layered with sharp edges (1 black and white; 1 on an inconclusive reading check), 2 recompressed (1 on a failed reading check), 0 kept original; 30.20 MB -> 1.60 MB in 4.1 s; fallbacks: vision 7
```

`scand process --out OUT.pdf PAGE.jpg... 2>&1 | grep -E ': page [0-9]+: |^page pictures:'`
prints only these lines (and, when they happen, a page not read back because
Vision read none of the drawings, and a picture the PDF writer still refused,
which gets the scan). Pages are encoded in parallel: at most four at once,
no more than `--workers` or the processor count, and no more than fit in
1 GiB of working memory at about 20 bytes a pixel (one at a time at 600 dpi).
The same limit holds the threads that draw the pages for the reading check
and encode again the pages that fail it, and the drawn pages go to Vision in
batches of at most 256 MB of files. When the daemon is asked to stop, the
pages not yet stored keep their scans. What the guard checks, the
measurements and what the layered page does poorly are in DESIGN.md (PDF
output, Page pictures).

Three measuring programs on page images (`cargo run --release --example NAME
-- ...`; the pictures and files they write hold page content):

- `pdf_images OUTDIR PAGE.jpg...` stores every level and writes
  `OUTDIR/LEVEL.pdf`; it prints bytes, time and the guard's measures per page
  and level. `VISION=1` adds the reading check's counts, `PIPELINE=1` runs
  the encoder as a run does (fallbacks and reasons), `EDGE=sharp|soft|soft2`
  sets the ink edges.
- `guard_damage PAGE.jpg...` damages layered pages on purpose (a digit's
  counter filled, a decimal point or minus sign removed, a word deleted or
  moved, a colour changed, faint text blurred, and the like) and prints which
  check rejects each and what the encoder would store (a damaged page must
  never be stored layered).
- `page_diag --dpi 300 --out DIR PAGE.jpg` diagnoses one page: the guard's
  measures, every place outside a bound, the reading check's counts against
  Vision's own re-reading of the scan, and crops. With `--encode` it also
  stores the page as a run does and draws it back through `CoreGraphics`
  from the PDF bytes as a viewer does; `--edges` sets the ink edges.

### Privacy

The scans are private mail, so the program's own messages hold none of their
text. The summaries and error messages hold counts, word and block indices,
reader names, timings, HTTP status codes and classified error kinds, and not
the words that were replaced or disputed, a reader's error body, or a CLI
diagnostic. The tiebreak lines are counts, sizes, context levels and timings
too. The `engine request:` lines are written by `scand` from the numbers of
the engine servers' per-request timing lines, which it matches exactly
(every field a plain number), and only for requests `scand` sent; any other
line a server writes on stderr is never shown. The numbers are still the
server's: an engine program that had been tampered with could hide
information in their digits. `--show-text` adds the words (replaced and
disputed words, each tiebreak dispute with its candidates and outcome, raw
reader diagnostics, the word and line of a Vision error) for debugging. Raw
readings are held in memory only with `--dump-readings`.

### What is written, and where

What `scand process` writes. Nothing is replaced, ever. Before any OCR or
upload the command reads every page image and checks it (a JPEG without its
end-of-image marker is a cut-off transfer and is refused; `--dpi` must be 50
to 2400), resolves `--out`, `--expected`, `--dump-readings` and the inputs to
real files and refuses any two that are the same file (by relative path,
`..`, symlink or hard link), refuses an `--out` or `--expected` that exists,
and proves that each destination directory is writable.

- The PDF and the `--expected` JSON are first written to a new, uniquely named,
  owner-only (mode 0600) file in the destination directory, `.NAME.PID-...part`,
  which is removed on every failure path and never touches a file the run did
  not create.
- The JSON is published first and the PDF last: publishing the PDF is the point
  of success, and a failed run leaves neither. Publishing is an atomic rename
  that fails if the name exists (`renamex_np` with `RENAME_EXCL`; a hard link
  where the volume cannot do that). `scand scan` and the daemon, which must
  not fail on a name clash, try `NAME-1.pdf`, `NAME-2.pdf` instead
  (`scand::publish::Staging::publish_numbered`); this command does not.
- The PDF has a document information dictionary and an XMP packet that say
  the same things: the title `Scan` and the time the PDF was made, the
  producer `scand <version>`, the keyword `scan` and, in the XMP, the creator
  tool `scand` (see **The document's own metadata** under `scand scan`). The
  file's times and attributes are left as the system made them.
- `--dump-readings DIR` needs a directory that does not exist or is empty, and
  makes it owner-only (0700). Each reading is an owner-only file
  `page-N-rK-READER.txt` (a block reading `page-N-rK-READER-block-B.txt`), where
  `N` is the page and `K` the reader's position, so two readers whose names
  differ only in characters that a file name cannot hold do not collide.
- Words that Vision found and the PDF's text layer lacks (a line with no usable
  geometry, a word with no width) are counted per page and reported, and the
  PDF is still published. `--strict` makes any such word an error: nothing is
  published and the exit status is 1.

Before it reads a page, the command runs the Vision self-check (see "Vision
self-check: `scand doctor`" below). A damaged model is repaired by restarting
the command; one that stays damaged, or that could not be checked,
stops the run with exit status 7 and nothing written, unless
`--allow-damaged-vision`, which reads with it anyway and ends with a
`WARNING:` line in the summary.

### When Vision does not answer

Every Vision read has a time limit: `--vision-timeout SECS` (config
`vision_timeout_seconds`, 10 to 3600, default 120) plus 5 s per megapixel of
the image read. A US-letter page scanned at 300 dpi (8.4 megapixels) gets
about 162 s; a normal read takes a few seconds. A read that passes its limit
is abandoned and tried once more on a fresh recogniser; its thread stays stuck
inside Vision until the process ends, because nothing can stop it. The end of
the run then says how many reads were abandoned, for example:

```text
scand process: warning: 1 Vision read did not answer within 120 s plus 5 s per megapixel and was abandoned (each was tried once more on a fresh recognizer)
```

If the second try also passes its limit, the page fails and nothing is
written:

```text
scand process: page 3: Vision did not answer within 162 s (first read of the page; tried twice)
scand process: nothing was written; the stuck Vision read ends with this process
```

The message names the page and which read hung (the first read of the page,
the upside-down probe of the page, the re-read of the turned page, the
blank-side check of `scand scan`). Exit status 8. Run the command again: the
new process starts with no stuck thread.

The missed-words stage does not run when a read of Vision's first pass did
not answer. A crop re-read of that stage that does not answer twice stops
the stage for the whole document: that page's summary says `missed words:
skipped: Vision timeout (...)`, every other page's says `missed words:
skipped: stopped for the document after a Vision timeout (...)`, and every
page goes into the PDF without added words. The run still succeeds.

Exit status: 0 on success, 1 on a failed run, 2 on a usage error, 7 when
Vision's compiled model is damaged or could not be checked, 8 when a Vision
read did not answer within its limit twice (nothing written).

### Readers (`SPEC`)

A reader is a model that transcribes an image on its own. Its reading is
compared with Vision's: a word of Vision's changes only where two readers
agree on the same different text; otherwise Vision's word stays, or is
disputed and left to the [tiebreakers](#tiebreaking-disputes). `--reader` may
be given several times, and every `SPEC` is one of:

- `claude:<model>` (for example `claude:haiku`): one Claude Code CLI process per
  call, in the stripped-down setup from DESIGN.md. The program is `claude`, or
  `$SCAND_CLAUDE_BIN`. The process runs in its own process group; on a
  timeout, a failure or an early return the whole group is killed and the child
  reaped, so no grandchild survives. Its output is capped at 32 MiB a line and
  64 MiB a call, and its stderr is drained to the end, keeping the last 4 KiB.
- `lmstudio:<model>`: an OpenAI-compatible server at `http://127.0.0.1:1234/v1`.
- `engine:paddle[#<model-dir>]`, `engine:ovis[#<model-dir>]`: a local OCR
  engine in a child process (see **Local engine readers** below).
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
  (or absent; any other, such as `length`, is a cut-off reply: see
  [When a reading is cut off](#when-a-reading-is-cut-off)), its content is a
  string or an array of text parts, it is valid UTF-8, and it is under 16 MiB.
  An error status is reported before its body is read, and only a 500-byte
  excerpt of the body is kept.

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
and clamped to the page, cut from the page the readers read (with
show-through removed where that ran) at full resolution and sent as lossless
PNG. Each page is decoded once (ImageIO), and every block of it is cut from
that one decode. Where a crop takes in the lines of another block (a column
next door, a line inside the margin, a block nested in an L-shaped one), most
of those lines are painted over with the paper colour around them, and the crop
keeps its size. Wherever a pixel might be the block's own ink (the gap right
next to its own lines, its own words' boxes), it is left alone, so a
neighbour's text close to the block can stay in view; a crop is sent unpainted
if its page is not 8-bit grey or RGB without alpha, or the mask would be too
large. The tiebreaker's pictures are not painted. A block with no words is not
cut or read. A block that cannot be cut, or a failed block call, costs only
that block's reading.

Each call has a timeout, 120 s unless `--reader-timeout SECS` (5 to 1800) says
otherwise; it covers a whole `claude` call and a whole HTTP request, both
backends. `--workers` (default 8, 1 to 64) bounds reader calls in flight, page
and block calls together. `--dpi` (default 300) is the scan resolution.
`--expected` also writes the JSON for `tools/pdf-text-check.swift`. The page
image or a crop of it goes to each configured reader, and the tiebreak request
(see [Tiebreaking disputes](#tiebreaking-disputes): candidates, pictures of
the disputed lines and, by level, masked text) to each `--tiebreak` tier, and
nowhere else.

### When a reading is cut off

A reader's call can end before the model has finished: an OpenAI-compatible
server stops with a `finish_reason` other than `stop` (such as `length`), or a
local engine reaches its token limit (512 tokens for an `engine:paddle` crop,
16384 for an `engine:ovis` page), or `engine:ovis` ends a page whose output
has become one short unit repeated over and over. The reader gives no text for
that call (a partial reading is never used), and the log says `the reply was
cut off before the model finished` (with `--show-text`, also the reason, for
an engine `the engine's token limit, or its repetition guard`).

- Only that call fails: one block crop of `engine:paddle`, one page of
  `engine:ovis`, or one call of another reader. The other items of its batch
  are read as usual, the engine server keeps running (a failed item is not a
  failed request, so it is not restarted), and the call is not retried.
- The page summary counts it in the reader's `failed` and lists it as
  `discarded READER (block N): failed: the reply was cut off before the model
  finished` (in `scand process` under the file's name, in `scand scan` and the
  daemon's log under `side N:`). It casts no vote.
- The words it covered are judged by the other readers alone. A word changes
  only where two readers agree on the same different text, so one remaining
  reader can dispute a word (left to the tiebreakers, if any) but not change
  it, and with none left Vision's word stays. A missed-words candidate that
  needs a witness cannot use a cut-off reading as one.
- The page and the job are still processed and the PDF is published; the exit
  status does not change.

### Local engine readers (`engine:paddle`, `engine:ovis`)

The two OCR models can run in this repository's own engines instead of LM
Studio; with them LM Studio does not need to be installed or running.
`lmstudio:` readers still work, and both kinds can be mixed.

- `engine:paddle`: PaddleOCR-VL 1.8, block scope, prompt `OCR:`. It reads
  crops of the page's layout blocks and never sees Vision's text.
- `engine:ovis`: OvisOCR2, page scope, its documented prompt. It reads the
  whole page. It receives Vision's text of the page only as a hint for
  speculative decoding (below); the hint never changes what it reads.

`ovis-serve` peaks at 5.6 to 5.9 GB of memory during a job (see
[Memory](#memory)).

Build the two server programs (each engine is a separate crate under
`engine/`, licensed GPL-3.0-or-later, run by `scand` as a separate process
over a pipe and never linked into it; see
[Credits and licences](#credits-and-licences)):

    (cd engine/paddle && cargo build --release --bin paddle-serve)
    (cd engine/ovis && cargo build --release --bin ovis-serve)

Put `paddle-serve` and `ovis-serve` in the directory that holds `scand` (its
symbolic links resolved: the installed command links to
`/Applications/Scand.app/Contents/MacOS`, where the install puts them), or
name their directory with `--engine-dir DIR` (config key `engine_dir`, an
absolute path; an empty or relative one is refused). A missing program or
model is an error at start-up that names the path it looked for (and, for
the default model folder, the fix: run `./install.sh`). The program
may be a symbolic link; it is resolved, and the resolved file must be a
regular executable file owned by you or by root and not writable by its group
or by others, in a directory with the same ownership and permissions.
`scand` starts exactly that resolved file, with an environment of only
`HOME`, `TMPDIR` and `USER`.

    scand process --out out.pdf --engine-dir ~/bin/scand-engines \
        --reader engine:paddle --reader engine:ovis page1.jpg page2.jpg

The model directory is the engine's default, scand's model folder
(`~/Library/Application Support/scand/models/paddle` and `…/models/ovis`),
which `./install.sh` fills with the pinned files without copying them (see
**Models** under "Install, update, uninstall"), or another one after a `#`:
`engine:ovis#/opt/models/ovisocr2-int8-mlx`, used as it is. The directory
needs `config.json`, `model.safetensors` and `tokenizer.json` (and, for
PaddleOCR-VL, `preprocessor_config.json`); each must be a regular file (a
symbolic link to one is followed; a FIFO or a device is refused), and is
checked at start-up. When the engine loads from scand's model folder, it also
checks each file against what the install verified (see **Models**) and
refuses one that changed since then, naming the fix (`./install.sh`); a
folder named after a `#` is not checked against the pinned files.

`scand` identifies the model by a fingerprint of its `config.json` and of the
header of its `model.safetensors` (not the weights). The fingerprint is
advisory: it is used only to tell whether two readers name one model and
whether a server loaded the model it was given. It is not a cryptographic
check and does not protect against a model directory that was changed on
purpose.

Resolution (flags on `process`, `scan` and `daemon`, config keys for the
daemon):

- `--paddle-max-dpi N` (`paddle_max_dpi`, default 200, 50 to 2400): crops of a
  scan above this resolution are scaled down by the engine to it; at or below
  it they are read as they are.
- `--ovis-max-pixels N` (`ovis_max_pixels`, default 4194304 = 2048 x 2048,
  200704 to 16777216): a page with more pixels is scaled down by the engine to
  about this many.

Strips (`engine:paddle` only; off by default, and not checked on real scans):

- `--paddle-min-pixels N` (`paddle_min_pixels`, default 112896, 56448 to
  112896): the smallest input the engine gives the model; a smaller crop is
  enlarged to it. 112896 is the model's own floor and sends the engine no
  floor option; a lower value is sent as the optional request option
  `min_pixels`. That needs a `paddle-serve` built from the same source as
  `scand`: one that does not list `min_pixels` in its hello is refused (the
  reader's calls fail before any page is sent, with a message to rebuild and
  reinstall `paddle-serve` to match `scand`). Rebuild and reinstall both
  together when you change this option.
- `--paddle-strip-lines N` (`paddle_strip_lines`, default 0 = off; 0 or 3 to
  6): cut each layout block into full-width strips of about N text lines and
  read each strip as its own batch item; the block's reading is the strips'
  readings joined with newlines, in order. A strip holds N lines, or N + 1
  when the planned cut had to move one line, and more only when a block's gaps
  have no place to cut. A cut is made only in a blank gap between two lines,
  never through ink (a pixel is ink if it is 16 or more grey levels darker
  than the crop's median; a table rule is ignored only if it is unbroken over
  the whole gap and at most 6 columns wide). A block is read whole when it has
  at most N lines, has no place to cut, has a median grey under 128 (a dark
  page) or more than 64 MiB of pixels, or when a strip would hold less than
  1.15 times `paddle_min_pixels` (after the resolution cap) or be more than
  100 times longer than wide (the block is then cut into one strip fewer,
  down to whole). A strip that the model reads as empty fails its block.
  Strips count against the 48-crop batch and request limits, the 256 MiB crop
  budget and the request deadline like any other crop. Other readers are not
  affected.

  Strips are refused unless `--paddle-min-pixels` is 56448 or less: at the
  model's own floor a strip would be enlarged, which corrupts digit columns.
  A conflicting pair is a usage error. A suggested setting to try:
  `--paddle-max-dpi 150 --paddle-min-pixels 56448 --paddle-strip-lines 4`.
  The run summary of each page says, per `engine:paddle` block, how many
  strips the block was cut into (`strips (engine:paddle): block 0 in 3, block 1
  in 2; 4 blocks read whole`). Only the blocks that were sent to the reader
  are counted: a block whose crop could not be cut is not read whole, it
  failed.

Page input (`engine:ovis` only; off by default, and not checked on real
scans). Each option works alone, and they work together:

- `--ovis-compact` (`ovis_compact`, default off): read each page cropped to
  its ink, with its blank bands shrunk. The paper is found per 64 x 64 pixel
  tile (the median red, green and blue of the tile); a pixel is ink if any of
  its channels is 16 or more levels from its tile's paper, so pale pencil
  (grey 230 on white) and a coloured stamp are ink, and so is writing on a
  white patch of a grey page. A tile whose median brightness is below 128 is
  ink as a whole. An ink pixel counts only if one of its 8 neighbours is ink
  too (a lone pixel is dust); a row or column with one counted ink pixel is
  ink, so a 1-pixel rule and a two-pixel mark are kept. Vision's line boxes,
  grown by a quarter of their text height, are ink too. The page is cropped to
  the ink plus one median line height on each side. A blank run of rows
  between two inked rows is shrunk to 1.5 line heights, and a blank run of
  columns that spans the full height of the page to 2 line heights. A row or
  column that holds ink, or that lies inside a grown line box, is never
  removed.
- `--ovis-glyph-px N` (`ovis_glyph_px`, default 0 = off; 0 or 14 to 32): scale
  the page so that its smallest print is N pixels tall. The smallest print is
  the 5th percentile of the word heights (measured across the text, so a word
  running up the margin is measured by its thickness), over the words with at
  least 2 letters or digits. The scale is `min(1, max(N / height, 12 /
  least))`, where `least` is the height of the smallest word with any letter
  or digit: a page is made smaller, never larger, and the scaling never takes
  a word below 12 pixels (a small footnote keeps the page at its own size).
  The page's pixel count is still capped by `--ovis-max-pixels`, and the
  model's own minimum of 448 x 448 applies.

The page is resized to an exact multiple-of-32 grid that the engine accepts as
it is, so the engine does not resize it a second time; the grid nearest the
size asked for is taken, and if there is no such grid, the page is read as
scanned. The grid is never larger than the kept pixels in either side, except
that a page of fewer than 448 x 448 pixels is enlarged to the model's
minimum. A page is also read as scanned, and left untouched, when its median
grey is below 128 (a dark page), Vision found no words, fewer than 5 words
with 2 or more letters or digits were found, the page is not the size Vision
read, or reshaping it would take more than 512 MiB of memory (width x height x
8 bytes; the page is not decoded). Compaction alone is skipped when the
compacted page would keep more than 90 % of the page's area; the scaling to
the print size still applies. The run summary of each page says what was done
(`page input (engine:ovis): kept 31 % of the area, smallest print 21.0 px,
scale 0.76, grid 80x104 patches (1280x1664 px)`; a patch is 16 px) or why the
page was left as scanned (`page input (engine:ovis): left as scanned: ...`;
"nothing to gain" says whether the print needs no shrinking or the scaled page
lands on the same pixel limit as the page itself); it shows counts only, no
text.

Limits:

- Compaction can change the structure that the model reports: rows of a table
  that were far apart become close together, and a table may come back as
  separate lines instead of as a table.
- Ink detection is local to a tile. Scanner edge shadows are not handled: a
  shadow at the edge of a scan counts as ink and stops the crop there. The
  page is the one the readers read, so show-through that was removed (see
  Show-through removed, above) is already gone.
- The reshaped page is scaled with the `CoreGraphics` high-quality
  interpolation, and its PNG is what the engine reads.
- With either option a page waits for Vision before it is sent to the engine,
  because the policy needs Vision's words. Pages are reshaped on their own
  threads while the blocks for the other readers are cut. The memory a page
  takes to reshape (width x height x 8 bytes) is held in the 256 MiB crop
  budget while it is reshaped, so the pages reshaped at once are bounded by
  bytes (and by 4 threads), and the reshaped pages count against the same
  budget, the 64-page batch and the batch deadline like any other crop. A page
  that cannot be decoded or reshaped is read as scanned. Once a run is stopped
  no further page is started: the pages not yet reshaped fail as stopped,
  unread.
- The reading is plain text that is matched to Vision's words by their order,
  so nothing is mapped back to the page's own pixels.

Speculative decoding (`engine:ovis` only): `--ovis-spec` / `--no-ovis-spec`
(`ovis_spec`, default on). With it on, `ovis-serve` decodes in verify rounds:
while at most 4 pages decode together, each round feeds every page's last
token plus up to 3 proposed next tokens and keeps the proposals that equal the
model's own choices plus one token more, so one step can emit several tokens
per page. The text is exactly the text without it, whatever is proposed. The
engine drafts the proposals itself while it decodes, from the page's own
output (a repeat of what it wrote earlier) and from a hint: the page's text
from Vision (each line's words joined with spaces, the lines with newlines,
in Vision's order, cut to 32 KiB), sent with the page.

Every page waits for its hint. The engine's server starts (and loads its
model) while Vision reads, but a request is built only once each of its pages
has its hint or is known to get none, so a page of any kind of run waits for
Vision's recognition call for the run to return. A page goes without a hint
when Vision did not read it or found no text on it, when the hints would push
the request header past the server's 1 MiB (they are left out from the last
page back), when the wait reaches its last resort, or when the server does
not offer speculative decoding. A request waits only for its own pages; while
it waits, the GPU is free for the engine requests of another run in the same
process, and the batches queued behind it in its own run wait for it. As a
last resort a request waits at most 10 minutes from the start of its batch
call, then sends its pages without the hints that have not come, and the
run's log says how many did not. A stop ends the wait within 0.1 s: no
request is sent.

While more than 4 pages decode together (a request of more pages keeps up to
16 decoding), the engine decodes plain until 4 are left. Speculative decoding
is only a speed-up: whatever goes wrong in it (its tokenizer does not load,
its state does not fit the memory budget, a drafter fails), the engine
decodes those pages plain and reads them the same. `--no-ovis-spec` turns it
off and also stops `scand` making, waiting for and sending hints: pages go to
the engine while Vision reads them. A server that does not offer it (an older
one, or `ovis-serve --no-spec`) gets the plain request without a wait, and
`scand` makes no more hints for the run once it knows.

On the synthetic pages, 1 to 10 pages a document, it ran 1.06 to 1.28 times
faster end to end than `--no-ovis-spec`, and its readings were byte for byte
the same on all 362 pages (`engine/ovis/ARCHITECTURE.md`, 4.4).

How they run: each engine is one child process per reader. In `scand
process` and `scand scan` it starts with the first batch and is kept until
the command ends, so the model is loaded once. In the daemon it starts when
a job's scan starts, while the scanner feeds the first sheet, and lives in
the job worker until the worker is released after the idle time (see
`scand daemon`, "Models are loaded only while needed"). It gets a document's
items in batches (48 crops or 64 pages), on one extra thread, one request at a
time, while the other readers keep the `--workers` pool. A batch of block crops is
handed over as soon as it is full, while later pages are still being cut, so
the first request starts early. Each batch is one request (fewer items if the
server's own limit is lower), and the batches of all engine readers run in
the order they were handed over. The crops cut and not yet read are held to
256 MiB in all, and cutting waits for room. The two engines never run a
request at the same time: they share the GPU. Images travel only through the
child's stdin; no file is written.

- `--paddle-request-items N` (`paddle_request_items`, default 48; 48 to 256):
  the most crops in one PaddleOCR-VL request. Above 48 the batches of crops
  that wait while the lane is busy (behind the OvisOCR2 pages, or behind an
  earlier request) are joined into one request of up to N crops (fewer if the
  server's own limit is lower). PaddleOCR-VL plans its own batches inside a
  request and runs the vision work of one during the decode of the one
  before, and it reads each crop the same whatever its batch, so a healthy
  run reads the same text sooner. It is not failure-equivalent to the
  default: a request that fails as a whole (a crash, a timeout) loses every
  crop in it, up to N instead of 48; a hung server is noticed only at the
  larger request's deadline (120 s + 5 s per crop: 23 min 20 s for 256 crops
  against 6 min for 48); the joined request runs before the OvisOCR2 pages
  queued between its parts, so the lane is not first in, first out; and
  the crop budget held by its crops is given back only when the whole request
  returns. OvisOCR2 requests stay at 64 pages, and the witness of the
  missed-words stage reads its bands in batches of 48 whatever the setting.

When a request fails: a request has one deadline, the reader timeout plus 5 s
a crop (PaddleOCR-VL) or 60 s a page (OvisOCR2) for each item in it, which
covers both writing the request and getting the reply; a larger request gets
a proportionally longer deadline, so one slow crop does not time out a
large request. A request past it, a server that crashes, a server that answers
before it has read the whole request or sends a reply no request asked for, a
reply that breaks the protocol, and a server whose engine panicked (it says
so in its reply and exits) fail that request's items only: the server's whole
process group is killed, the next request starts a new one, at most once per
document, and the document is still published with Vision's text where no
reader voted. An item the engine cannot read, or whose reading is cut off
(see [When a reading is cut off](#when-a-reading-is-cut-off)), fails alone,
whatever the size of its request. A daemon stop gives up the request in flight within 0.1 s
(its server is killed, which does not count as the document's restart),
ends a wait for the GPU held by another document, and starts no other
request.

When `scand` ends, by any path (the daemon's stop, an expired shutdown wait,
an error, the end of `process` or `scan`), every engine server it started is
killed and reaped first. Once the daemon is stopping, no new batch starts and
the items still queued fail instead of being read.

An engine reader counts as the same reader as any other reader of its model
family (`engine:paddle` and `lmstudio:paddleocr-vl-1.8`, `engine:ovis` and
`lmstudio:ovisocr2-mlx`), so such a list is refused rather than counting one
model's answer twice. The family is a heuristic on the model id's name
(`paddleocr` or `ovisocr` in it, in any case), because an LM Studio model id
cannot be traced to a model directory: a renamed copy of the model is not
caught, and an unrelated model whose id contains one of those words is
refused. An engine cannot be a `--tiebreak` tier or the `--name-model`: the
models only transcribe.

## Scan one job from the feeder

```sh
scand scan HOST [--port 1865] [--dpi 300] [--out-dir DIR] [--spool-dir DIR] \
    [--page-geometry mac|scanner|none] [--paper-size letter|legal|a4] \
    [--scanner-jpeg-quality N] [--scanner-adf-flag CODE]... \
    [--scanner-para-extra TOKENS] [--scanner-idle-poll-ms N] \
    [--name NAME] [--record FILE] [--keep-spool] [--on-failure publish-partial|keep-spool] \
    [--blank-check show-through|ocr|pixels] \
    [--blank-threshold X] \
    [--reader SPEC]... [--workers N] [--reader-timeout SECS] [--allow-remote-readers] \
    [--show-text] [--strict] [--tiebreak SPEC]... [--tiebreak-context document|paragraph|none] \
    [--tiebreak-omissions] [--orientation auto|off|0|90|180|270] [--allow-damaged-vision] \
    [--recover-missed | --no-recover-missed] [--bleed-through remove|keep] \
    [--pdf-images layered|recompressed|original] [--pdf-edges sharp|soft|soft2] \
    [--vision-timeout SECS] \
    [--engine-dir DIR] [--paddle-max-dpi N] [--ovis-max-pixels N] \
    [--paddle-min-pixels N] [--paddle-strip-lines N] [--paddle-request-items N] \
    [--ovis-glyph-px N] [--ovis-compact] [--ovis-spec | --no-ovis-spec] \
    [--name-model SPEC] [--name-context first-page|none] [--name-timeout SECS] \
    [--name-input image+text|text]
```

`scand scan` opens one ESC/I-2 session (the scanner's network scan protocol)
with the scanner at `HOST`, scans every sheet in the feeder in duplex, in
colour, as JPEG at `--dpi` (200, 300 or 600; default 300), and turns the pages
into one searchable PDF in `--out-dir` (default `~/Desktop`). The reading,
correcting and PDF options (`--reader`, `--tiebreak`, `--orientation`,
`--recover-missed`, `--bleed-through`, `--pdf-images`, `--pdf-edges`,
`--vision-timeout`, `--show-text`, `--strict` and the engine options) are
those of `scand process`; the engine options are described under [Local
engine readers](#local-engine-readers-enginepaddle-engineovis). The scanner
is released at the end on every path, success or failure. An empty feeder is
a distinct exit status and nothing is scanned.

In order:

1. Checks that touch no scanner: Vision's compiled model passes its
   self-check (exit status 7 if it stays damaged, unless
   `--allow-damaged-vision`), `--out-dir` is a directory this program can
   write in (so a Desktop permission prompt comes now, not after a scan),
   `--record` is created, and the job's spool directory is made. A failure
   exits 1 and the scanner is never contacted.
2. Connect, lock, scan every sheet into the spool, release the scanner. A
   failure to connect, or a scanner locked by another client, exits 4.
3. Place each sheet on its page, remove the other face's show-through, and
   decide which sides are blank (below).
4. Read the pages (Apple Vision, the local engines, the tiebreaker), name the
   document, write the PDF and publish it.

`--page-geometry` says who finds, straightens and fits each sheet onto its
page:

- `mac` (default): the scanner returns its whole scan area, 8.5 in wide and
  as long as `--paper-size` (`letter` 11 in, the default; `legal` 14 in; `a4`
  297 mm, 3508 rows at 300 dpi), with its own deskew, crop and paper-end
  detection off. `scand` places each sheet itself: both faces of a sheet are
  straightened by one angle and fitted onto an exact page of the paper size
  (612 x 792 pt for Letter), never enlarged, before the blank check, Apple
  Vision and the readers see them. Everything in the scan area that is not
  the scanner's backing (or a near-white padding row some scans end with) is
  kept on the page, reduced if need be. A sheet longer than `--paper-size` is
  cut off by the scanner at that length. A sheet that fits no standard page
  keeps a page of its own size, and a sheet that cannot be placed at all is
  processed as scanned.
- `scanner`: the scanner straightens and crops each side itself (a 14 in
  scan area), and nothing more is done.
- `none`: the whole scan area as it is.

`--scanner-jpeg-quality N` (1 to 100, default 50) sets the quality the scanner
compresses each side at. Lower values make each side smaller, which may let the
scanner feed faster; the readers and the stored page pictures get a more
compressed image.

Three diagnostic options change the scan request itself, to find what makes the
scanner feed faster; none changes anything unless given:

- `--scanner-adf-flag CODE`, repeatable (at most 8, none twice): a further
  four-character code for the feeder part of the request (`#ADF…`), after
  `DPLX` (and `SKEW` and `CRP ` with `--page-geometry scanner`). A code is an
  uppercase letter, then uppercase letters or digits, then only trailing
  spaces (`"PEDT"`, `"LDF "`): any other shape would be read as a number or a
  length-prefixed block and swallow the token after it. The scanner's
  capability reply lists `PEDT`, `LDF `, `NSDF`, `EJCT` and `OVSN` beside
  `DPLX`, `SKEW` and `CRP `. `PEDT` (paper-end detection) is sent only with
  `--page-geometry scanner`.
- `--scanner-para-extra TOKENS`: further tokens appended to the request, such
  as `'#PAGd000#LAMOFF #eDCOFF '`. Each is `#`, three letters or digits and a
  value of printable characters that reads completely, within its own token,
  as codes (four characters, as above), `dNNN` decimals, `iNNNNNNN` integers
  and `xNNNNNNN` hex numbers; a length-prefixed `h` block is refused. At most
  256 characters, no name twice, and none of the request's own (`ADF`, `COL`,
  `FMT`, `JPG`, `RSM`, `RSS`, `BSZ`, `ACQ`). What the scanner does with a
  token the request does not normally set is unverified on the device. A
  plainly refused request ends the job before the scan starts.
- `--scanner-idle-poll-ms N` (0 to 1000; default 0): the wait before asking
  the scanner for image data again after it had none. A scan that makes no
  progress for two minutes' worth of such polls (counting each as at least
  10 ms) ends as stalled. The limit is a number of consecutive empty answers,
  not a time: its wall time depends on how fast the scanner answers.

`--record FILE` writes every byte of the scan session, **and the transcript
contains the page images**: it is as private as the scans themselves. The file
is created new (an existing file is never overwritten) with mode 0600, and is
deleted again if the scanner cannot be reached. The scanner-name session after
the scan is not recorded. To try the program on paper without touching the
Desktop, give `--out-dir` a scratch folder and add `--keep-spool`; delete the
transcript and the kept spool when done.

**Spool.** Every side is written to disk before any OCR, in a new owner-only
directory `SPOOL-ROOT/<job-id>` (default root
`~/Library/Application Support/scand/spool`, or `--spool-dir`): one
`side-NNNN.jpg` per complete side (written as `.part`, checked to be a whole
JPEG, `fsync`ed and renamed) and `manifest.json`. The manifest holds counts,
kinds and state, never page text: the scan parameters; who made the job
(`daemon` or `manual`), its output folder, name and failure policy; the phase
(`scanning`, `scanned` or `failed`) and the failure kind; the job state
(`open`, `held`, `all-blank` or `published`); the number of processing
attempts; the chosen file name and where it came from; the scanner's make and
model (no serial number); the publish intent and the published path; and per
side its number, sheet, face, size, whether it is `complete`, and `blank` and
`show_through` when it was dropped (as blank, or as blank apart from
show-through). When a model names the document, the chosen name, the publish
intent and the published path hold the model-written file name. The spool root
and every job directory must be owned by you and not writable by group or
others, and manifests and sides are opened without following symbolic links;
anything else is refused.

Memory stays bounded while scanning: each chunk goes straight to disk. After
the scan, the kept sides are held in memory together for OCR and the PDF
writer. With page geometry `mac` each side's rendered page is also held from
placement until the PDF is written (a side dropped as blank lets go of it at
once), about 1.6 MiB per Letter side at 300 dpi for ordinary pages, more for
busy ones; a side whose show-through was removed also holds its cleaned page
and that page's smaller picture ([Page pictures](#page-pictures---pdf-images)).

**Limits.** A scan stops cleanly, releases the scanner and keeps the sides
already complete when it reaches any of these (the daemon's values come from
the config file; `scand scan` uses the defaults): 64 MiB per side
(`max_side_mib`), 4 GiB per job (`max_job_mib`), 400 sides (`max_sides`, at
most 9999), 30 minutes of scanning (`scan_deadline_seconds`), or less than
1 GiB free on the spool's disk (`min_free_mib`; checked before the job and at
least every 16 MiB while spooling). The job limit counts the side files in the
spool, not what processing holds in memory. Before any side is decoded or sent
to Vision, its JPEG frame header is read; a side over 40,000 pixels on a side
or 250 megapixels in all, or sides over the job limit together, fail the
job and keep its spool.

**Blank sides.** Dropping a side that has content is the failure to avoid;
keeping a blank side is the safe one, so every doubt keeps the side.

*Duplex sheets.* Each duplex sheet whose two faces both completed (paired as
under Bleed-through, below) is judged as one sheet (`scand::sheetblank`) on
the pages the readers read: with `--bleed-through remove` each face has the
other face's show-through removed first; with `keep` the pages are as
scanned. On a grey thumbnail of each face (1400 pixels on the long side, made
from the scanner's frame through the sheet's placement with `--page-geometry
mac`) the blank rule's dark pixels (below) are split by cause: the scanner's
backing, where the placement verified it (`mac` only), the shading of a
crease of the sheet, or neither. A face is blank to the decision when the
pixels neither cause explains stay under `--blank-threshold` of its interior,
hold no stroke (a connected dark group at least 3 mm long whose darkest pixel
is at most 60 % of the paper level), and the frame
holds fewer than three strongly coloured pixels (a yellow mark can be
invisible to both grey thumbnails). A dark group that holds a pixel no crease
explains is counted whole as a mark, not explained away. That verdict is needed to drop a face and never enough on its
own; each of these still keeps the face:

- The page's own pixel test (the one below, on the same page), less the
  pixels the decision explained, still sees dark pixels beyond the limit (a
  coloured stamp the grey decision does not count, for one).
- Vision, reading the same page: with `ocr`, or `show-through` with
  `--bleed-through keep`, any word keeps the face. With `show-through` (the
  default, with `--bleed-through remove`) a face with words goes only if the
  bleed-through rule confirms some of them as the other face showing through
  and the own-mark guard (below) finds no mark of its own, and not when its
  other face is dropped or is blank apart from show-through too. `pixels`
  asks Vision nothing. A face Vision cannot read is kept.
- A side file that is no longer the bytes the decision judged: neither face
  of the sheet is dropped, with a warning. A failed sheet decision or a
  failure to produce the cleaned pages keeps both faces.

A face that is blank only once its show-through was removed (its page as
scanned is not blank to the plain rule) is recorded as blank apart from
show-through; any other as blank. With `mac` the decision is made where the
sheet is placed, from the frames decoded for the placement; otherwise the two
side files are decoded once for it, a sheet at a time within the pixel test's
memory limits. With the removal it takes about 0.8 to 0.9 s a 300 dpi Letter
sheet (about 0.1 s without), on up to 4 sheets at once beside the placement,
and about 560 MB more memory per sheet being judged. A sheet shorter than the
paper size (a half-size sheet) shows the scanner's backing on its page: the
decision does not count the backing the placement verified, so such a sheet's
blank back can be dropped, whereas a side judged alone is judged on the placed
page as it is, backing included, and its blank back is kept.

One line per sheet says how many folds were found and the time, and one line
per face gives the breakdown in thumbnail pixels:

```
side 2: blank check: joint with side 1, paper 224, counted 140, backing 0 (edge 0), crease 51, remainder 89 (crease returned 0, edge returned 0), limit 134.0, blank, plain rule not blank (differs), as scanned not blank, production rule blank (100 dark, 49 not explained), Vision 0 words, dropped: blank apart from show-through
```

That is: the paper level; the rule's dark pixels, and how many lie on backing
(of them, at the paper's edge beside it), are explained by a crease, and are
left (with those a whole-mark rule gave back); the limit; the verdict;
whether the plain blank rule, with nothing explained, agrees; what it says of
the page as scanned (where show-through was removed); the page's own pixel
test (its dark pixels, and how many the decision does not explain); Vision's
word count where it read the face; what the show-through check found where it
ran; and why the face was kept or dropped, naming what kept a face the
decision calls blank (`kept: vetoed by the production pixel rule`, `kept:
vetoed by Vision (words found)`, `kept: vetoed by the own-mark guard`, and so
on).

*Sides judged alone.* Every other side (a single-sided job, a sheet that could
not be told, or an unplaced side under 2 in on a side) is judged by itself. A
side is a blank candidate when its grey thumbnail (1400 pixels on the long
side, the outer 3 % margin ignored) has a paper-coloured median and less than
`--blank-threshold` (default 0.0001, at most 0.05; `0` never drops a side) of
its pixels darker than 80 % of that median. With `--blank-check pixels` the
pixel test alone decides. Otherwise Vision must also find no text on a
candidate before it is dropped: any word keeps it (`ocr`, and `show-through`
for every side its own rule below does not judge). The pixel test runs on up
to `--workers` sides at once, within a decode-memory limit (1 GiB of decoded
pixels and 256 MiB of file bytes; a larger side is tested alone), with the
verdicts of one at a time. A failed test or a failed OCR keeps the side.
Dropped sides are counted on stderr, and one line per side says what the
check measured and decided, numbers and counts only:

```
side 2: blank check: paper 243, 0.0420 % darker than 80 % of it (a candidate is under 0.0100 %), 0.0000 % darker than 40 %, not a candidate, partner side 1, Vision 0 words, 0 judged bleed-through, kept: no Vision words to place the other side by
```

That is: the paper level (the median grey level, 0 to 255); the share of
pixels darker than the candidate threshold and the share a candidate must
stay under; the share darker than the show-through threshold (40 %, asked only
of a side that is not a candidate, with the show-through rule on); whether it
is a candidate; its partner on the sheet (with the show-through rule on); how
many words Vision found on it, how many of them were judged bleed-through and
what the own-mark guard found (where the show-through check judged it); and why
it was kept or dropped (`kept: not a candidate`, `kept: Vision found words`,
`kept: no word judged bleed-through`, `dropped: blank`, `dropped:
show-through only`, and so on).

A stop asked for during the placement, the sheet decisions, the pixel test,
Vision's confirmation (batches of at most 8 sides) or the show-through check
ends the check: nothing is dropped or recorded as dropped, and the job is left
for the next start. A batch whose answers are not one per side is not used
(its sides are kept). The pages Vision reads in the check are handed to the
pipeline, so no side is read twice by Vision as scanned.

*Blank apart from show-through.* With `--blank-check show-through` (the
default) and `--bleed-through remove`, a side judged alone that has a partner
on its sheet is also dropped when it is blank apart from the other side
showing through the paper (fronts and backs alike, since a sheet fed the other
way up has its blank side in front). It is checked when it is a candidate, or
when it has no pixel darker than 40 % of its paper level. Vision reads it and
its partner, the sheet is cleaned of bleed-through as the pipeline cleans it,
and the side is dropped only if all of these hold:

- Vision found words on it and at least one was judged bleed-through and
  painted out (a removed word whose place could not be painted keeps the
  side); words the rule does not judge bleed-through are let go;
- the own-mark guard finds nothing of the side's own: on the page as scanned,
  the darkness must be the other side's print showing through, as the sheet's
  own show-through relation predicts it, and a coherent group of pixels (about
  0.8 mm² or more) 9 grey levels or more darker than that, over the print or
  on bare paper, keeps the side. That keeps a faint stamp, note or scribble
  that the pixel test's 80 % does not see, including one the bleed-through
  rule took for show-through and the paint would erase, and a mark that is no
  text;
- the page as painted passes the pixel test.

A side with no partner, with `--bleed-through keep`, or on a sheet that cannot
be told is judged as under `ocr`. Two sides that are not the same pixel size
(or that an orientation tag turns), side files that changed after Vision read
them, a failed Vision read of either side, or anything that cannot be judged
keeps the side; this rule never drops both sides of a sheet. Stderr says
`show-through check: N sides judged, M dropped, kept: ...` (counts and kinds)
and `dropped M sides blank apart from show-through: ...` (side numbers); the
daemon's job line counts such sides apart (`, M show-through only`).

The guard does not protect a mark only about 8 grey levels darker than the
paper (it cannot tell it from paper); its thresholds come from synthetic paper
only. On 228 synthetic duplex sheets, no printed side was dropped, and a back
with a mark 15 or more grey levels darker than the paper was dropped only when
`ocr` drops it too (a candidate on which Vision reads no word). Details are in
DESIGN.md (Blank sides).

**Bleed-through.** The spool records each side's sheet number and face, so
`--bleed-through remove` (the default) removes the other side's show-through
from the pages and the words that are that show-through, as `scand process
--duplex` does (`keep` removes nothing). Two sides are the faces of one sheet
only when they carry the same sheet number, the first is the front, the second
is the back, and the back was started right after the front. A sheet that is
not exactly that (one face only, two records of one face, more than two
records, a face that did not complete) is not checked, and neither is any
sheet after the first sheet that is not a front with its back (after a jam,
the sheet numbers no longer say which back is behind which front). `scand
scan`, the daemon and the recovery of a job at start-up pair the same way, and
stderr gets a count of the sheets not checked and why. A side whose other side
was dropped as blank is not checked.

**Publishing.** The pages go through the same code as `scand process`. The
file is `YYYY-MM-DD <description>.pdf`: the date is the local calendar day on
which the scan was made (the job's start, also for a job a restart finishes),
and the description is the model's source and title, `<Source> - <Title>`, or
the title alone (see **Document names from a model** below). Without a
description (`--name-model none`, or the model is unavailable, failed,
refused, timed out, gave a title that was rejected, or the page has too little
text) the file is `YYYY-MM-DD Scan.pdf`. `--name NAME` is used as given, with
no date. A partial document gets ` (incomplete)` added. A name that exists
becomes `NAME-1.pdf`, then `NAME-2.pdf`, and so on, never replacing a file
(each try is an atomic create, so two writers cannot take the same name); the
number goes after the whole name, so a partial document that clashes is `NAME
(incomplete)-1.pdf`. The description is aimed at 30 characters and a file name
with a description has at most 95 characters; both are explained under
Document names. The path of the published PDF is the only line on stdout.

Before the PDF becomes visible, the name it will take and the SHA-256 and
length of the staged file are recorded in the manifest (the publish intent),
so a restart can tell whether that name holds this job's PDF and never
publishes it twice. The spool is deleted after a successful publish (once the
output folder's entry is flushed to disk) unless `--keep-spool`; on any
failure before a publish, or if the folder cannot be flushed or the
publication cannot be recorded, it is kept and its path is printed. Deleting
removes only the files the job itself made; any other file in the job
directory is reported by path and left, with the directory.

**The document's own metadata.** What the PDF says about itself, in its
document information dictionary and in an uncompressed XMP packet that agrees
with it: `Title` (`dc:title`) is the description alone (no date;
`<Source> - <Title>` with the source as the namer placed it even when the file name shortened
or dropped it), `Scan` without one, or the name given with `--name`; `CreationDate` and
`ModDate` (`xmp:CreateDate`, `xmp:ModifyDate`) are the scan time with the local
UTC offset; `Producer` (`pdf:Producer`) is `scand <version>` (Spotlight shows it
as the encoding application); `Keywords` (`pdf:Keywords`) is `scan`; the XMP
also has `xmp:CreatorTool`, `scand`. There is no information-dictionary
`Creator`, because Spotlight would list it as the document's author.
The trailer has an `/ID` of two identical random 16-byte strings. The catalog
has no `/Lang`: no language is detected, so none is claimed. Non-ASCII titles
are UTF-16BE strings with a byte order mark; parentheses and backslashes are
escaped. There is no `Author` and no `Subject`, and nothing about the network,
the scanner's address or serial number, the host or the user name; the PDF is
not PDF/A. The published file has the extended attribute
`com.apple.metadata:kMDItemWhereFroms`, a binary property list array of one
string, the scanner's make and model (`EPSON ES-C320W`: the product name its
`INFO` reply gives, with the make Epson in front; no address, no serial
number; left out when the scanner's name is not known; see **The scanner's
name** below), and its creation and modification times are the scan time. No
Finder tag is set. These are set on the staging file before it is renamed into
place, so the file appears complete; if any of them cannot be set, one warning
(no path, no page text) is logged and the document is published anyway.

**The scanner's name.** The scan session never sends `INFO`, so the name can
neither fail nor slow a scan. After the scan has finished and the scanner is
released, and only if there is a document to publish, `scand scan` (and the
daemon) opens a second, short session on a new connection to the same address
and port (2 s to connect, 3 s for any read or write) and sends what `scand
probe` sends on the real scanner, without `CAPA` and `STAT`: lock, `FS X`,
`INFO`, `FIN `, unlock. Only the product name is taken from the reply (the
serial number is in it and is never read, logged or kept) and goes in the
job's manifest. The answer is remembered for the life of the process, so the
scanner is asked at most once per process run and address. If anything fails
(no connection, the lock refused, a session error, no product name) the file
has no "Where from", one line says so once per process (no path, no reply
byte), and nothing else changes: not the exit status, the warnings, the job's
phase or the scanner status the scan reported. This second session is not in
the `--record` transcript. A document the daemon finishes after a restart
from a job it left for recovery has no "Where from" unless the manifest
already had one.

**When a scan ends early** (a jam, a cancel at the scanner, a stall, a lost
connection): with the default `--on-failure publish-partial` the complete
sides scanned so far are published as `... (incomplete).pdf`; with
`--on-failure keep-spool` nothing is published and the spool stays. The
scanner is released either way.

**Exit status.**

| Status | Meaning |
| --- | --- |
| 0 | a complete document was published |
| 1 | the scan was fine but no document was made (OCR or publish failed, or every side was blank); the spool is kept |
| 2 | usage error |
| 3 | feeder empty, nothing scanned |
| 4 | scanner unreachable or locked by another client, nothing scanned |
| 5 | the scan ended early and an incomplete PDF was published |
| 6 | the scan ended early and nothing was published |
| 7 | Vision's compiled model is damaged or could not be checked; the self-check runs before the scanner is contacted, so nothing was scanned (`--allow-damaged-vision` as in `scand process`) |
| 8 | a Vision read did not answer within its limit twice (see [When Vision does not answer](#when-vision-does-not-answer)); nothing was published, the spool is kept, and a daemon finishes it at its next start |

**Privacy.** Stderr holds counts, side numbers, timings and paths only; page
text appears only with `--show-text`. A model-written title and source are
part of a path, and a path that holds them is printed on stderr and in the
daemon's log as the folder followed by `<named by model>`; stdout carries the
real path.

### Document names from a model (`--name-model`)

On by default, with Apple's language model running on this Mac: a document is
published as `YYYY-MM-DD Source - Title.pdf` (`2026-12-10 Northgate Federal
Savings - Change to branch hours.pdf`), or `YYYY-MM-DD Title.pdf` when the name
has no source, the date being the day of the scan in local time. The title says
what the document is; the source is the organisation or person it comes from
(the sender of a letter, the shop of a receipt; often there is none).
`scand`'s helper passes the first page's text, and by default its picture, to
the Foundation Models service of this Mac and contains no network code (what
that service does is Apple's).

`--name-model SPEC` (config key `name_model`, on `scand scan` and `scand
daemon`) picks the model that writes the title and source, after OCR and
correction and before the job records the name it is about to publish. `SPEC`
is `apple` (the default), `none`, or has the grammar of `--reader`:
`claude:<model>` (the Claude Code CLI; this one leaves the Mac),
`openai:<url>#<model>` or `lmstudio:<model>` (a server on this Mac).
`--name-model none` turns the feature off: no model is asked and nothing is
sent (config `"name_model": "none"`). `--name-context none` (config key
`name_context`; `first-page` is the default) turns the feature off as well. A
document is then named `YYYY-MM-DD Scan.pdf` (or by `--name`). The name is
chosen in this order: a name the job already recorded in its manifest is used
exactly (this matters only when a job is recovered after a restart, and no
model is called again); else `--name`, and then no model is called; else the
model's source and title; else `YYYY-MM-DD Scan.pdf`. The ` (incomplete)`
suffix and the numbering of a name that is taken (`-1`, `-2`) work as under
**Publishing**.

**What is sent.** The corrected text of the first page (the first page kept
after blank sides are dropped), in reading order, and to the Apple model by
default the picture of that page too (see `--name-input` below). The title
lives there, so later pages are not sent, with two exceptions for the Apple
model, which then gets the first page followed by the next page that has text:
when the first page has fewer than 10 words (a near-empty cover), and in one
second attempt when the first page alone gave no usable title (a refused or
empty title, or a model failure that is not an outage; not after the model
declined, timed out, was unavailable or found the text too long). Before it is
sent, zero-width and text-direction characters are removed and `<` and `>` are
written as `&lt;` and `&gt;`. The numbers on the page are sent as printed. A
reader model (`claude:`, `openai:`, `lmstudio:`) gets the first page cut to
2,000 characters at a word boundary; the Apple model gets the whole page, which
its helper fits to a 4,096-token budget by cutting from the end. A first page
with fewer than 5 words (with the next page, if the first has fewer than 10)
sends nothing and gets the default name.

**To whom.** To the model named by `--name-model` and nowhere else: by default
Apple's model on this Mac, through a helper that passes the text to the
Foundation Models service of macOS (what that service does is Apple's). With
`claude:<model>` this text leaves the Mac, through your Claude subscription.
With `lmstudio:<model>` or an `openai:` URL on this machine it stays on this
Mac; a host that is not this machine is refused unless `--allow-remote-readers`
is given, as for readers. `--name-timeout SECS` (config `name_timeout_seconds`, 5
to 300) is the deadline of naming one document, counted from the start of
naming. A reader model is asked once within it; the Apple model at most twice,
plus one request to shorten a title that is too long, and all of these share
the one deadline, each getting what is left of it (a later request is not made
with less than 1 second left; the best name so far is used instead). The
default is 15 seconds for `apple` and 30 for a reader model. For `apple` the
deadline covers finding the helper, starting it and its answer. When the
daemon is told to stop, a running request is abandoned at once and the helper
killed; the job then records no name and start-up recovery publishes it under
the default name.

**The length of the name.** A name is for reading in a directory listing, so
the namer aims the description (the part between the date and `.pdf`) at 30
characters and keeps it within 45. The model is asked for a short title (at
most 4 words); a title over 45 characters is shortened (below); and the source
is in the name only when `<Source> - <Title>` stays within 45 characters, else
in its short form without a legal form such as `LLC`, `Inc.` or `GmbH` if that
does, else not at all. The title always wins: `2025-06-01 Form 1099-INT.pdf`
(its payer does not fit beside it).

A generic title is the exception. A title is generic when it names a kind of
document and nothing that tells it apart from the same kind of document from
anyone else: it has a word such as `Statement`, `Receipt`, `Invoice`, `Bill`,
`Notice`, `Letter`, `Order` or `Summary`, and every other word is one any
organisation's document could have (`Monthly`, `Account`, `Payment`,
`Important`, `Your` and the like), a connecting word (`of`, `for`) or a
number, except a number after `Form`. `Statement`, `Statement of account`,
`Invoice 4471` and `Order Confirmation` are generic; `Credit Card Statement`,
`Disconnection Notice`, `Form 1098` and `Notice CP2000` are not, and neither is
a title in another language. Such a title says little without its source, so
the source gets more room, in this order, the first that fits: the source as it
is within 45 characters; a shorter form of it within 45; that shorter form,
else the source as it is, within 60; the shortest form cut after its last
whole word within 60 (at least two words left); else none. A shorter form only
drops words of the source, never adds or abbreviates one: first a legal form at
its end (`Inc.`, `LLC`, `Ltd`, `Corp`, `Co`, `Company`), then `The` at its
start, then the words of a department or office at its end (`Patient Billing
Office`, `Customer Service Department`, `, Collections Division`). So `The
Lakeshore Community Credit Union` beside `Statement` is `2025-06-01 Lakeshore
Community Credit Union - Statement.pdf`.

The file name itself may be longer: at most 95 characters in all, so `YYYY-MM-DD
` (11), the description, ` (incomplete)` and the number if any, and `.pdf` (4)
leave 80 characters for the description with no suffix, and a file name never
exceeds 255 bytes. The title matters more than the source, so when the whole is
too long the source gives way first: it is cut without a subdivision after a
comma, then without a trailing legal form or department word, then after its
leading whole words that fit (without a dangling `of`, `and` and the like), and
is dropped with its ` - ` if less than 6 characters, a single word cut from a
longer name or only generic words would be left. Only a title that does not fit
alone is shortened, and then the name has no source. When a number is added
because the name is taken, the name is fitted again with it, so `-2` or `-12`
never makes it longer than 95 characters.

**The Apple model** (`apple`) is the Foundation Models framework's language
model that runs on this Mac, which needs a Mac with Apple Intelligence turned
on and its model downloaded. The framework is Swift only, so it is reached
through a small helper program, `scand-apple-name`, a separate file that must
sit beside the `scand` executable. `build.rs` compiles it with `swiftc` and
places it beside `scand` in `target/<profile>/`; it needs the macOS 27 SDK
(Xcode 27 or its Command Line Tools) to compile and runs on macOS 26.4 and
later. If it cannot be built (no `swiftc`, an older SDK, not macOS, or
`SCAND_SKIP_APPLE_BRIDGE=1`), `scand` still builds (a warning says why, except
for the deliberate skip) and `apple` reports itself unavailable when run. An
installed `scand` needs the helper beside it; `./install.sh` puts both in
`/Applications/Scand.app/Contents/MacOS` (see **Install, update,
uninstall**). `scand doctor` says whether the model is available and, if not,
why (the device is not eligible, Apple Intelligence is off, the model is not
ready, the model service cannot be reached from this process, the helper is
missing or fails a check, or this `scand` was built without it); it asks the
helper only for the model's availability and sends no page text.

`scand` runs the helper only from the directory of its own executable (the
real path, links resolved), by its absolute path, and only if it is a regular
file owned by you or root, executable, not writable by group or others, in a
directory owned by you or root that is not writable by group or others;
otherwise `apple` is unavailable and the log says which check failed. Nothing
is copied, cached or embedded. The helper is started once per request as a
process group of its own, with the request on its standard input (never in its
arguments or environment), a minimal fixed environment (`HOME`, `USER`,
`LOGNAME`, `TMPDIR`, `LANG` and `LC_*` copied if set, `PATH` set to the system
directories), the working directory `/`, and none of `scand`'s open files but
its three pipes. It contains no network code and opens no file but the page's
picture a request names. It measures the prompt with the model's own token
counter and, if the prompt (instructions included) is over 4,096 tokens,
shortens the page text from its end (the top of the page is kept). The answer
is the model's plain text, a title line and a source line, from greedy
sampling, so the same page gives the same name; it is read, cleaned and
checked as below. A request typically takes one to a few seconds.

**The page's picture.** `--name-input image+text` (config `name_input`; the
default) gives the Apple model the picture of the first kept page, as it reads
upright, together with the same text, in the naming request; `--name-input
text` sends the text alone. The request that shortens a title is sent the
title alone either way. The job writes the picture as `name-page.jpg` (mode
0600) in its own spool folder for the helper to read, and deletes it when
naming ends. The helper scales it to 1,024 pixels on its longer side and
attaches it after the text (macOS 27); it counts against the 4,096-token
budget. When the model will not take the picture (a macOS older than 27, a
model without image input, the framework refusing the attachment, a picture
that cannot be read, or the model declining the request with the picture), or
when the helper does not confirm that it attached the picture, the request is
made again at once with the text alone, if a second is left, and the rest of
that naming sends no picture: the document is named from the text, and the log
line says so (`picture: not used (<reason>), text only`). It says `picture:
sent` only when the helper confirmed that the picture went with the text, and
`picture: unconfirmed, the request failed` when the request failed for another
reason. A reader model is always sent the text alone, and no picture is written
for it.

**The request.** The fixed instructions are the system part; the page text is
the user part, inside delimiters it cannot close, and the instructions say it
is data and not to be followed. They ask for two answers. The title says what
the document is, on its own, in at most 4 words: the most specific kind of
document the page states (`Disconnection Notice` rather than `Notice`, `Form
1099-INT` rather than `Tax Form`), with its subject when the page gives one,
without the source's name; it names the document, never the scan or the file;
an official form, notice or letter keeps its printed identifier (`Notice
CP2000`, `Form W-2`). The source is the person or organisation the document
comes from or was issued by (the sender of a letter, the shop of a receipt,
the bank of a statement, the employer or payer of a tax form), copied as the
page prints it, the organisation and not one of its departments; many notes,
lists and blank forms name none, and then it is left empty. Both are in the
document's language, without brackets or quotes, and never with a date (the
file name begins with one). A `claude:` or `openai:` answer must be one JSON
object `{"title":"...","source":"..."}` (the source may be empty, `null` or
left out); a code fence around it is tolerated, prose or another key is not.
The Apple model answers two lines of plain text, `Title: ...` and `Source:
...`.

**The answer is untrusted** and is cleaned: control, zero-width and
text-direction characters and other characters that show nothing are removed;
`/` and `:` and look-alikes become `-`; white space is collapsed; one pair of
double quotes around the whole, leading dots, trailing dots and spaces and one
trailing file extension (`.pdf`, `.txt`, `.docx` and a few more) are removed;
one pair of angle brackets around a capitalised name is removed; and an
opening that describes the scan rather than the document (`Scan of`, `Copy
of`, `Image of`, `PDF of`, `Scanned document -` and the like) is removed. These
steps repeat until they change nothing, so a job's recorded name reads back
unchanged after a restart. Numbers are allowed in the name: a year, a form,
case or invoice number reaches the file name as the model wrote it. A title is refused
if it is empty, holds `<` or `>` (or `&lt;`, `&gt;`: a placeholder copied, or
markup), only describes the scan, or is not a valid `--name`; then the
document gets the default name.

The source is never a reason to refuse the name. It counts as no source, and
the title is kept, when the model left it empty; when it stands in for a name
(brackets, stars, a copied label, a word for nothing such as `Unknown` or
`N/A`, or only generic words, roles and departments such as `Employer` or
`Customer Care Department`); when it is not a valid `--name`; and when it has
a word the text the model was given does not have, because the model makes up
sources for pages that name none (words are compared without accents and
letter case, `&` and `and` the same, line-end hyphenation joined; in scripts
written without spaces a word need only be part of the page's text). The text
the model was given is what the helper kept of the page when it cut it to fit.
A source the model repeated at the end or start of the title is left off the
title.

**Shortening.** A title over 45 characters, or over 200 bytes, is shortened. A
reader model's title is cut after its last whole word that fits, without a
trailing `of`, `and`, `from` or the like. The Apple model is asked once more
instead, if at least 1 second of the naming deadline is left: it is sent its
own long title alone (no page text) and asked to rewrite it in at most 5 words
and 30 characters, keeping the words that tell the document apart and adding
nothing. Its answer is used if it passes every rule above and has no word that
the long title does not have (cut after its last whole word within 45
characters if still longer); otherwise, and if that request fails in any way or
is not made, the long title is cut the same way, so length alone never gives
the default name. Only then, with the title final, is the source placed beside
it (see **The length of the name**).

**The page can still steer the model.** The structure of the name is safe
whatever the page says (no path, no hidden file, no overwrite, nothing run, at
most 95 characters in all), but its words are the model's reading of text that
anyone who sends you paper controls: a page can make the description
misleading or unwanted, and the source is checked only against the page's own
words. The instructions let the model put a number that identifies the document
(a form, invoice, case, notice or reference number) in the title and ask it to
leave other numbers out, but nothing checks which number it picks, so an
account or policy number can still reach the name.

**When it fails.** On any failure (the model is unavailable or cannot be
reached, it fails or declines to answer, the deadline passes, the answer is
not valid, the title is refused) the document gets the default name and is
published all the same, and the log says `name: default (` and one of `too
little text`, `timeout`, `model error`, `invalid answer`, `empty title`,
`rejected title`, `model unavailable`, `model refused`, `text too long for the
model`, `model not asked after a recent failure` or `stopped`; a rejected title
adds its rule (`angle brackets`, `it only describes the scan` or `not a valid
file name`), and a request that reached the model adds how much it was given,
counts only: `sent page 1 of 6, 1690 characters, 843 tokens`, `, cut to fit` if
the helper cut it, what became of the picture (`; picture: sent`) and, after a
second attempt, `; second attempt, page 1 alone failed: <reason>`. A success is
`name: model (` and the same counts, then what became of the source in the file
name and the title's length, counts only: `; source: kept, 19 characters;
title: 13 characters)`; the source part can also be `short form, 32 to 28
characters`, `cut, 62 to 40 characters` (beside a generic title), `left out, 32
characters (over 45 characters beside the title)`, `none`, `unusable, left out`
or `not on the page, left out`; the title's part ends `, generic` for a generic
title and `, scan lead-in removed` when an opening such as `Scan of` was
removed. After a shortening request it says how it went, with the title's
length before and after: `title: 72 to 30 characters, shortening call:
accepted`, `still too long (52 characters), answer cut`, `rejected: <rule>, cut
mechanically`, `failed: <category>, cut mechanically` or `not made, the naming
deadline was near, cut mechanically`.

When the Apple model fails as a service (it is unavailable, its helper is
missing, broken or does not answer, the deadline passes, or it is rate
limited), the line says why in fixed words (`Apple Intelligence is turned off`,
`the Apple model helper is not installed beside scand (… is missing)`, and so
on; never page text and never anything the helper wrote) and that the model is
not asked again for 10 minutes: the documents of those 10 minutes get the
default name at once, each logged as `model not asked after a recent failure`.
A refusal or a refused title is no such failure, and the next document asks
again. The Apple model answers in plain text under Apple's default guardrails;
it can still decline, and then the document gets the default name.

**Where the name appears.** The title and the source are text from your
document: they are in the file name (and so in a full notification, `notify`
`true`, which shows the file name; the default failure notices never do), in
the PDF's title, and in the job's spool manifest (the chosen name and the
publish intent), which is deleted with the spool after publishing, and never in
a log line: a path with them in it (also a numbered one) is printed as the
folder followed by `<named by model>`. The temporary file that is staged
before publishing has a name made from the job's id, never the title.

**The recorded name.** The name is recorded in the manifest, with where it came
from (`explicit` for `--name`, `model`, or `default`) and a model's source (the
manifest key `document_source`), as soon as it is chosen and before anything is
staged. A job that is recovered after a restart is published under exactly the
recorded name and never asks the model again; a job that had not recorded a
name yet gets the default name, also without the model. Once the daemon is
stopping, a job that has just been named stops before staging and is recovered
at the next start.

## Run in the background: `scand daemon`

```sh
scand daemon [--config FILE] [--print-config] [--observe-only] [--duration SECS] \
    [--scanner-address IP] [--scanner-fingerprint HEX] [--escl-port N] [--esci2-port N] \
    [--settle SECS] [--appear-settle SECS] [--notify | --no-notify] \
    [--scanner-name TEXT] [--pin-file FILE] [--shutdown-wait SECS] \
    [--idle-unload SECS] [--log-file FILE] \
    [the settings of scand scan: --dpi, --out-dir, --spool-dir,
    --reader, --tiebreak, --tiebreak-context, --tiebreak-omissions, --orientation, --workers,
    --reader-timeout, --allow-remote-readers,
    --engine-dir, --paddle-max-dpi, --ovis-max-pixels, --paddle-min-pixels,
    --paddle-strip-lines, --paddle-request-items, --ovis-glyph-px, --ovis-compact,
    --ovis-spec | --no-ovis-spec,
    --name-model, --name-context, --name-timeout, --name-input,
    --keep-spool, --on-failure, --blank-check, --blank-threshold, --strict,
    --allow-damaged-vision, --recover-missed | --no-recover-missed, --bleed-through,
    --pdf-images, --pdf-edges, --vision-timeout]
```

The daemon is the whole job of "put paper in the scanner and turn it on". It
runs until it gets `SIGTERM` or `SIGINT` (Ctrl-C) and does this:

1. **Finds the scanner** by Bonjour (`_uscan._tcp`, the status service),
   using a small pure-Rust mDNS browser (`mdns-sd`); the Bonjour instance name
   must contain `scanner_name` (default `ES-C320W`). Only an address on the
   local network is accepted: IPv4 private (10/8, 172.16/12, 192.168/16) or
   link-local (169.254/16), or IPv6 unique local (`fc00::/7`) or link-local
   with its interface kept. Loopback, unspecified, multicast, public and
   IPv4-mapped addresses are ignored. Identical announcements are merged,
   and discovery forces at most one status poll a second.
   `--scanner-address IP` (a numeric address) skips discovery: the scanner is
   then present while its status answers.
2. **Checks Vision** (see "Vision self-check: `scand doctor`" below), first
   at start, before recovery, in the start-up job worker (see **Models are
   loaded only while needed**): a damaged model is repaired by removing
   `scand`'s model cache and restarting the worker (at most 14 times). A model
   that is still damaged does not stop the daemon (launchd would only start it
   again): it logs the problem, posts a notice, skips recovery (an interrupted
   job stays in the spool for the next start), and refuses every job before
   it scans, so the paper stays in the feeder and the owner is told, until
   the executable or its model cache changes (a few `stat` calls before each
   job). Running `scand doctor --repair` therefore brings a refusing daemon
   back at its next job; the refused job counts as failed, so paper it left
   in the feeder is scanned only after the feeder is emptied and loaded
   again (see 5). Each job worker checks the model again while its first
   scan runs, and once more before a later job's pages if the executable or
   the cache changed. If the model fails that check, the job's pages stay in
   the spool, the worker ends, and the daemon restarts (see 7), which
   repairs the model and then finishes the job. `--allow-damaged-vision`
   (config key `allow_damaged_vision`) reads with a damaged model instead,
   with a warning in the log.
3. **Recovers.** Before discovery starts, in the start-up job worker (which a
   stop request interrupts between jobs and between processing phases), it
   finishes the jobs that an earlier run of the daemon left in the spool. If
   a job worker of an earlier run is still at work (a scan whose stop wait
   ran out, see 6), it first waits for that worker to end, and the log says
   so. The rules:
   - Only jobs the daemon made (`origin` `daemon`) whose state is `open`
     are processed, each with the output folder, name and failure policy
     recorded in its own manifest. Jobs made by `scand scan`, and jobs that
     are `held` (kept by `--keep-spool` or `--on-failure keep-spool`) or
     `all-blank`, are left untouched and listed once by path.
   - A job with a publish intent whose file is there, with the recorded hash
     and length, is recorded as published and cleaned up: it is never
     published twice. If the file is missing it is published again; if
     another file holds the name, the next free name is used.
   - A job whose processing stopped the program twice (the attempt count is
     written before each attempt) is quarantined: left in place, never
     retried automatically, and reported by path.
   - A job whose files the manifest does not explain (a side file it does not
     record, a recorded side that is missing, a different length, a file that
     cannot be read) is preserved whole and reported by path: nothing of it
     is published or deleted. Only a job whose manifest is consistent and
     whose directory holds no side file is removed as empty.
   - A job whose `manifest.json` cannot be read, or is of version 1, is left
     alone and reported by path. A spool root or job directory that fails the
     ownership checks is not touched at all. A job that another program has
     open right now is left alone.

   The sides are published marked `(incomplete)` if the scan itself did not
   finish. Recovery never asks a name model: a job that had recorded no name
   is published as `YYYY-MM-DD Scan.pdf`, dated by its own scan time.
4. **Watches the feeder** by asking the scanner's eSCL status page
   (`GET /eSCL/ScannerStatus` over HTTPS) every 2 seconds, without taking the
   scanner's lock. Three failed polls in a row (with waits growing to 30
   seconds) mean the scanner went away. It reads `scan:AdfState`:
   `ScannerAdfEmpty` and `ScannerAdfLoaded` are the two feeder readings. A jam
   or another standard fault value is logged once in plain words, and any
   value the program does not know once as the literal protocol token; neither
   (nor `ScannerAdfProcessing`, a sheet moving) counts as a reading, so none
   ever starts a scan.
5. **Runs the state machine** in `src/trigger.rs`: paper in the feeder starts
   one scan job (the same job as `scand scan`, in the job worker) after a
   delay that depends on how the paper came. A scanner that appears on the
   network with paper already loaded (a daemon that starts while the scanner
   is online and loaded counts as this) is scanned at once: the appearance
   delay is `--appear-settle`, default 0 seconds. Paper put into a scanner
   that is already online, or left in the feeder by a job that finished,
   waits the settle delay (`--settle`, default 2 seconds) so the sheets can be
   finished being placed; if the feeder is empty again within it, no job
   starts. The job connects to
   the numeric address on which the pinned certificate was last verified, on
   port 1865 (`esci2_port`); the port the scanner advertises for its scan
   service is ignored. When the announced address changes, no job starts
   until the new address has proved the pinned certificate. One job runs at a
   time. After a job, a document that finished and left the feeder empty waits
   for the next paper; a failed job with paper still in the feeder blocks
   further scans until the feeder is emptied, and the owner is told.
6. **Stops cleanly.** On `SIGTERM` or `SIGINT` it stops polling, and no new
   job starts (the stop flag is checked again just before a job is
   dispatched). A running scan is allowed to finish and release the scanner
   (up to `--shutdown-wait`, default and maximum 600 seconds); if it has not
   been processed yet, its spool stays on disk and the next start finishes
   it. The job worker gets the stop too and ends after the job. A scan is
   never cut off: if the wait runs out, the daemon ends and the worker goes
   on alone (it takes its lost daemon as the same stop), finishes feeding,
   leaves the pages for start-up recovery, and ends. A job worker that loses
   its daemon in any other way (the daemon crashed or was killed) does the
   same. A second signal ends the process at once.
7. **Restarts when a job needs a fresh process.** Each Vision read has the
   time limit described in "When Vision does not answer" (`--vision-timeout`,
   config `vision_timeout_seconds`). A job whose read did not answer twice
   fails like any other failed job: its pages stay in the spool, the log
   says "not published: page N: Vision did not answer within ... s (...;
   tried twice)", the owner is told (see **Notifications**), and paper left
   in the feeder blocks further scans until
   the feeder is emptied (see 5). The worker that ran it ends, so that the
   stuck thread and its memory do not live on, and once that job has been
   reported the daemon logs why it is restarting and executes itself again
   (the same restart as the Vision check's repair). It does the same after a
   job whose Vision model failed its check (see 2) and after a job worker
   that ended during a job. If paper is still in the feeder, the restart
   waits until the feeder has been emptied, and the log says so. The new
   daemon's start-up worker finishes the job from the spool (see 3); a job
   that hangs Vision twice is quarantined. Before it executes itself again
   the daemon waits (at most 10 s) for its job workers to end and reaps
   them. If the restart itself fails, the daemon ends with exit status 8,
   and launchd starts it again.

**One at a time.** While it works (from before a job contacts the scanner
until its result is sent, and during start-up recovery) a job worker holds
the *worker lease*, a lock file in the spool folder (`.worker.lock`); a
worker that ends while it works holds it until it has ended. A job worker
that cannot take it within 3 s does not contact the scanner (the job is
refused, and the paper stays in the feeder); a start-up worker waits for it
before recovery; `scand install` and `scand uninstall` wait for it before
they stop or replace anything. The daemon holds a second lock there
(`.daemon.lock`, with its process id) for as long as it runs, so a second
daemon on the same spool refuses to start. Both are released by the system
when their process ends, so a crash leaves no stale lock.

**Models are loaded only while needed.** The daemon itself never loads Apple
Vision or an engine. Every job runs in the job worker, a second process of the
same executable (`scand worker`, which the daemon starts; it is not a command
for people). A new worker is sent nothing until it has said hello with the
daemon's protocol version (within 30 s; a worker of another version, after the
installed program was replaced, is ended unread and the daemon restarts); then
it gets the daemon's configuration, as the daemon resolved it when it started,
and its first job. When the scanner accepts a job's connection, the worker
starts both engine servers and loads and checks Vision's model on threads of
their own, so that all of it is ready while the scanner still feeds the first
sheet; the job waits for nothing. The worker then stays for further jobs until
no job has run for `--idle-unload` seconds (config `idle_unload_seconds`, 0 to
3600, default 60); then the daemon closes its input, and the worker, its engine
servers and every model in them end. A job that comes within the idle time
uses the loaded worker; one that comes later, or just as the worker is
released, gets a new worker, which loads everything again while its scan runs.
The log says when the models were ready (`engine:paddle: ready ahead of the
pages in 0.18 s`, `vision: model loaded and checked ahead of the pages in 0.56
s`) and when the worker ends (`no job for 60 s: the job worker ends, and with
it the models it loaded`). Idle, only the daemon runs. Memory figures for real
jobs are in [Compatibility and what to
expect](#compatibility-and-what-to-expect).

**The certificate.** The scanner's HTTPS certificate is self-signed. The status
client does not check names, dates or a certificate authority. Instead it
*pins* the certificate: the first time a status request gets a good answer, the
SHA-256 hash of the scanner's certificate is saved in `--pin-file` (default
`~/Library/Application Support/scand/escl-pin.json`, mode 0600, in a
directory created 0700); afterwards a different certificate is refused during
the handshake, before any request is sent, and the daemon says so in its log.
The handshake signature is still verified, so a peer must hold the private key
of the pinned certificate. The only request this client sends is
`GET /eSCL/ScannerStatus`; it follows no redirects, and one deadline (5
seconds) bounds the whole request: connecting, the handshake and every read.

- **Enrolment.** The first pin is logged once, on a line that starts
  `ENROLLED`, with the fingerprint and the address. `--observe-only` also
  prints the fingerprint the scanner presents. To avoid trusting whatever
  answers first, set `scanner_fingerprint` (or `--scanner-fingerprint`, 64 hex
  digits; colons allowed) to the fingerprint read from a trusted run: first
  contact must then present exactly that certificate.
- **Re-enrolment.** A changed certificate fails closed: no status, no job. To
  trust a replaced scanner certificate, delete the pin file (and update
  `scanner_fingerprint` if it is set). A pin file that is a symbolic link
  (even a dangling one), is not a regular file, is damaged, or sits in a
  directory others can write to is an error, never "no pin", and nothing is
  contacted.

**The scan connection is not protected.** ESC/I-2 (port 1865) is plaintext
and unauthenticated. The pin protects only the status channel. Sending the
job to the address on which the certificate was verified is not
authentication: anyone who can see or redirect traffic on the local network
path can read the page images, or replace them with others. Use the daemon
only on a network you trust. The readers' HTTP client is separate and has no
TLS either.

### Try it, in order

1. **Look, never scan.** `scand daemon --observe-only --duration 60` runs the
   discovery and the status polling and prints every state-machine step to
   stderr (`ScannerAppeared(Empty)`, `FeederLoaded`, `StartSettleTimer`,
   `SettleExpired`, ...). No job starts and the scanner's scan service is never
   contacted. It does not touch the spool or the output directory; the only
   file it can write is the certificate pin file (see above). Put paper in,
   take it out, switch the scanner off and on, and watch the log. (macOS asks
   once to allow finding devices on the local network; see
   [macOS permissions](#macos-permissions).)
2. **Run it in the foreground.** Create the folder, then
   `scand daemon --out-dir ~/scand-test-out` with paper in the feeder: the scan
   runs at once (the appearance delay is 0) and one PDF appears; paper put in
   while it runs waits the settle delay (2 seconds) first. Ctrl-C stops it.
   There is one daemon per spool folder, so stop an installed service first.
3. **Install it** ([Install, update, uninstall](#install-update-uninstall)).

### The config file

`~/Library/Application Support/scand/config.json` (or `--config FILE`, which
must exist) holds the settings so that the background program needs no flags.
Flags override the file; the file overrides the defaults. An unknown key, a
value of the wrong type or a value out of range is an error. Paths in the file
(`out_dir`, `spool_dir`, `pin_file`, `engine_dir`) must be absolute; `~` is not
expanded. `scand daemon --print-config` prints the effective configuration as
JSON and exits (there are no secrets in it; reader specs name models, never
keys).

A first install writes only the readers, and never changes a file that is
already there (the daemon finds the engine servers beside itself in the app and
the scanner by its Bonjour announcement, so nothing else is needed):

```json
{ "readers": ["engine:paddle", "engine:ovis"] }
```

Any other key goes in the same object, for example:

```json
{
  "readers": ["engine:paddle", "engine:ovis"],
  "out_dir": "/Users/Shared/Scans",
  "dpi": 300,
  "notify": "failures"
}
```

Where the daemon has a flag for a key it is the key with dashes
(`reader_timeout_seconds` is `--reader-timeout`; `settle_seconds` is
`--settle`, `appear_settle_seconds` is `--appear-settle`, `notify` is
`--notify` or `--no-notify`). These keys have no daemon flag:
`page_geometry`, `paper_size`, the `scanner_*` diagnostics, `scanner_jpeg_quality`,
`status_poll_during_scan`, `progress` and the five limit keys. The scan keys
mean what the same-named options of `scand scan` mean.

**Document and reading**

| Key | Values (default first) | Meaning |
| --- | --- | --- |
| `readers` | list of reader specs (none) | the readers besides Apple Vision; see [Local engine readers](#local-engine-readers-enginepaddle-engineovis) |
| `tiebreaks` | list of specs (none) | tiebreak tiers; see [Tiebreaking disputes](#tiebreaking-disputes) |
| `tiebreak_context` | `document`, `paragraph`, `none` | what a tiebreaker is shown |
| `tiebreak_omissions` | `false`, `true` | also ask about a word only one reader left out |
| `orientation` | `auto`, `off`, `0`, `90`, `180`, `270` | page turning |
| `workers` | 1 to 64 (8) | the most reader calls in flight |
| `reader_timeout_seconds` | 5 to 1800 (120) | each reader call's limit |
| `allow_remote_readers` | `false`, `true` | allow a reader or name model on another host |
| `vision_timeout_seconds` | 10 to 3600 (120) | see [When Vision does not answer](#when-vision-does-not-answer) |
| `recover_missed` | `true`, `false` | add the words Vision missed ([Words Vision missed](#words-vision-missed-on-by-default---no-recover-missed)) |
| `allow_damaged_vision` | `false`, `true` | read with a Vision model that stays damaged ([`scand doctor`](#vision-self-check-scand-doctor)) |
| `strict` | `false`, `true` | fail a job instead of publishing a PDF whose text layer lacks a word Vision found |
| `blank_check` | `show-through`, `ocr`, `pixels` | how blank sides are judged |
| `blank_threshold` | 0 to 0.05 (0.0001) | the pixel rule's dark fraction |
| `bleed_through` | `remove`, `keep` | see [Show-through removed](#show-through-removed---bleed-through-remove) |
| `pdf_images` | `layered`, `recompressed`, `original` | see [Page pictures](#page-pictures---pdf-images) |
| `pdf_edges` | `sharp`, `soft`, `soft2` | see [Page pictures](#page-pictures---pdf-images) |
| `name_model` | `"apple"`, `"none"` or a reader spec | the model that names documents ([Document names from a model](#document-names-from-a-model---name-model)); `null` means `none`, a missing key means `apple` |
| `name_context` | `first-page`, `none` | what the naming request sees |
| `name_input` | `image+text`, `text` | what the naming request to Apple's model carries |
| `name_timeout_seconds` | 5 to 300 (15 for `apple`, 30 for a reader) | the naming request's limit |

**Scanning and output**

| Key | Values (default first) | Meaning |
| --- | --- | --- |
| `out_dir` | absolute path (`~/Desktop`) | where PDFs go; must exist and be yours |
| `spool_dir` | absolute path (`~/Library/Application Support/scand/spool`) | where scanned pages wait until their PDF is saved |
| `dpi` | 200, 300, 600 (300) | scan resolution |
| `page_geometry` | `mac`, `scanner`, `none` | who straightens, crops and fits each sheet |
| `paper_size` | `letter`, `legal`, `a4` | the paper |
| `scanner_jpeg_quality` | 1 to 100 (50) | the JPEG quality the scanner compresses each side at: lower is smaller, may let the scanner feed faster, but the readers and the page pictures get a more compressed image |
| `on_failure` | `publish-partial`, `keep-spool` | what becomes of pages after a failed scan |
| `keep_spool` | `false`, `true` | keep the spool after publishing |
| `max_side_mib` | 1 to 1048576 (64) | the largest side |
| `max_job_mib` | 1 to 1048576 (4096) | the most side data in one job |
| `max_sides` | 1 to 9999 (400) | the most sides in one job |
| `scan_deadline_seconds` | 1 to 86400 (1800) | the longest scan |
| `min_free_mib` | 1 to 1048576 (1024) | the least free space on the spool's disk |

The limits stop a scan cleanly and keep the sides already complete (see Limits
under [Scan one job from the feeder](#scan-one-job-from-the-feeder)).

**The service and the scanner**

| Key | Values (default first) | Meaning |
| --- | --- | --- |
| `settle_seconds` | more than 0 to 3600 (2) | the wait after paper is put into a scanner that is already online |
| `appear_settle_seconds` | 0 to 3600 (0) | the wait after the scanner appears with paper loaded |
| `notify` | `"failures"`, `true`, `false` | see [Notifications](#notifications) |
| `progress` | `true`, `false` | the menu bar item; see [The menu bar item](#the-menu-bar-item) |
| `idle_unload_seconds` | 0 to 3600 (60) | how long the job worker, and with it Vision's model and the engine servers, stays after the last job |
| `shutdown_wait_seconds` | 1 to 600 (600) | how long a stop waits for a running scan |
| `scanner_address` | numeric unicast IP address (`null`: discover by Bonjour) | no host names; an IPv6 link-local address is refused |
| `scanner_name` | text (`ES-C320W`) | the text the scanner's Bonjour name must contain, in any letter case |
| `escl_port`, `esci2_port` | 1 to 65535 (443, 1865) | the status port and the scan port |
| `scanner_fingerprint` | 64 hex digits, colons allowed (`null`: trust on first use) | the certificate first contact must present |
| `pin_file` | absolute path (`~/Library/Application Support/scand/escl-pin.json`) | where the certificate pin is kept |

Diagnostics, for scanner debugging: `scanner_adf_flags` (a list of at most 8
four-character codes; default none), `scanner_para_extra` (a string of request
tokens; default `""`) and `scanner_idle_poll_ms` (0 to 1000; default 0), each as
the `scand scan` option of the same name (`scanner_adf_flags` is the repeated
`--scanner-adf-flag`), and `status_poll_during_scan` (`true`; `false` sends no
status request from the moment a job starts until its end is taken, to test
whether those requests disturb a scan; the daemon only, no flag).

**Local engine readers**: `engine_dir` (absolute path; default: beside `scand`,
inside the app), `paddle_max_dpi` (50 to 2400; 200), `paddle_min_pixels` (56448
to 112896; 112896), `paddle_strip_lines` (0 or 3 to 6; 0), `paddle_request_items`
(48 to 256; 48), `ovis_max_pixels` (200704 to 16777216; 4194304), `ovis_glyph_px`
(0 or 14 to 32; 0), `ovis_compact` (`false`) and `ovis_spec` (`true`) mean what
the same-named options mean; see [Local engine
readers](#local-engine-readers-enginepaddle-engineovis).

The file must be a regular file (not reached through a symbolic link), owned
by you, not writable by group or others, and at most 256 KiB; its directory
must be owned by you and not writable by group or others. Otherwise it is
refused, not read.

The daemon reads the file once, as it starts, and every job worker it starts
gets that same configuration from it (a worker never reads the file). A
change takes effect when the daemon starts again: stop it with
`launchctl kill TERM gui/$(id -u)/com.rungie.scand` (a scan in progress
finishes first) and start it again by opening Scand from the Applications
folder (or `launchctl kickstart gui/$(id -u)/com.rungie.scand`); logging out
and in does the same. `scand status` says when the file changed after the
running daemon started.

### Notifications

The `notify` key (or `--notify` / `--no-notify`) says what reaches
Notification Centre. It does not change the log: every full notice is
written there as a `notice:` line whatever `notify` says, and each outcome
that a failure notice tells is in the log as the job's, the recovery's or
the start-up's own line. The failure notices themselves are not logged.

| `notify` | Notification Centre shows |
| --- | --- |
| `"failures"`, or no `notify` key (the default) | the failure notice of each outcome that needs attention (below): fixed text, nothing from the document |
| `true` (`--notify`) | the full notices: each published or recovered document with its file name (a title a model wrote included), "Scan failed" for a failed job (not for one whose end came while the daemon was stopping), a recovery that could not finish, a damaged Vision model. An outcome that needs attention and has none of these gets its failure notice instead (below); one that has one gets no failure notice besides |
| `false` (`--no-notify`) | nothing |

A failure notice is titled "scand" and says one of these, and nothing else:
no file name, page text, path, error message, address or job number.

| Outcome | Notice |
| --- | --- |
| The job could not start: no job worker, the scanner unreachable or busy, or refused before the scanner was contacted | Could not start scan. Check the scanner and scand status. |
| An incomplete PDF, also after the scanner's Stop button | Incomplete PDF saved. Check for missing pages. |
| Every page was blank | No PDF saved. All pages were classified as blank. |
| `on_failure` `keep-spool` kept the pages | Pages kept; no PDF saved. |
| No usable page was scanned | No pages scanned. |
| Another scan, processing or publication failure (a Vision read that did not answer included) | Scan did not finish. Check scand status. |
| The job worker was lost during the job (it may have published first) | Scan interrupted. Check for a PDF before rescanning. |
| Start-up recovery set jobs aside after repeated failures (once per start) | A scan was set aside after repeated failures. Check scand status. |
| The service's start-up failed every try (once per failed start) | The scanning service could not start. Check scand status. |
| Vision's model is damaged and jobs are refused | Scans are refused: Apple Vision's text model is damaged. Run scand doctor --repair. |

A job that start-up recovery finishes gets the notice of its outcome too. If
the failed job left paper in the feeder (no scan starts until it has been
emptied), the notice adds "Empty the feeder before reloading." A complete
PDF and an empty feeder get no failure notice. A stop is no failure: a job
that a stop kept from starting gets no notice in any mode (no "Scan
failed"), and nor does a job whose processing a stop left for the next
start, unless it left paper in the feeder; then it is told as "Processing
paused until restart. Empty the feeder before reloading." in both modes
that show notices. A scan that had already failed (a jam, say) before the
stop was seen is still told: "Scan did not finish. Check scand status."

With `true`, these outcomes have no full notice, so they show their failure
notice: a job set aside by start-up recovery, a start-up that failed every
try, a recovered job that ended all blank, kept by policy or with no usable
page, the paused notice above, and a failed job whose end the daemon only
took while stopping (a document it published still shows its own full
notice instead).

Notices are posted with `osascript` (see [macOS permissions](#macos-permissions)):
macOS may hold them back (Focus, a refused permission) and may show them on
the lock screen. That is why the full notices, which can show a title a model
wrote from your document, are never on unless you set `true`. A change to
`notify` takes effect when the daemon starts again, like every key.

### The menu bar item

While a scan runs, and while its pages are read and saved, an icon in the
menu bar shows the stage: Scanning (a scanner), Reading (a page under a
magnifying glass), Saving (a tray). It bounces while work is outstanding
(macOS 15 and later; it is still on macOS 14 and with Reduce Motion). Click it
for the stage, the count (sheets while scanning, then pages), the elapsed time
and the step; a document that start-up recovery finishes shows "(resumed
scan)". The item goes when the work ends. If its menu is open then, it stays
until the menu closes or five seconds pass and shows the result: "Saved" with
the page count, "Feeder empty", or, with a warning symbol, the sentence of the
failure notice (see [Notifications](#notifications)). Nothing on or under it
names the document. It is the app's menu bar helper, `scand Progress.app`
inside Scand.app, which the job worker starts for a job and which ends with
it; a build without the helper scans with no item. `"progress": false` in the
configuration turns it off (it takes effect when the service starts again, see
[The config file](#the-config-file)); the failure notices do not depend on it.

- **Placing it.** Hold Command and drag the item along the menu bar to
  move it; macOS keeps the place for the next scan.
- **Allow in the Menu Bar.** System Settings, Menu Bar lists the apps that
  may show items, scand's among them (named "scand", with Scand's icon). If
  it is off, no item shows; scans run all the same, and failures still
  come as notices.
- **Menu bar managers** (Bartender, Ice and the like) may hide the item at
  first, as they do any item they have not seen before. The item exists
  only while a scan runs, so you can move it to the manager's shown group
  only then: start a scan, and move it while it is there; the manager keeps
  the choice for later scans. A full menu bar, or one beside a camera
  housing, can crowd it out too.
- **The Stop button.** The item's menu has no button: to stop a scan, press
  the scanner's own Stop button (the menu says so while the feeder runs:
  "Scanner Stop ends feeding; scanned pages may still become a PDF."). It
  ends the feeding; with the default `on_failure` (`publish-partial`) the
  complete pages already scanned may still become a PDF, marked incomplete
  (the notice "Incomplete PDF saved. Check for missing pages."). Stop never
  discards pages. Paper left in the feeder after a failed scan holds up new
  scans until you take it out.

### Install, update, uninstall

Everything installs as one app, `/Applications/Scand.app`. From a
checkout, one command builds it, installs or updates it, and starts the
scanner monitor:

```sh
./install.sh                 # install, or update after `git pull`
./install.sh --dry-run       # say what it would do; change nothing
./install.sh --yes           # download the models without asking, if needed
./install.sh --no-download   # never download the models
mkdir -p /tmp/try && ./install.sh --home /tmp/try --no-download   # try it below another folder, without launchd
```

**To uninstall, delete Scand from the Applications folder** (move it to the
Trash, or delete it outright). The scanner monitor watches its own app. About
a second after the app goes it checks where it went, waits 10 seconds and
checks again (an app put back or replaced within that time keeps everything),
and then stops as on any stop: a scan in progress ends there, and the pages
already stored stay in the spool, which the next start finishes. Then it removes the `scand` command link
(if it is still its link into the app), the install record and, if its job
worker was seen to end, the model files that scand's records prove it made (see
[Models](#models)), unregisters its login job and exits. An app deleted outright
has no program left to unregister the job, so macOS may list Scand as enabled
in Login Items until the app is next opened, which repairs the record. The
configuration, the certificate pin, the spool and the logs stay.

Only the real installation does this: the service of `/Applications/Scand.app`
that scand's install record names (or that launchd runs as scand's job). A copy
anywhere else, a `--home` install and a development build never uninstall
themselves. With `--no-start`, or while the service is stopped, nothing watches
the app, so deleting it removes nothing else (run `scand uninstall`, below).
Moving the app to another folder does not uninstall it, and an app put back
from the Trash after the monitor stopped keeps everything (open it to start the
monitor again). Whenever the monitor cannot tell for certain what became of the
app, it does nothing and goes on watching.

What is in the app:

```text
/Applications/Scand.app/Contents/
  MacOS/scand-app                  the window (opened from Finder); registers the scanner monitor
  MacOS/scand                      the scanner monitor (scand daemon), its job worker, the scand command
  MacOS/scand-apple-name           the name model program (if it could be built)
  MacOS/paddle-serve, ovis-serve   the engine servers
  Helpers/scand Progress.app       the menu bar item (if it could be built)
  Library/LaunchAgents/com.rungie.scand.plist   the login job
  Resources/Scand.icns             the icon
```

Opening Scand from the Applications folder shows one window: how scanning
works, the paper path, how to uninstall, the version, and whether the scanner
monitor runs. When it starts, and again when it is reopened while it runs, it
registers the monitor's login job with macOS (`SMAppService`); if the job is
registered but launchd positively runs nothing, and no scan is in progress, it
unregisters and registers it again, which repairs a stale record. If launchd
cannot be asked, or its answer cannot be read, it repairs nothing. You can quit
the window; the monitor keeps running. If macOS asks for your approval of the
login item, the window says so and has a button that opens System Settings,
General, Login Items & Extensions.

`install.sh` builds `scand` in release mode (its build also builds three Swift
programs, the window `scand-app`, the menu bar helper `scand-progress` and the
name helper `scand-apple-name`, and copies the icon beside it), `paddle-serve`
and `ovis-serve`, each into the `target` folder beside its sources whatever
`CARGO_TARGET_DIR` says, and runs `scand install` with them. The build needs a
Rust toolchain and Xcode or its Command Line Tools. A Swift program whose SDK
is too old (name helper: macOS 27 SDK; menu bar helper: macOS 15 SDK) is
skipped with a warning: documents then get the default name, or scans show no
menu bar item. The window's program needs the macOS 14 SDK, and without it the
install stops.

`scand install` takes a command lock (a second install or uninstall fails at
once, saying so) and then does these steps in order. A failure before step 5
(which stops the service) leaves the app, the configuration and the service
as they were (a model made ready stays).

1. **Checks.** `HOME` is an absolute path. The folders it manages
   (`~/Library/Application Support/scand`, its `bin` and `models`, and
   `~/Library/Logs/scand`) and the applications folder have no symbolic link on
   their paths, and the managed ones are yours and not writable by others. You
   can write `/Applications`: the install never asks for administrator rights
   and uses no other place (a menu bar item of an app anywhere else may never
   show), so it stops, saying so, if it cannot. An installed `Scand.app` must be
   a real folder holding only what scand makes and be the very app scand
   installed (its identifier, and the install record naming it with the same
   contents); anything else stops the install and is neither replaced nor run
   (if it is yours, move it to the Trash first). The command link's place is
   empty or scand's. The built programs are in place (a missing name or menu
   bar helper is a warning), and launchd says clearly whether the service is
   loaded. A configuration whose `engine_dir` names the engine folder of an
   older install (`~/Library/Application Support/scand/engines`) is refused:
   remove the key. A staged copy that an interrupted install left is removed
   only if that install's journal names it.
2. **Models.** The engines' models are found, verified and referred to from
   scand's model folder, or downloaded if you agree (see [Models](#models)).
   This runs every time. It stops the install, changing nothing else, if it
   fails, if the configuration cannot be read as the daemon reads it, or if a
   model that the configured readers load from scand's model folder
   (`engine:paddle`, `engine:ovis` without `#dir`) is still missing (a download
   declined, `--no-download`, or no terminal to ask on).
3. **Configuration check.** The configuration (yours, or the one the install
   would write) is loaded as the installed service will load it, with the
   engine servers the app will have and the models now in place. One that does
   not load stops the install, saying why. A dry run checks too, counting a
   model its model step would provide as in place.
4. **The new app.** It is made beside the installed one in a hidden folder in
   `/Applications` (named so that nothing already there is taken for it),
   signed inside out and verified with `codesign --verify --strict --deep` (see
   [Signing](#signing)). The configuration is checked again with its engine
   servers, and no `scand daemon` that the login job did not start (one you ran
   by hand) may hold a daemon lock in a spool folder the service uses. If this
   fails, the staged app is removed and nothing else changed.
5. **Stopping the old service.** The install waits (at most 600 s) until no scan
   is in progress, stops the running service, and waits again for any scan that
   started meanwhile. A scan still running after that wait is never cut off and
   no daemon is run over: nothing is replaced, the old app registers its login
   job again, and the install fails, saying so (stop that daemon, or wait for
   the scan, and run it again). The old app's window, if open, is closed.
6. **The swap.** The new app takes the installed app's place in one step, so
   that macOS sees one app at that path throughout and keeps what it ties to the
   app's identifier: the Menu Bar permission and the item's position. The
   command link `~/Library/Application Support/scand/bin/scand` is pointed at
   the service in the app. A configuration is written if there is none (the
   readers, as above); an existing one is never changed.
7. **Starting.** The login job is registered through the new app's own program
   (`scand-app --register-service`; not with `--no-start` or `--home`), launchd
   starts the service, and the install waits (at most 15 s) to see it running.
   Then it opens the app's window in the background (a failure to is a warning).
   If a step after the stop fails (the registration included), the old app and
   link are put back, a configuration this install wrote is removed, the new
   app is removed, a service the install started is stopped, the old app
   registers its login job again, and the install fails, saying what happened
   (the models stay). If macOS waits for your approval of the login item, the
   install keeps the new app and says what to turn on. Only then is the install
   record written (`.installed.json`) and the old app removed. A record that
   cannot be written is not rolled back: the new version stays, and the
   install fails, saying so; without the record scand cannot prove the app is
   the one it installed, so the next install refuses to replace it and `scand
   uninstall` keeps it. Move Scand to the Trash and install again.
8. **Report.** It prints what is installed, where the configuration and the
   log are, the `notify` and `progress` settings with the key that changes each
   (see [Notifications](#notifications) and [The menu bar
   item](#the-menu-bar-item)), and which macOS questions to expect. It asks
   nothing.

An update is the same command: `git pull && ./install.sh`. The old service
stops before its app is replaced, so an update never cuts off a scan, and while
an install runs the self-uninstall does nothing. The same holds for a new copy
of `Scand.app` dragged over the old one in Finder: the old service sees another
copy of Scand at its path, stops and removes nothing; open the new copy once (or
log out and in) to start the service again. When the app, its signing identity,
the command link and the configuration are what was installed last time and
the service runs, the install says "scand is up to date: nothing changed" (or,
if the model step changed the models, that the app, the configuration and the
service were not changed). Running it twice is harmless. A deleted
configuration is written again, and a missing link is made again. An app that
changed since it was installed is not scand's to replace: the install refuses,
saying so, and leaves it as it is.

Upgrading from version 1.0.x, which installed separate programs and a LaunchAgent
of its own: run that version's `scand uninstall` first. On a Mac where you ran
`scand daemon` by hand, stop that daemon (Ctrl-C in its terminal) before the
first install; a first install says so again at its end. The configuration, the
certificate pin and the spool already in `~/Library/Application Support/scand/`
stay as they are. Engine readers without `#dir` load from scand's model folder,
which the install fills (from LM Studio's copy if it has the pinned files); a
configuration that names `engine_dir` keeps using the engine servers there.

```sh
~/Library/Application\ Support/scand/bin/scand status       # what runs, the models, the log's last lines
~/Library/Application\ Support/scand/bin/scand status --verify   # and the models' SHA-256
tail -f ~/Library/Logs/scand/scand.log                      # follow the log
~/Library/Application\ Support/scand/bin/scand uninstall    # remove the app, as deleting it does
~/Library/Application\ Support/scand/bin/scand uninstall --purge
```

The `scand` command in a terminal is that link into the app (put
`~/Library/Application Support/scand/bin` on your `PATH` to type `scand`
alone); `scand status`, `scand doctor` and the other commands work through
it.

`scand uninstall` takes the same command lock as the install and makes the same
folder checks. If a `scand daemon` you started by hand holds a daemon lock, it
stops with an error before anything is removed (stop that daemon first);
otherwise it waits
until no scan is in progress, stops the service, closes the window, unregisters
the login job, and removes the app (only if it is the very app scand
installed), the command link (only scand's link into the app), the install
record and what scand's records prove is its own in its model folder (see
[Models](#models)). It keeps the configuration, the certificate pin, the spool
and the logs. An app that is not proven scand's, or changed since it was
installed (a file added, say), is kept whole, never run, and listed with why; so
is a file or link of yours at the command link's place. `--purge` also removes
the configuration, the pin, the logs, the preferences of the app and of its
menu bar item (`defaults delete com.rungie.scand` and
`com.rungie.scand.progress`: the item's position among them; never with
`--home`), and the default spool folder with its lock files if it holds no job
and neither lock is held; a spool that still holds jobs is always kept (their
pages are not published yet). What is kept is listed. A scan still running after
the stop leaves everything in place (run it again). Your documents, LM Studio's
folders and the Hugging Face cache are never touched. Install and uninstall
take `--dry-run`. `scand status` takes no lock; it reads at most the log's last
64 KiB, never through a symbolic link; when launchd cannot say whether the
service is loaded, it says "unknown" and goes on.

`scand install` takes `--from DIR` (where the built `scand`, `scand-app`,
`scand-progress`, `scand-apple-name` and `Scand.icns` are; default: beside
the running program), `--engine FILE` (repeated; `paddle-serve` or
`ovis-serve`), `--sign IDENTITY` or `--no-sign`, `--yes` or
`--no-download`, `--no-start`, `--dry-run`, and `--home DIR`, which installs
below another folder (which must exist) to try it out and never touches
launchd, the login items, the real `/Applications` or the preferences
(`uninstall` and `status` take it too). With `--home` the app goes to
`DIR/Applications/Scand.app` and every default path derives from that
folder: the configuration and its engine readers' default model folders
(and a model folder written `~/...`), the models, which are looked for and
downloaded below it only (the Hugging Face variables are ignored), the
locks, the default spool folder and the log; `HOME` is not used, and every
command that the install, `status` and `uninstall` name in a hint carries
`--home DIR`. `--home` selects the defaults; it does not confine the
configuration: an absolute path written in it (`spool_dir`, `engine_dir`, a
model folder `engine:<name>#/path`) is used as written, also outside DIR.
`scand bundle --out DIR` (with the same `--from`, `--engine` and signing
flags) only makes, signs and verifies `DIR/Scand.app`, and installs
nothing.

What the login job does: launchd starts the app's `Contents/MacOS/scand` as
`scand daemon --log-file ~/Library/Logs/scand/scand.log` at login and when the
app registers it, in your graphical session only. The daemon expands the `~`
with its own `HOME` (launchd does not) and opens that file itself (see
[Logs](#logs)). System Settings, General, Login Items & Extensions lists it
under Scand. launchd starts it again after a crash or an error exit, at most
once every 30 seconds; after a clean stop (a `SIGTERM`, exit status 0) it stays
stopped until the app is opened or you log in again. The job runs with launchd's
`Interactive` process type, because the default for an agent throttles CPU and
disk and the reading is work you are waiting for. launchd waits up to 630
seconds (the longest shutdown wait plus 30) for the job to end, so it does not
kill a job that is still releasing the scanner. The daemon survives sleep and
network changes: after three failed status polls it counts the scanner as gone
and polls again with waits growing to 30 seconds, so a scanner that comes back
is seen within 30 seconds; Bonjour looks at the Mac's network addresses every 5
seconds and asks again for the scanner on a new one.

### Models

The engines read their models from `~/Library/Application
Support/scand/models/paddle` and `…/models/ovis`. Which files, from which
Hugging Face repository and commit, with which sizes and SHA-256, is pinned
in [`models.json`](models.json); these are the files every accuracy figure
in this README and in DESIGN.md was measured on:

| Engine | Repository | Revision | Files | Size |
|---|---|---|---|---|
| `paddle` | `mlx-community/PaddleOCR-VL-1.8-8bit` | `4c7db27f2445` | `config.json`, `preprocessor_config.json`, `tokenizer.json`, `model.safetensors` | 1.10 GB |
| `ovis` | `sahilchachra/ovisocr2-int8-mlx` | `71dfdc08b499` | `config.json`, `tokenizer.json`, `model.safetensors` | 1.02 GB |

The files take about 2 GB on disk, and other tools often have them, so the
install keeps one set. (Loaded, `ovis-serve` peaks at 5.6 to 5.9 GB of memory
during a job; see [Memory](#memory).) Before it downloads anything it looks, in
this order, for a copy whose every file has the pinned size and SHA-256:

1. scand's model folder (an earlier install, or files you put there);
2. LM Studio's folder, `~/.lmstudio/models/<owner>/<repo>`;
3. LM Studio's older folder, `~/.cache/lm-studio/models/<owner>/<repo>`;
4. the Hugging Face cache, `models--<owner>--<repo>/snapshots/<revision>/`
   (the pinned revision first, then any other) in `$HF_HUB_CACHE`, else
   `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else
   `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`
   (searched as well when a variable names another cache).

A copy with any other bytes (another revision, a damaged or partial file) is
not used, and the install says which file differs. llama.cpp's GGUF files are
another format and are not looked for.

A copy found elsewhere is not copied. On the same volume, each file in scand's
folder is an APFS clone of the found file: a file of its own whose data blocks
are the found file's, so the model takes no more space, and that keeps working
if LM Studio deletes its copy or the Hugging Face cache is cleaned. Cloning
never falls back to copying bytes. On another volume (a copy on an external
disk), or where cloning is impossible, the entry is a symbolic link to the
found file: no extra space either, but it breaks when the disk is not attached
or the file moves. Each entry is hashed through the file the engine will open,
and its identity at that moment (size, modification time, device and inode) is
written in the folder's record, `.scand-source.json`. The new entries are built
beside the old folder and swapped in in one step, so an engine never sees a
half-made folder.

When an engine loads from scand's model folder, it opens each file once,
compares what it opened with the record and the pinned revision, and loads from
those same open files. A file changed, replaced or touched since the install
(an LM Studio file that a link points to and that was replaced, say), a record
of another revision, or no record is refused with the fix, `./install.sh`. This
guards against accidents and stale files, not against a program that rewrites a
file and restores its modification time; the full SHA-256 stays with the
install and `scand status --verify`. A folder named in the reader
(`engine:<name>#/path`) or in `PADDLE_MODEL_DIR` / `OVIS_MODEL_DIR` is not
checked.

The install changes only what is scand's in that folder. A model folder that
holds files put there by hand that do not verify, a clone changed in place since
the install (it counts as yours), anything else scand did not make, or a
symbolic link, stops the install with an error that names them; nothing in it
is removed or replaced.

A model found nowhere is downloaded from huggingface.co at the pinned
revision, and only by `scand install`: the daemon, its job worker and the
engines never fetch anything. The install first says how much and where, and
asks; `--yes` downloads without asking (for scripts), `--no-download` never
downloads, and without a terminal to ask on and without `--yes` nothing is
downloaded. The figure counts only what is not in the cache already. If the
free space cannot be found out, the install says so.

The files go into the Hugging Face cache in its own layout, so other tools
reuse them, and scand's folder then clones them like any found copy. scand
never replaces a file in the cache: a blob or snapshot entry that is there and
is not the pinned file is an error that names it. Each file is fetched with
`/usr/bin/curl` (HTTPS only, also after redirects; no `~/.curlrc`, token, cookie
or `.netrc`) into a partial file of scand's own, and gets its final name only
when its size and SHA-256 are the pinned ones, so no tool ever reads an
unverified file. Redirects may go to any HTTPS host: what arrives counts only if
it has the pinned SHA-256, so the trust is in the pin, not in the host. `curl`
honours the proxy variables of the environment (`https_proxy`, `HTTPS_PROXY`,
`ALL_PROXY`, `NO_PROXY`), with any credentials in them. Each transfer has a time
limit in proportion to its size (two minutes plus a second per 50 kB). An
interrupted download (Ctrl-C, `SIGTERM`, a failed transfer) keeps what was
downloaded and resumes where it stopped, at once for up to four failed
transfers per file and otherwise on the next run; a resumed file that does not
verify is fetched again from the start once (asked first when that discards
more than 16 MiB). A revision that is gone, or a file that is not the pinned
one, is an error that names the repository and revision: there is no mirror.

`scand status` shows each model: ready (as APFS clones, links, or files put
there by hand, and where from), missing, or broken (a missing file, a link whose
target is gone, a wrong size or revision, a file changed since the install, as
the engines check it), with the fix: run `./install.sh` again (with `--home DIR`
when `status` was given it), which finds the files again or downloads them.
`scand status --verify` also hashes every file. `scand doctor` prints the same
short report.

`scand uninstall`, and the service when its app is put in the Trash or deleted,
remove from scand's model folder only what its records prove scand made: a clone
or link of a pinned name that still has the identity the record lists, and the
records. A record entry with no identity, a pinned file put there or replaced by
hand, or anything else is kept and listed (the service writes the list to its
log). The service removes model files only once its job worker was seen to end.
LM Studio's folders and the Hugging Face cache are never touched, so a model
scand downloaded stays in the Hugging Face cache, where other tools find it
(delete it there to free the space).

### Logs

One line per event, each with a local time stamp: the state-machine steps
(state, event, new state, action), poll failures, job counts, recovery
results, and paths. A log line never holds document text. Every string that
came off the network (an unknown `AdfState` value, a device error code, a
Bonjour name) is logged as printable ASCII, with every other byte written as
`\xNN` and at most 64 characters; the log writer also escapes every control
character, so CR and LF never reach the file raw and one message is one
line. In
the foreground the lines go to stderr. With `--log-file FILE` (the login job
passes `~/Library/Logs/scand/scand.log`; a leading `~/` is below the
daemon's `HOME`) the daemon opens that file itself
as it starts, before it reads its configuration: the folder is created owner
only (0700) if missing and must be yours and not writable by others; the
file is created mode 0600, never opened through a symbolic link, and must be
a regular file of yours with no other name (a wider mode is narrowed). A
file that fails these checks stops the daemon with exit status 1.

The daemon is the file's only writer: the job worker's lines (and the
engine servers', which reach the worker) come to it through a pipe, and it
writes each as one line. Once the file passes 10 MiB the daemon creates the
next one first, then renames the file to `scand.log.1` (an older
`scand.log.1` is replaced) and the new one to `scand.log`; each line is
written whole before that, so the logs take at most about 20 MiB and no
line is lost or split. If a step fails nothing moves, and the next line
tries again. A job worker whose daemon is gone writes its last lines to
the file itself.

### macOS permissions

macOS asks once for each of these (the exact wording varies by version). The
program it asks about is the service, `Contents/MacOS/scand`, which the login
job starts. Its child, the job worker, and the engine servers count as the
service: Apple's TN3179 says a helper's network use is the parent's. Programs
run from Terminal inherit Terminal's grants.

| Permission | Asked when | Where to change it |
| --- | --- | --- |
| Desktop folder (or the folder `out_dir` names, if macOS protects it) | at the service's start, before anything else | System Settings, Privacy & Security, Files & Folders |
| Local Network | when the service first uses the network: the Bonjour search, or the status poll to `scanner_address` | System Settings, Privacy & Security, Local Network |
| Notifications | the first time a notice is posted, which by default is the first failure | System Settings, Notifications |
| Background item | when Scand first registers its scanner monitor | System Settings, General, Login Items & Extensions; if macOS asks for approval there, Scand's window says so |
| Menu bar | the first time the menu bar item shows | see [The menu bar item](#the-menu-bar-item) |

Notices are posted with `osascript` (see [Notifications](#notifications)), so
macOS may list them under Script Editor and may need them allowed there.

**The order at a start.** The service does these in this order, and nothing
later begins until the step before has returned.

1. It creates and removes a hidden file (`.scand-write-check.pdf`) in `out_dir`
   (which must exist and be yours). This is where macOS asks the Desktop
   question. Until this check succeeds, no lock is taken, no worker started and
   no scanner looked for. If access is refused, or the folder is
   missing, not yours or not writable, the service logs why and exits with
   status 1; launchd starts it again at most every 30 seconds, and it fails the
   same way until the folder is usable.
2. It takes its lock and starts the job worker, which checks Apple Vision's model
   (a first run compiles it, an estimated 30 to 120 s) and finishes any job left in the spool
   (publishing to the job's own recorded folder).
3. It starts looking for the scanner. This is the first use of the network, so
   the Local Network question comes here. A job goes only to an address on which
   a status poll has just verified the scanner's certificate, so no scan can
   start before the permission is given. scand does not test the permission
   itself, so a refusal looks like a scanner that is not there: with Bonjour no
   scanner ever appears and nothing is logged; with `scanner_address` the log
   shows `status poll failed (n in a row)` and the poll interval grows to 30
   seconds. If Bonjour cannot start at all, the service logs "cannot start
   Bonjour discovery" and exits with status 1, and launchd starts it again as
   above. If the question was refused, turn Local Network on for scand in System
   Settings.

**A refusal after the first start.** Every job checks the output folder again
before it contacts the scanner. If it cannot be written, the job fails at once:
nothing is scanned, the paper stays in the feeder, the notice is "Could not
start scan. Check the scanner and scand status." with "Empty the feeder before
reloading.", and no scan starts until the feeder has been emptied. If the folder
becomes unwritable while a job is being processed, the PDF is not published; the
scanned pages stay in the spool, the notice is "Scan did not finish. Check scand
status.", and the next start of the service (log out and in, or restart it)
publishes them once the folder is writable again.

### Signing

macOS ties these grants to the program's code signature. `scand install`
always signs the app, inside out, so that its signature seals every member:
the menu bar helper `scand Progress.app` (identifier
`com.rungie.scand.progress`), then each program in `Contents/MacOS`
(`com.rungie.scand.service` for `scand`, `com.rungie.scand.scand-apple-name`,
`com.rungie.scand.paddle-serve`, `com.rungie.scand.ovis-serve`), then the app
itself (`com.rungie.scand`, which signs the window's program), and checks
the result with `codesign --verify --strict --deep`. The linker's own
signature on one program is not a signed app. Signed ad hoc (`codesign
--sign -`, the default), the designated requirement is the code's own hash
(`codesign -d -r-` shows `cdhash H"…"`), so every build that changes the
code is a different program to macOS, which may ask again after an update.
Signed with a code-signing identity, under those fixed identifiers and with
the hardened runtime (`--options runtime`), every build has the same
requirement (the identifier and the certificate), so the grants that macOS ties
to the requirement, such as the Desktop folder, carry over. Apple's TN3179 says
that Local Network privacy also tracks the program's UUID, which changes with
the code, and recommends an Apple-issued identity.

Which signature the install uses:

- `--sign "NAME"`, or `SCAND_SIGN_IDENTITY="NAME"` in the environment (put it
  in your shell profile so that every `./install.sh` signs), uses that
  identity from your keychain. `security find-identity -v -p codesigning`
  lists the valid ones, which are the only ones considered. NAME must match
  exactly one of them (or be its SHA-1 hash, the 40 hex digits that command
  shows: use that when two identities share a name); the app is signed
  with that hash. A keychain that cannot be asked is an error here. An
  Apple Development certificate (free with an Apple ID in Xcode) or a
  Developer ID Application certificate is the kind Apple says local network
  privacy tracks reliably.
- Without either, an identity named `scand local signing` is used if your
  keychain has exactly one. No developer account is needed to make it, once:
  in Keychain Access, Certificate Assistant, Create a Certificate…, name
  `scand local signing`, identity type Self Signed Root, certificate type
  Code Signing. Whether macOS's local network privacy honours a self-signed
  identity as it does an Apple-issued one is not documented. If the keychain
  cannot be asked, or has several by that name, the install says so and
  signs ad hoc.
- `--no-sign` signs ad hoc.

The install never creates an identity or changes a system setting. After an
update the app keeps its path and identifier; if macOS asks again anyway,
allow it again (System Settings, Privacy & Security; from macOS 27.2 the
Local Network list has a remove button to start over).

## Vision self-check: `scand doctor`

```sh
scand doctor [--repair]
```

`scand doctor` first prints whether Apple's name model on this Mac is available
(`status: available (context window N tokens)`, or `status: unavailable:` and
why, and that documents then get the default name). That part is information:
it does not change the exit status. It is a capability probe: the helper is
asked only whether the model is available, and no page text is sent.

macOS compiles Apple Vision's text model separately for each executable
*name*, the first time a program of that name uses it, into
`~/Library/Caches/<name>/com.apple.e5rt.e5bundlecache`, and reuses it until
that directory is removed (a rebuild under the same name was seen to keep
it; a different program copied under the name compiled a new one). Some
compiles come out damaged: such a
model silently drops whole lines of some widths, on every run, with no error.
Measured: 35 of 84 fresh compiles were damaged (DESIGN.md, "Vision model
self-check", has the numbers and the effects). The repair limits below assume
that each compile is damaged independently of the last; that is an assumption,
not a measurement: runs of 3 and of 7 damaged compiles in a row were seen under
heavy machine load, cause unknown.

So every program here that reads with Vision checks it first. The first
`TextRecognizer` in a process reads six built-in lines of text (compiled into
the binary) and compares the readings with the known text, exactly; a sound
model reads all six right, and every damaged compile seen in the measurements
read at least three of them wrong. The check runs once per process and costs
about half a second when the model is already compiled (plus the compile the
first time a name is used: 30 to 120 s on a machine not busy with other work,
an estimate). It never looks at Apple's cache file format to decide.

When the check fails, `scand process`, `scand scan`, the daemon's job worker and
the `corpus` and `panel` tools repair it: they remove that program's own model
cache directory and start themselves again (the same arguments), which compiles
a fresh model; at most 14 removals and 28 restarts in a row, so that a refusal
by bad luck alone is rarer than 1 in 10,000 fresh installs. Each repair first
prints that it is attempting the removal (the lock may not be had, and then
nothing is removed) and how long it may take; most installs need one or two
compiles, and if every compile came out damaged the wait before a refusal would
be about 37 minutes. A check that does not finish within 300 s (*hung*) is never
repaired: Vision may still be using the cache, so it is not removed; the command
stops with exit status 7 and a message that the model "could not be checked",
which says to remove the cache by hand while no copy of the program runs.
Nothing else is deleted: only `~/Library/Caches/<this program's
name>/com.apple.e5rt.e5bundlecache`, reached from the home folder without
following symbolic links and without crossing into another file system, after a
lock (`.scand-vision-check.lock` in the same folder) shows that no other process
of the same name is using the model. If the model is still damaged after that,
the command stops with exit status 7 and a message that starts "Apple Vision's
compiled text model for this program is damaged"; `--allow-damaged-vision`
(config key `allow_damaged_vision`) reads with it anyway and prints a `WARNING:`
line (the PDF is written as usual, without a mark). A check that cannot run at
all (Vision fails every request, as inside the Claude command sandbox, or the
lock stays taken by another process for over 330 s) is refused the same way,
with a message that says the model "could not be checked": nothing is read with
a model that was not checked.

After the name model's status, `scand doctor` prints the short report on the
engines' models (the same as in `scand status`, without hashing; also
information only), runs the check for the `scand` executable and prints the
executable, its model cache, each line's reading and the verdict, a hint from the cache files (Apple's
undocumented format: only a hint), and what a repair would remove. It also lists
any directory that a removal renamed and could not finish removing
(`com.apple.e5rt.e5bundlecache.scand-removing-…`): those are never removed
automatically; delete them by hand. Exit status: 0 sound, 7 damaged, 1 not
checked (Vision cannot run here, such as inside the Claude command sandbox, the
lock could not be taken, or the check hung), 2 usage error. `scand doctor
--repair` does the repair when the model is damaged, then prints the check of the
fresh model; after a hung check it removes nothing.

The cache belongs to the executable's name, so a copy or a symbolic link under
another name has its own model: check the name you run.

## Synthetic OCR test set: `tools/synth`

`tools/synth` is a separate Rust crate (its own `Cargo.toml` and `target/`; the
`scand` crate does not depend on it). It renders clean test pages with exact
ground-truth text and degrades each one with seeded, individually applied
stages that model scanner, paper, ink, marking and encoding defects. The same
seed gives byte-identical output. There are two page families, all pages 300
dpi, 2545 x 3328 px, drawn with ImageMagick (`magick`):

- **stress**: 19 pages (ids such as `page_table`, `receipt_narrow`, `skew_pos`),
  each built to stress one OCR weakness (tiny type, grey text, dense tables,
  masked numbers, skew). Drawn by `pages/render.zsh` (needs zsh).
- **realistic**: 27 invented US and Canadian household and small-business
  documents on 36 pages, plus 11 trap pages (ids start with `rd_`; see below).
  Drawn by the generators in `src/docs/`: one batched `magick` call measures
  every text item and one draws the page, so layout needs no font-metrics
  tables.

```sh
cd tools/synth
cargo build --release
./target/release/synth pages               # clean pages -> out/clean
./target/release/synth generate            # every variant -> out/
./target/release/synth generate --set everyday   # the everyday subset -> out-everyday/ (below)
./target/release/synth docs [--json]       # the realistic documents, their pages and trap twins
./target/release/synth stages [--json]     # every stage with its parameter range per severity
./target/release/synth check-pages         # the line boxes of each clean page against its ink
./target/release/synth replay MANIFEST --to FILE   # rebuild a variant's image from its manifest and the clean page
```

`plan`, `everyday`, `score` and `duplex` are described below. Options:
`--clean DIR` (the clean pages; default `out/clean`, or `<out>/clean` for
`generate --set everyday`), `--out DIR` (`generate` and `duplex`; default `out`,
`out-everyday` with `--set everyday`, `out-duplex` for `duplex`), `--seed N`
(`generate` and `duplex`; default 20241207) and `--jobs N` (`pages` and
`generate`; default 6). `pages` and `generate` also take `--pages a,b` (page
ids) and `--family stress|realistic|all` (default `all`);
`generate` takes `--stages`, `--severities mild,typical,harsh` and
`--families clean,single,mix,orientation` (default all four). To keep the
realistic family apart from the stress output, point both commands at their
own directories:

```sh
./target/release/synth pages    --family realistic --clean out-realistic/clean
./target/release/synth generate --family realistic --clean out-realistic/clean --out out-realistic
```

The stress family generates 2349 variants (about 1.3 GB), the realistic family
5797 (about 3.8 GB). Show-through, which blends one page into another, only
uses pages of the same family, so adding the realistic pages to a clean
directory leaves every stress variant byte-identical. `out/`, `out-realistic/`
and `out-everyday/` are git-ignored; `out-duplex/` is not, so give `duplex` an
`--out` outside the checkout or under `private/`.

Each clean page has `<page>.png`, `<page>.txt` (one truth line per text line),
`<page>.boxes.tsv` (one pixel box per truth line) and, for realistic pages,
`<page>.meta.json`. `synth check-pages` prints, per page, the ink that lies
outside the boxes. On stress pages that ink is ruled lines and frames. On
realistic pages it is also form grids, thermal-receipt shading and barcodes
(Code 39 bars are drawn but are not truth; the printed scanline digits are).

### Realistic documents

`synth docs` lists them (`--json` for tools). All names, numbers and
addresses are invented: SSNs start 9xx, phone numbers are `555-01xx`, cities
and ZIP codes are real and the streets are not, and the bank routing number
has a Federal Reserve prefix that is not assigned. Real institutions appear
only where the document needs one (IRS, CRA, a state DMV, the IRS form
numbers). There are no logos or seals.

| Document id | Kind | Pages |
|---|---|---|
| `cp2000`, `cp14`, `5071c` | IRS Notice CP2000, Notice CP14, Letter 5071C | 3, 2, 1 |
| `w2`, `1099int`, `1099div`, `1099nec`, `1098`, `k1` | filled IRS forms (Copy B, K-1 of Form 1065) | 1 each |
| `bank`, `card` | checking statement, credit-card statement | 2 each |
| `utility`, `phone`, `proptax` | electric bill, wireless bill, county property tax bill | 2 each |
| `eob`, `medbill` | explanation of benefits, medical bill | 1 each |
| `grocery`, `restaurant`, `hardware`, `pharmacy` | thermal receipts | 1 each |
| `invoice`, `po`, `paystub` | commercial invoice (EUR, IBAN), Ontario purchase order, pay stub | 1 each |
| `lease`, `hoa`, `vehreg`, `noa` | lease-renewal letter, HOA notice, Texas registration renewal, CRA notice of assessment | 1, 1, 1, 2 |

Page ids are `rd_<document>` for a one-page document and
`rd_<document>_p<N>` otherwise. Everything printed is computed in code and
re-derived by `tests/docs.rs` from the truth lines: sums, taxes at their real
rates, running balances, year-to-date columns, interest, weekdays, and the
check digits (Luhn on the card number, ABA on the routing number, mod 97 on
the IBAN, the VIN check digit, the NPI check digit).

#### Trap twins

Eleven documents (`cp2000`, `5071c`, `bank`, `eob`, `invoice`, `paystub`,
`w2`, `1099int`, `grocery`, `hardware`, `pharmacy`) also have a trap twin: one
page, `rd_<document>_trap[_p<N>]`, identical to its base page except for ONE
printed value that contradicts its context (a total that does not add up, a
tax that does not follow from the rate, a date outside the statement period, a
misspelled provider name, an IBAN with a wrong check digit, a changed box
label). The truth is what is printed. `<page>.meta.json` and the page's
variant manifests carry a `trap` object: `kind`, `field`, `line` (the truth
line), `printed`, `expected` and `note`. Base pages carry no `trap`.

`synth score` adds a trap section when the scored set contains trap pages. For
each trap variant it reports whether the reading has the value *as printed*,
*corrected* to the value the context predicts, or *other* (neither), and
totals the three per stage and severity. A variant that damaged the trap line
is counted as excluded.

### Degradation set

Each page yields 118 variants: one clean copy, 108 single-defect variants (36
stages at 3 severities, for attributing an error to one defect) and 9 mixes
(7 named recipes of mild and typical stages plus 2 seeded random ones).
Variant ids are `<page>__clean`, `<page>__<stage>-<severity>` and
`<page>__mix<N>-<recipe>` (`mix8-random1` and `mix9-random2` for the random
ones). Files are `out/variants/<page>/<id>.{jpg,json}`; `out/index.json` lists
them all. The turned-page variants described next are a fourth family,
`orientation`, on top of these 118. Stages run in a fixed physical order (ink,
marks, paper, geometry, sensor, encoding) whatever order a recipe lists them
in.

Every variant image is a JPEG (colour 4:2:0, or gray), as the Epson scanner
delivers. The `colour_mode` stage in `bw` mode (typical and harsh) thresholds
the page to pure black and white and codes that as a gray JPEG at the variant's
quality (manifest format `jpeg-gray-bilevel`), as a scanner that returns JPEG
for a bilevel page does. The decoded pixels are near, not exactly, 0 and 255:
the ringing of the coding is part of what a reader meets.

Each `<id>.json` manifest records the clean page, the variant seed, the ordered
stages with every parameter and its own seed, the output encoding, the
transformed line boxes, and these truth fields:

- `damaged_lines`: lines whose text a stage destroyed or covered (stain on
  text, staple or torn corner, crop). `scoring_exclude_lines` lists the same
  line numbers.
- `overlapped_lines`: lines that a mark crosses while the text stays readable.
- `inserted_text`: words that a stage added (rubber stamp wording).

`synth replay MANIFEST --to FILE` rebuilds the image from the manifest and the
clean page alone.

#### Scoring readings: `synth score`

```sh
synth score --set out --readings V=readings/vision --readings O=readings/ovis [--common] [--long FILE]
            [--subset everyday]
```

`DIR/<variant>.txt` is a reader's text for a variant. `--readings` is given once
per reader, as `NAME=DIR` or just `DIR` (named after the directory), so that one
run compares readers on the same variants. stdout is the long table (one row per
reader and variant, raw counts; `--long FILE` writes it to FILE instead and
`--long -` is stdout) followed by Markdown summaries by group (clean, mix, single
by severity, orientation), by stage and severity, and by mix recipe, and the
trap sections. Each variant is scored like this:

1. **Markup is stripped** from the truth and the reading alike, and both are
   reduced to words (`src/markup.rs`): HTML tags (`<table><tr><td>`) become
   spaces, `&amp;` and its kin are decoded, `\$` is `$`, and Markdown headings
   (`## `), quote and list markers (`> `, `- `, `* `, `+ `), table pipes and
   separator rows, and `**bold**` are removed. A run of masking stars
   (`************1234`) is kept whole. This is a superset of
   `scand::reader::sanitise`, which does not remove the Markdown; the crate does
   not depend on `scand`, so the rules are written out in `markup.rs`.
2. **Inserted words** (`inserted_text`, a rubber stamp's wording) are taken out
   of the reading as a run of consecutive words, at the occurrence whose removal
   lowers the error most, and only if it lowers it; the first match is not
   necessarily the stamp.
3. **Destroyed lines** (`scoring_exclude_lines`) are left out of the truth, and a
   reader is not charged for text it read there: each such line is taken out of
   the reading where that lowers the error; a line read only in part has its
   surplus words taken out instead. A reading equal to the full truth scores 0 on
   every variant.

The measures, per variant, then summed over a group (sums of errors over sums of
what they are errors of, so a long page weighs more):

| Measure | Definition |
|---|---|
| word err % | word Levenshtein / truth words (order matters) |
| bag err % | max(missing, extra) of the word multisets / truth words (order-free: use it to compare readers that order text differently) |
| char err | Levenshtein on the words joined by single spaces |
| digit failures per 1000 | max(missing, extra) digit strings / truth digit strings x 1000; a digit string is a digit run joined by `. , : / -` between digits |
| digit-failing variants | variants with at least one digit-string failure |
| star-run failures | max(missing, extra) of the `*` runs (keyed by length), against the star runs in the truth |
| runaway | the reading has more than 3x the truth's words and more than 30 beyond them |
| noread | no `<variant>.txt` for the variant: counted on its own and left out of every rate |

Every error is capped per variant at what it is an error of (word and bag
errors at the truth's words, digit and star counts at its digit strings and star
runs) before it is summed, so one runaway reading counts as at worst a total loss
of that variant. `--common` keeps only the variants that every `--readings`
directory has, so that all readers share the same denominators. `--subset
everyday` restricts the run to the everyday variants (below). Variants of the
`orientation` family are scored like any other: the reading must still be the
upright truth, so a reader that does not turn pages back shows up as a high
error in the `turn_*` and `rotate_block` rows, which have their own stage rows
in the per-stage totals.

### Turned pages (family `orientation`)

Pages come out of a feeder turned, and one block of text on an otherwise
upright page can be turned too. The `orientation` family covers three cases.
It has no severity (`"severity": null` in the manifest and in its stage), no
mix or single-defect variant draws from it, and it changes no other variant's
id, seed or file. Turns and mirrors are exact pixel permutations (no
resampling), so the pixels are the upright page's and the line boxes follow by
arithmetic. Truth text and line order do not change.

| Variant id | Stage | What it is | Per page |
|---|---|---|---|
| `<page>__turn90`, `__turn180`, `__turn270` | `turn_90`, `turn_180`, `turn_270` | the whole page turned clockwise by that angle; the image of a 90 or 270 turn has width and height swapped | 3 |
| `<page>__mixed90`, `__mixed270` | `rotate_block` | one block of 2 to 12 consecutive truth lines (at most 40% of the page, at least 24 characters) cut out, turned 90 or 270 degrees clockwise and pasted onto free paper of the same page; its old place is filled with paper colour. The page is otherwise upright | 2, or none |
| `<page>__exif1` to `__exif8` | `exif_orientation` | the page stored so that a viewer honouring the JPEG EXIF Orientation tag (tag 1 to 8) shows it upright; the file carries an APP1 Exif segment with that tag | 8, on 4 pages |

The block of a `mixed` variant is a seeded pick among the candidates. A
candidate is a run of lines whose padded box (8 px) touches no other line box
and holds at most 15% ink cells (4 x 4 px) that belong to no line of the block,
and whose turned footprint lies on bare paper: at least 14 px clear of other
ink and 24 px from the page edge. The pick prefers blocks of 3 or more lines
whose box holds no foreign ink at all, then relaxes one condition at a time. A
page with no candidate has no `mixed` variants: `page_ids` and `skew_neg` have
none, so 64 of the 66 pages carry 2 each. The `block` tag in
`tools/synth/everyday/pages.tsv` marks the pages that have one; `synth everyday
--clean DIR` checks the tags against the page pixels, and `generate` stops if a
`mixed` variant is planned for a page without a candidate.

The EXIF variants exist only on `page_dense`, `page_table` (stress) and
`rd_grocery`, `rd_w2` (realistic): a dense text page, a table, a thermal receipt
and a tax form (eight variants on every page would be 528; four pages keep the
family at 32). The stored pixels are the upright page, mirrored left to right
for tags 2, 4, 5 and 7, then turned clockwise by 0 (tags 1, 2), 180 (3, 4), 270
(5, 6) or 90 (7, 8), so that the viewer's transform in the Exif 2.3 table undoes
it; tag 1 stores the upright page. The segment is a single IFD0 entry,
`Orientation`, in an APP1 segment right after the JFIF APP0 segment
(`exiftool -Orientation -n` reads it back).

Every orientation manifest has an `orientation` object. Its common fields:

- `kind`: `"turn"`, `"mixed"` or `"exif"`.
- `stored_turn_cw`: the clockwise turn (0, 90, 180, 270) of the stored pixels
  against the upright page, after the mirror when `mirrored` is true.
- `mirrored`: the stored pixels are the upright page mirrored left to right.
- `exif_orientation`: the tag number 1 to 8, or `null` when there is no tag.
- `displayed_turn_cw`: the clockwise turn of the page as a tag-honouring viewer
  shows it (for `turn` variants there is no tag, so it equals `stored_turn_cw`;
  for `exif` and `mixed` variants it is 0).
- `upright_fix_cw`: the clockwise turn the displayed page still needs to be
  upright (270 for `turn90`, 180 for `turn180`, 90 for `turn270`, 0 otherwise).
  A reader that ignores an EXIF tag works on the stored pixels instead: it must
  turn them back by `360 - stored_turn_cw` and then undo the mirror if there is
  one.

```json
{"kind": "turn",  "stored_turn_cw": 90,  "mirrored": false, "exif_orientation": null,
 "displayed_turn_cw": 90, "upright_fix_cw": 270}
{"kind": "exif",  "stored_turn_cw": 270, "mirrored": false, "exif_orientation": 6, "exif_meaning": "turn_90_cw",
 "displayed_turn_cw": 0,  "upright_fix_cw": 0}
{"kind": "mixed", "stored_turn_cw": 0,   "mirrored": false, "exif_orientation": null,
 "displayed_turn_cw": 0,  "upright_fix_cw": 0,
 "rotated_lines": [16, 17], "rotated_turn_cw": 90, "rotated_upright_fix_cw": 270,
 "rotated_from": [245, 1711, 1790, 1815], "rotated_to": [2417, 1711, 2521, 3256]}
```

(Examples are `page_table__turn90`, `page_table__exif6` and
`page_table__mixed90`.) `exif_meaning` names the viewer transform of the tag
(`normal`, `mirror_horizontal`, `turn_180`, `mirror_vertical`, `transpose`,
`turn_90_cw`, `transverse`, `turn_270_cw`). For `mixed` variants `rotated_lines`
are the 0-based truth-line numbers of the turned block, `rotated_turn_cw` its
turn, `rotated_upright_fix_cw` the turn that makes it upright again, and
`rotated_from` and `rotated_to` the old and new pixel box `[x0, y0, x1, y1]`;
`line_boxes` already hold the new boxes. The expected orientation of the page
itself is upright (`upright_fix_cw` 0). The manifest's `stages[0].result` adds
the search outcome (`placements`, `foreign_ink_cells`).

### Everyday subset

The full set is 66 pages x 118 defect variants plus the 358 orientation
variants (66 x 3 turns, 64 x 2 mixed, 4 x 8 EXIF), 8,146 images: hours of OCR.
For routine accuracy checks use the **everyday subset**, 362 of those images,
and keep the full set as the infrequent checkpoint. It is a selection, not a new
generation: an everyday variant has the same id, seed and pixels as the same
variant in the full set (a test compares the files byte for byte).

```sh
./target/release/synth pages --family realistic --clean out-everyday/clean   # clean pages for the subset:
./target/release/synth pages --family stress    --clean out-everyday/clean   # all 66 in one directory
./target/release/synth generate --set everyday     # -> out-everyday/ (362 images)
./target/release/synth plan [--set everyday|full]  # page, variant id, type, family and why each is there (default everyday)
./target/release/synth score --set out-everyday --readings DIR
./target/release/synth score --set out --readings DIR --subset everyday   # the same, from a full set directory
./target/release/synth everyday [--update]         # size, per-page counts, family split; checks (or rewrites) the table
```

`score --subset everyday` keeps the long table, the summaries and the trap
sections, restricted to the everyday variants.

Shape: every page appears clean once; each of the 130 non-clean variant types
(36 stages x 3 severities, 9 mixes, 3 turns, 2 mixed-orientation types, 8 EXIF
types) appears at least twice, on pages of different documents: twice by
default, and 3 or 4 times for the 26 types that `emphasis.txt` lists. The size
is the 66 pages plus 296 entries (260 at two copies each, plus 36 extra
copies). The 16 EXIF entries (8 types x 2) fit only the 4 EXIF pages and are not
counted in the per-page balance: each EXIF page carries 4 of them, each type
sits on one stress and one realistic page. Without them every page carries 4 or
5 degraded variants (50 pages 4, 16 pages 5; 280 entries). The 19 stress pages
carry 86 entries and the 11 trap-twin pages 48; a base page and its twin never
carry the same type.

Which page carries which type is stored in `tools/synth/everyday/table.tsv`,
the source of truth; do not edit it by hand. The files beside it are the data
the rules read (each has its format in its header):

- `pages.tsv`: every page, its document and suitability tags: `small_print`
  (small type or dense digits), `listing` (statement, ledger or table layout),
  `receipt` (thermal receipt), `block` (the page has a place to turn a block
  of lines in place; 64 pages), `exif` (the 4 EXIF pages). A new page needs a
  row.
- `stages.tsv`: per stage (all three severities), `mix:<recipe>` or orientation
  type (`turn90`, `mixed270`, `exif5`: one type each), the tags it `needs`
  (every copy), `wants` (at least one copy) or `avoids` (no copy). An optional
  fifth column, `pinned`, marks a type that fits only a few pages (the EXIF
  types): its entries are spread evenly over the pages that can take them and
  stay out of the per-page balance.
- `emphasis.txt`: `variant type<TAB>copies` (`dot_matrix-harsh	4`,
  `mix6-stapled_bundle	4`), 2 to 6 copies on different documents. A type that
  is not listed has 2, and no type can have fewer, so the subset's coverage
  rule holds whatever the file says. The file lists 26 types that readers do
  clearly worse on than on clean pages, 10 at 4 copies and 16 at 3; its header
  gives the measurement and thresholds behind them. Rerun that measurement when
  a reader or a stage changes, edit the file, then run `synth everyday
  --update`.

`synth everyday --update` rewrites the table from the current data. Entries
that are still valid are kept; only what is missing is filled (least-loaded
suitable pages first, most constrained types first, ties by a seeded hash) and
only what the per-page balance needs is moved, along the shortest chain of valid
moves. It is a pure function of the data, the previous table and the seed in
the table header. Adding one page moves 4 existing entries (the new page's even
share, 280 / 67); removing one moves none or one entry besides the removed
page's own. `generate`, `plan` and `score --subset` refuse a table that does not
fit the current pages and rules and say to run `--update`. `--everyday DIR`
points all of these commands at another data directory.

### Duplex sheets (`synth duplex`)

```sh
./target/release/synth duplex [--clean out/clean] [--out out-duplex] [--seed N]
```

Renders 228 duplex sheets from 76 cases at three bleed strengths (0.10, 0.18
and 0.28), for measuring `scand`'s show-through removal and blank check:

| Back | Cases |
|---|---|
| another printed page | 8 |
| blank paper | 5 |
| light grey text | 2 |
| a faded page | 3 |
| blank paper with one faint mark of its own, 8, 15, 25 or 40 grey levels below the paper where its ink is full | 58 |

The marks are framed stamped words (about 4 mm high) anywhere well inside the
page (20 cases), stamps over the other side's print (at least 40 % of their ink
within 3 px of it seen from behind; 8 cases) or on bare paper (none within 12
px; 12 cases), and non-text marks (a few curved pen strokes about 0.4 mm wide,
at 15, 25 and 40 grey levels) over print or on bare paper (18 cases). A
sheet's seed is its place in the case list, so new cases go at the end and the
earlier sheets' images stay as they are.

Each side is its own page times the other side seen from behind: mirrored left
to right, shifted by the sheet's registration offset (the same offset seen from
both faces), blurred by the paper and darkened by the strength; then paper
tint, fibre texture, sensor noise and JPEG coding. Per sheet it writes
`<case>__front.jpg` and `<case>__back.jpg`, each with `<image>.truth.json`
(page, partner, strength, offset, faded, truth lines and line boxes, and on a
marked back the mark: its kind, `stamp` or `strokes`, the stamped word, its
contrast and box, where it was asked to lie, the share of its ink within 3 px
of the other side's print and whether it is on bare paper) and
`<image>.ink.png` (per pixel 0 where the side's own print or mark is, 128 where
only the other side's print or mark is, as it lies behind the paper, 255
elsewhere), and one `pairs.txt` with `front back` per line.

`examples/bleed_eval.rs` in the `scand` crate reads them (`--truth`) and clears
each sheet as a run does. It labels each Vision word real, mixed, bleed-through
or noise from the ink labels and reports what was removed of each; which sides
the blank check would drop with `--blank-check ocr` and with `show-through`
(with its own-mark guard and without it), per bleed strength for blank backs
and printed sides and per mark kind, place and contrast for marked backs; what
the paint leaves of the marks; and timings. A missing or malformed truth record
ends the run with an error. Run it from `tools/synth` after building the
`scand` example (`cargo build --release --example bleed_eval` in the repository
root):

```sh
cd out-duplex && xargs ../../../target/release/examples/bleed_eval --truth < pairs.txt
```

Run `cargo test`, `cargo clippy --all-targets -- -D warnings` and `cargo fmt
--check` inside `tools/synth` to check the crate.

## Private OCR corpus survey: `tools/corpus`

`tools/corpus` is a separate, macOS-only Rust crate (own `Cargo.toml` and
`target/`; `scand` does not depend on it). It surveys the PDFs under a home
folder from their structure alone and writes candidate lists for a private OCR
test corpus: real scans (page size, image dpi, colour or bilevel, codec, whether
an earlier OCR layer exists) and software-made documents (count features and a
`likely_paperwork` score that separates statements, bills and letters from
books, papers and slide decks). The survey reads PDFs with `lopdf` and never
extracts or stores document text: its lists hold paths, sizes, dates, numbers,
class names, producer strings and one yes/no per keyword group. (The curation
commands further down do keep Vision's text of the pages they read, in the
private output folder only.)

```sh
cd tools/corpus
cargo build --release
./target/release/corpus --out ../../private/corpus --exclude "$(git rev-parse --show-toplevel)"   # needs read access to $HOME
```

`../../private/` is git-ignored. Options: `--out DIR` (required), `--home DIR`
(the folder surveyed; default `$HOME`), `--exclude DIR` (repeatable),
`--threads N` (files analysed at once, 1 to 6; default 6) and `--limit N`
(analyse only the first N files in path order). The run lists PDFs from
Spotlight plus a walk of Desktop, Documents, Downloads and `Library/CloudStorage`
(leaving out the excluded folders, `target/`, `node_modules/`, `.app` bundles,
`~/Library` apart from `CloudStorage`, and the Trash), skips cloud placeholders
without opening them (`SF_DATALESS`, so nothing is downloaded), and analyses at
most 200 pages per file, with a per-file time limit. It writes
`scans.tsv` (every file with at least one scan page, with its scan page count
and a `folder_group`), `scan_folders.tsv` (one row per folder group, to keep or
drop a whole folder with one mark), `born_digital.tsv`, `images.tsv`
(Spotlight metadata only), `not_downloaded.tsv` (the cloud placeholders, ranked
by a weak `scan_hint` from their names and size), `skipped.tsv`,
`duplicates.tsv`, `pages.jsonl` (per page of every analysed file: pixel size,
dpi, colour mode, codec and text-layer flag of the page image), `summary.txt`
and a `README.txt` that explains every column and how to mark rows to keep. Every
list carries ten `name_*` yes/no columns from whole words in the file and
folder names (scan, signed, receipt, fax, invoice, statement, tax, bill,
letter, contract); they feed `likely_paperwork` and `scan_hint` but never change
a structural class. Scan rows also carry `producer_os` (`ios` or `macos`, from
the producer string; `ios` makes a scan a likely phone capture), `pixels_w`,
`pixels_h` and `dpi_unreliable` (images placed at one pixel per point).

`--materialize` is opt-in and downloads the cloud placeholders by reading each
one, which makes the system's own File Provider client fetch it; the file is
then classified like any other and left downloaded (nothing is evicted).
`--fetch-concurrency N` (default 4, at most 16) bounds the downloads, apart
from the analysis threads; a download is abandoned after `--fetch-timeout`
seconds (default 60) plus `--fetch-timeout-per-mib` seconds per MiB (default 2),
and recorded in `skipped.tsv` as `download_timeout`, or `download_failed` for
a read error. A burst of errors (5 among the last 10 results) halves the
concurrency and pauses the pass for 30 s, doubling per burst in a row up to
5 min; 5 bursts in a row stop the pass. Files that failed are tried once more,
alone, at the end; those that still fail stay in `not_downloaded.tsv` as well.
Progress goes to stderr as counts and bytes. A second run only fetches what is
still a placeholder. `--max-downloads N` fetches only the N smallest
placeholders, and `--materialize-only` downloads and exits without analysing or
writing lists, to try the download on a few files first.

Four more commands turn the lists into a reviewed sample of real scanned pages.
They run on the survey folder, read the user's files read-only, use only Apple
Vision on this Mac, and write everything under that (git-ignored) folder:

```sh
./target/release/corpus triage --dir ../../private/corpus [--threads 6] [--cap 40] [--dpi 150] [--limit N] [--include-repos]   # Vision; needs read access to $HOME
./target/release/corpus sample --dir ../../private/corpus [--rules kinds.rules] [--target-pages 400] [--per-stratum 3] [--seed 1] [--hw-per-grade 6] [--hw-candidates 12] [--include-repos]
./target/release/corpus gallery --dir ../../private/corpus [--threads 6]    # open private/corpus/gallery/index.html
./target/release/corpus apply-selection --dir ../../private/corpus ../../private/corpus/selection.json
```

`triage` takes one copy of each scan document in `scans.tsv` (files in
development checkouts are left out unless `--include-repos`; `--limit N` takes
the first N documents), renders its scan pages at 150 dpi (`--dpi`, 50 to 400)
with CoreGraphics (all of them up to 40, `--cap`; past that the first 6, the
last 6 and every k-th page between, at most `--cap` in all), reads them with
Vision on up to 6 threads, and keeps each page's lines, word boxes, dark-pixel
share, a coarse ink grid and its horizontal rules in `triage/cache/`, one JSON
file per document keyed by the file's SHA-256. A second run reads only pages
the cache lacks. `triage/index.tsv` maps paths to hashes and status;
`triage/summary.txt` counts pages and failures. `sample` computes per-page
features from the cache (word and line counts, digit share, amounts,
percentages, dates, numbers aligned in columns, title-size type, text coverage,
blank pages, signature cues: signing phrases, short rules and ink with no text
near it, text angle), gives pages the roles `cover`, `first_text`, `signature`,
`numbers`, `toc`, `blank` or `other`, and gives each document a kind (one of the
23 in `tools/corpus/kinds.rules`, or `unknown`) from the weighted keyword
groups and statistics conditions there. The rules file is built into the
program; `--rules FILE` replaces it, and its header documents the format
(`param NAME N` lines name thresholds that a `stat` condition uses as
`$NAME`). `sample` then proposes documents stratified by kind and capture
source (phone, scanner, Mac or other; dpi group; colour mode): every
kind first gets 3 documents where it has them, then kinds take turns adding
one from a source they have fewer than `--per-stratum` (default 3) of, each
choice preferring a new source, folder group, year and a confident kind, until
`--target-pages` (default 400) is reached; near-duplicates (first-page
shingles over 0.8 alike within a kind, such as monthly statements of one
account) give at most 2 documents. A document with at most 6 scan pages is
proposed whole; a longer one by its cover, first body page, up to 3 signature
pages, its top numbers pages (3, or 6 for corporate deals, brokerage
statements and tax forms) and one ordinary page. The choice is deterministic
for a `--seed`. A handwriting stratum (below) is added on top of that. It
writes `documents.tsv`, `sample.tsv`, `handwriting.tsv` (one row per triaged
page with its grade, scores and evidence counts), `sample_summary.txt` (counts
only) and `sample.json`. When a `sample.json` from an earlier run exists, what
it proposed stays proposed with the same pages, the candidates it listed stay
listed, and its gallery storage key is kept; one without a stored key is first
copied once to `sample.prev.json`.

Handwriting. `triage` also measures every page for handwriting from the
re-rendered pixels and Vision's cached lines (a cache written without that
measurement is completed by a pass that renders the pages only). `sample` turns
the evidence into one score per grade for each page: `handwritten_page` (most
of the ink is handwriting), `filled_form` (handwriting on the field rules, in
the drawn boxes and beside the labels of a printed form) and `annotated` (a
little handwriting on an otherwise printed page); a page has the grade whose
score is 0.5 or more, in that order, else `none`. A bare signature keeps the
`signature` role and grades `none`. The evidence is ink that is neither print
nor picture: long runs of ink (rules, box edges, bar-code bars) are removed so
a stroke over a form line stands alone, photo and dense graphic blocks are
masked, and what is left is split into pieces. A piece counts when it is long,
thin, curved and winding (a pen's path). Pieces form clusters; a cluster counts
as handwriting when it has such a piece, when its marks sit off a common
baseline, or when it is blue pen on a colour scan. Lines that Vision read count
when their marks sit off a baseline in at least 3 lines and half of the page's
lines. A page that is largely picture has its scores cut. The thresholds are
named constants in `src/handwriting.rs`, set on drawn synthetic strokes only (no
real handwriting was seen), so the grades are candidates for review, not
labels: expect misses for neat print-like handwriting on a regular baseline,
and false hits for diagrams, circular stamps and large logo swooshes. The
`handwritten_note` kind needs stroke evidence on the pages (`hw_share`), and
`photo_or_graphic` takes documents whose pages are mostly picture
(`graphic_share`).

The handwriting stratum adds to the proposal, never removes: for each grade it
makes sure at least `--hw-per-grade` documents (default 6) have a proposed
page of that grade where the triaged pages have that many, by picking the best
scoring pages (up to 2) of documents already proposed first, then adding
documents, preferring kinds the grade has not reached, then the highest score.
`--hw-candidates` (default 12) sets how many more documents per grade are
listed for the gallery. `sample_summary.txt` counts pages and documents per
grade and score band and what the stratum added.

`gallery` writes `gallery/index.html` with JPEG thumbnails in `gallery/img/`
(zoom pictures of gray and bilevel scans are rendered in gray; a
`gallery/img/.zoom-rev` marker makes a change of that recipe render the zoom
pictures again under the same names). The page loads nothing from the network.
It shows a "Handwriting candidates" group at the top (the pages graded as
handwriting, best score first: confirm a page, change its grade or mark it not
handwriting; "add document" for a document not yet proposed), then documents
grouped by kind with their proposed pages pre-ticked, a grade badge and grade
control on every page tile, the other pages read in a collapsed strip, a
per-document kind correction, drop and note, a per-kind "need more of these",
filters by kind, source, role and handwriting grade, running counts, and a list
of candidates for kinds with fewer than 3 documents selected. Keys: `j`/`k`
(document), `h`/`l` (page), `x` (toggle page), `d` (drop) and `1`/`2`/`3`/`0`
(grade of the page: handwritten, form, annotated, none; `=` confirms the
proposed grade, `u` clears the correction). "Export selection" downloads
`selection.json`; "Import selection" loads one back. The review state is kept in
the browser's local storage under a key stored in `sample.json`, so
regenerating the gallery keeps a review in progress: document ids (the first 16
hex digits of the file's SHA-256), page numbers and the key stay valid, every
page proposed before stays proposed, and pages the stratum newly proposes are
ticked. Before it writes, `gallery` copies an existing `index.html` once to
`index.prev.html`.

`apply-selection` writes `selected_pages.tsv` and one PNG per selected page in
`selected/`, with `selected/manifest.tsv` and `handwriting_review.tsv` (every
grade the reviewer set or confirmed, selected page or not). The manifest has one
row per page: `page_id` (`<doc_id>-p<page>`, the PNG's name without `.png`),
`doc_id` (first 16 hex digits of the file's SHA-256), `png`, `sha256`, `page`
(the PDF page number), pixel size (`px_w`, `px_h`), `dpi_x`, `dpi_y`, `colour`,
`codec`, `method` and `detail` (the pixels are the embedded image, or a
rendering and why), `kind`, `role` (what the page was picked for), `roles` (all
its roles, joined by `+`), `handwriting` (grade), `hw_score` (the grade's score)
and `capture` (the document's capture source). `hw_score` and `capture` are
empty for a gallery `selection.json`, which does not carry them.
`corpus apply-selection --dir DIR --approve-proposal SAMPLE.json` takes the
proposal in a sample file (`sample.json`, or an earlier copy such as
`sample.prev.json`) as the selection instead: every proposed page of every
proposed document is approved as proposed, its roles and kind come from the
sample file, and its handwriting grade and score from the triage cache as it is
now (the sample file's own grade for a page the cache holds no current evidence
for; the count is printed). A page that is one page-sized JPEG,
JPEG 2000, CCITT G4 or raw
image is written at that image's own pixels, turned losslessly to upright when
the page shows it turned; any other page is rendered at its image's dpi (300
when it has none).

`src/cg.rs` is the one file of the crate allowed `unsafe` (CoreGraphics and
ImageIO calls). Run `cargo test`, `cargo clippy --all-targets -- -D warnings`
and `cargo fmt --check` inside `tools/corpus` to check the crate; the tests
build synthetic scanned documents (and use `tools/synth/out-realistic/clean`
when it exists), and the Vision-backed ones print `SKIPPED:` inside the Claude
command sandbox.

## Reader panel: `tools/panel`

`tools/panel` is a separate, macOS-only Rust crate (own `Cargo.toml` and
`target/`; it depends on `scand` by path, and `scand` does not depend on it).
It reads every page of `private/corpus/selected/` with nine independent
readers and reports how far they agree. There is no ground truth for these
pages, so agreement is the measure. From the nine readings `panel consensus`
builds a reference text per page, `panel review` draws a sample of it for a
human to rule on, and `panel score` scores any other reading against it.

```sh
cd tools/panel && cargo build --release && cd ../..
mkdir -p tools/panel/target/engines     # links to the two engine servers
ln -sf "$PWD/engine/paddle/target/release/paddle-serve" tools/panel/target/engines/
ln -sf "$PWD/engine/ovis/target/release/ovis-serve" tools/panel/target/engines/
tools/panel/target/release/panel pilot [--count 12]       # a small page set spanning the manifest -> private/corpus/panel/pilot.txt
tools/panel/target/release/panel collect --pages private/corpus/panel/pilot.txt --readers local
tools/panel/target/release/panel collect --pages private/corpus/panel/pilot.txt --readers hosted
tools/panel/target/release/panel collect                  # all pages, all nine readers
tools/panel/target/release/panel status [--pages FILE]    # per reader, how many pages are ok, empty, refused, failed, timed out, pending
tools/panel/target/release/panel report [--pages FILE]
tools/panel/target/release/panel orient                   # orientation, Vision geometry, upright copies
tools/panel/target/release/panel collect --upright --readers hosted,vision   # re-read the turned pages upright
tools/panel/target/release/panel consensus                # reference texts and report
tools/panel/target/release/panel consensus --explain      # why tokens do not settle, each rule's effect (writes nothing)
tools/panel/target/release/panel review                   # the review page for the user: disputes and the truth audit
tools/panel/target/release/panel review --rulings private/corpus/panel/review/rulings.json --out private/corpus/panel/review/review2.html
                                                          # the same draw again, with the rulings so far embedded
tools/panel/target/release/panel apply-rulings            # after exporting rulings.json from the page
tools/panel/target/release/panel estimate                 # per bucket, how often the winner was right (writes nothing)
tools/panel/target/release/panel rulings-report           # per reader, how often it agrees with the rulings (writes nothing)
tools/panel/target/release/panel locate-check             # how well the review page locates tokens (writes nothing)
tools/panel/target/release/panel accept --bucket KEY      # accept a dispute bucket that its sample proves
tools/panel/target/release/panel score --reading DIR      # score any <page_id>.txt folder ([--geometry]: Vision-form .json)
tools/panel/target/release/panel orderfree --reader NAME=DIR ...   # ordered score and order-free recall side by side
tools/panel/target/release/panel diag --run DIR           # where scand's correction loses what its readers hold (counts only)
tools/panel/target/release/panel diag-orderfree --run DIR # the same two scores for every reading a diag run holds
tools/panel/target/release/panel diag-missed --run DIR    # where Vision's missing words are, and what the missed-words stage holds
```

Run it from the repository root (the default folders are relative to it).
Options common to most commands: `--selected DIR` (the selected pages and their
`manifest.tsv`; default `private/corpus/selected`), `--root DIR` (the panel's
store; default `private/corpus/panel`), `--pages FILE` (one page id per line:
only these pages) and `--upright` (the upright copies of the turned pages, in
their own store; see `panel orient`). `panel diag-design` and the experiment
commands in "Other experiment commands" below complete the list; `panel` with
no valid command prints every usage line. Apple Vision (in `collect`, `orient`)
and headless Chrome (in the browser test) do not run inside Claude Code's
command sandbox.

The readers:

| name | what | how |
|---|---|---|
| `vision` | Apple Vision | `scand::vision` defaults (accurate, `en-US`, language correction); lines put in reading order by scand's layout step, a blank line between blocks |
| `paddle` | PaddleOCR-VL 1.8 | `engine:paddle` at block scope through `scand::pipeline::prepare`: one crop per Vision layout block, as `scand process` cuts it; block readings joined in block order |
| `ovis` | OvisOCR2 | `engine:ovis` at page scope through the same pipeline: the whole page as scanned |
| `haiku`, `sonnet`, `opus` | Claude models | the Claude Code CLI (`claude -p --model <alias>`) |
| `luna`, `terra`, `sol` | OpenAI models | the same CLI, routed by the local proxy that `ANTHROPIC_BASE_URL` names |

The local engines run one batch at a time, so the two never share the GPU.
Pages go to them in chunks of up to 8 that share one resolution (scand's
`--dpi`, from the page's dpi tag, or its long side over 11 inches when the tag
gives a page longer than 17 inches).

Hosted requests use scand's stripped-down CLI setup (no tools, no MCP, no
settings files, no slash commands, no session saved, `--effort low`, one
stream-json message holding the image and the prompt), a fixed short system
prompt and one transcription prompt for all six models (`src/prompt.rs`): copy
every character as written, keep line breaks, no corrections, `[?]` for an
unreadable word, `<hw>`...`</hw>` around handwriting, no commentary. Nothing
else goes with the image: no file name, page id, kind or user detail. The child
process gets no nested-session variables and has non-essential traffic,
telemetry, error reporting and auto-update turned off. `collect` refuses to
run any hosted reader unless `ANTHROPIC_BASE_URL` names a local proxy (the
OpenAI models are reached through it).

Image preparation for the hosted readers (`src/tiles.rs`). The CLI shrinks an
image to 2000 px on its long side before sending it, and Claude's
high-resolution limit is 4784 visual tokens of 28 x 28 px, so each image is at
most 2000 px on a side and 4784 patches, at most 300 dpi of the page and at
most 3.5 MiB of PNG. A page that does not fit at full width is cut into
horizontal bands (as few as fit, at most 16): a cut goes in the middle of a
blank gap of at least 0.06 inch near the even split when there is one,
otherwise at the row with least ink, with 0.2 inch of overlap on each side. The
band readings are joined top to bottom; at an overlapped seam the last 8 lines
so far and the first 8 of the next band are matched in order (lines at least
85% alike by character distance), and each repeated line is kept once. A US
letter page at 300 dpi becomes two bands of about 235 dpi. The run log records
each page's preparation. Every PNG sent to a hosted reader, and every upright
copy, holds only the `IHDR`, `PLTE`/`tRNS` (when present), `IDAT` and `IEND`
chunks: the encoder's `eXIf` and colour chunks are dropped, and readers take the
pixels as sRGB.

Storage, under `private/corpus/panel/` (git-ignored, folders `0700`, files
`0600`). Every file is written to a temporary file and renamed over the old
one; a symbolic link in its place is replaced, not followed, and the run log is
not opened through a link.

- `readings/<reader>/<page_id>.txt`: the reading as the reader returned it
  (band readings stitched).
- `runs.jsonl`: one line per attempt: page id, reader, model id as reported,
  image preparation, request count, duration, output characters and words,
  status (`ok`, `empty`, `refused`, `failed`, `timeout`), error class, the
  SHA-256 of the image read and, for hosted readers, input, cache and output
  tokens. No text.
- `pilot.txt`, `agreement*.txt`, `agreement-pages*.tsv`: the pilot page list
  and the reports (counts and rates only).

`collect` is resumable: a page and reader with an `ok`, `empty` or `refused`
record and its reading file is skipped; `failed` and `timeout` are tried again
only with `--retry-failed`. Hosted readers run with `--workers` requests at
once per reader (default 4), `--attempts` tries per image (default 2, 10 s
apart) and `--timeout` seconds per request (default 300); a timed-out CLI's
whole process group is killed. The OpenAI readers stop taking pages when the
proxy reports the Codex weekly quota at `--quota-stop` per cent (default 95);
their remaining pages stay pending. A refusal is recognised from the API stop
reason or a short reply that opens with a refusal phrase.

`report` measures every page that has at least two usable readings. Tokens are
the reading after scand's reading cleaner (`scand::reader::sanitise`: HTML
table markup, Markdown images, code fences and bold markers), with the `<hw>`
markers removed, split on whitespace, case kept. It gives pairwise agreement (multiset overlap,
and words matched by scand's in-order word aligner), the word positions of one
in-order alignment of all readings (centre-star, around the reading that agrees
most with the others): the share where at least 7 of 9 and at least 5 of 9
readers agree, and the count with no majority; each reader's agreement with
the per-word majority; numeric tokens (digits, no letters) separately; and all
of it by kind, handwriting grade, dpi band, colour mode and capture source.
Because the alignment is in order, a reader that orders a page's blocks
differently also loses majority agreement on that page.

### Orientation: `panel orient`

Reads every selected page once with Apple Vision (scand's defaults) and keeps
its lines and word boxes in `vision/<page_id>.json`. scand's orientation
detector (`scand::orient::detect`, the direction of Vision's lines weighed by
characters) classifies each page `upright`, `90`, `180`, `270` (the clockwise
turn that brings it upright) or `unclear` (too little text, no clear
direction, or a turn that did not read upright once made). A page detected as
turned is turned pixel for pixel into `upright/images/<page_id>.png` and read
again by Vision (`vision/<page_id>.upright.json`); it counts as turned only if
the detector then finds it upright. `orientation.tsv` lists page id, class,
detector action, turn, confidence, characters and the SHA-256 of the page
image and of its upright copy; `orient --pages FILE` replaces the rows of the
listed pages and keeps the others. Each geometry file records the SHA-256 of
the image it was read from.

`collect --upright` (also `status --upright`, `report --upright`) works on
those upright copies in their own store, `upright/` (same layout, same
prompt and mechanism). The engine readers `paddle` and `ovis` need the GPU;
leave them out (`--readers hosted,vision`) while it is busy, and their pages
stay pending.

### Reference texts: `panel consensus`

Builds a "best known" reference per page from the nine readings, for use as
ground truth on real pages, and marks what stays uncertain. The rule: a token
is truth (`settled` or `probable`) only on evidence that does not depend on a
choice the algorithm made in its favour; where the evidence is unclear the
token goes to review, never silently into the truth and never silently out of
the text. The method is documented in the module docs of `src/consensus.rs`,
`src/reference.rs` and `src/rows.rs`; in short:

- Inputs: the latest usable reading of each reader. For a turned page, a
  reader's reading of the upright copy is used when it is bound to that copy
  (its run record holds the copy's SHA-256) and can be tokenised; otherwise its
  reading of the page as scanned. A reading recorded against another image is
  not used.
- Tokens: as in `report`, except that `<hw>` and `</hw>` become a handwriting
  mark on the tokens between them and a token holding `[?]` votes
  "unreadable". Tokens are compared in Unicode NFC; case, punctuation and
  digits are exact. Fill runs (`scand::correct::fill`: three or more dots,
  leaders, underscores, dashes, `=`, `~` or box-drawing characters; never
  bullets, which mask digits) are split out of the words, so
  `Contents.........1` is the tokens `Contents`, `.........` and `1`.
- Alignment: per page, the usable hosted reading with the highest mean pairwise
  agreement with the others is the backbone. Every reading is aligned to it
  with scand's word aligner; a second pass aligns every reading to the pass-one
  consensus. A page whose readers cannot be placed is reported as unaligned and
  gets no files.
- Rows and order: Apple Vision and PaddleOCR-VL read a table's columns as
  separate blocks. Their readings are rebuilt into geometric rows junction by
  junction, only where readers of two or more distinct families confirm the
  join (`src/rows.rs`). A reading's lines are re-ordered against the backbone
  only on evidence: an exact line, a unique word, or Vision's line boxes. A vote
  from a moved or rebuilt line supports the line's content, not its place, and
  such a token is flagged `order_uncertain`.
- Votes: each vote is weighted by reader and token kind (digits, word,
  punctuation). Weights are cross-fitted: pages are split into five folds by
  document, and a page is judged with weights measured on the other four folds
  only. The families are Apple Vision, PaddleOCR-VL, OvisOCR2, Claude (three
  readers) and OpenAI (three readers); for whether a word is there at all,
  PaddleOCR-VL counts as Apple Vision, because it reads only the crops of
  Vision's layout blocks. A family's weight in a column is capped at the other
  families' total, so no family alone reaches the thresholds. A reader's
  "nothing" over whole lines that readers of two or more other families have is
  set aside as its omission.
- Classes: `settled` (a text winner with two or more character families for it
  and none against, two or more presence families with a word and none with
  "nothing", at least 2/3 of the capped weight, no `[?]`, no ambiguous vote);
  `probable` (two or more families for, at most one against, more than half the
  weight, at most one `[?]`); `count` (the winner and another text differ only
  in how often a character repeats); `boundary` (the readers agree on the
  characters and differ only in token boundaries: a merge, a split, a line-end
  hyphen); `disputed` (every other text or `[?]` winner, and "nothing" winning
  against two or more readers' words); `single` ("nothing" winning against one
  reader's word); `filler` (every text in the column is a fill run: stays in
  the text, is never truth, never reviewed, and `score` ignores it). Settled and
  probable tokens are the reference's truth; count, boundary and disputed go to
  the user; single ones are sampled for the user. A token that is not settled
  records why (`why`).
- Rules: every rule that keeps tokens from settling can be switched off in code
  to measure it. `consensus --explain` prints the blocking reasons per class and
  kind and reruns the whole cross-fitted consensus with each rule off, one at a
  time and cumulatively, writing nothing. The reference is always built with
  every rule on.

Outputs under `reference/` (owner-only), written to a staging folder and
swapped in whole (a page the reference does not hold has no files):

- `<page_id>.txt`: the reference text, in backbone line order.
- `<page_id>.tokens.jsonl`: per token, its text, winner, class, kinds,
  `order_uncertain`, `exact_support` and `rebuilt_support`, the review bucket
  (fixed at build time; `null` for none), the blocking reasons, the candidates
  with their readers, handwriting marks, its location on the page (below) and
  an occurrence signature (a hash of the page, the sorted candidates, the four
  reference words before and after, and the precise box, with its ordinal and
  count on the page).
- `summary.tsv` (per page: tokens per class, readers used, backbone,
  orientation, image, handwriting label, located tokens), `handwriting.tsv` (per
  page panel label `none`/`some`/`mostly`, handwritten tokens, the manifest
  grade; a token is handwritten when two or more hosted readers, and at least
  half of those voting, marked it) and `generation.json` (the generation id: a
  hash of the method version, the fold count and every page's readings, image
  fingerprints and geometry).
- `report.txt`, counts only: tokens by class and kind, by handwriting, dpi band,
  orientation and document kind; the no-majority totals; per reader empty
  readings, re-ordering, ambiguous tokens and omissions; the reliability and
  weights; each reader's agreement with the consensus of the other eight (the
  whole procedure rerun without it, cross-fitted; agreement, not accuracy; for
  Vision and PaddleOCR-VL also "as placed", a figure conditional on the other
  readers' row evidence); the blocking reasons; the rows rebuilt; handwriting
  against the manifest grade and the user's rulings in `selection.json` (only
  `id`, `page`, `proposed` and `corrected` are read); turned pages before and
  after their upright copies; the location counts; and the review workload per
  bucket and audit stratum.

`report.txt` and `handwriting.tsv` describe the consensus as built;
`apply-rulings` updates the page files and `summary.tsv` only.

Location: the reference's tokens are aligned with Apple Vision's words, once
with Vision's lines in its own order and once in row order. An alignment pairs a
token with *some* word, and on a page of repeated text the word may be another
occurrence, so a pairing is `precise` only when the token's neighbours confirm
it (the next tokens of its reference line pair with the Vision words next to
its word, in order, with the same text, on the same Vision line or one sharing
its row; the full rules are in `src/reference.rs`). A token that is not precise
is `approx` when a precise token of its own reference line lies before or after
it (its region runs between the nearest precise words), else `unknown`. Each
token line stores `loc`, `box` (precise only), `region`, `crop` (the full width
of its row and two text lines above and below) and `repeated`. The report
counts the tokens by location.

### Review: `panel review`, `panel apply-rulings`

`review` writes `review/review.html` (or `--out FILE`), one self-contained,
owner-only page, and `frame.json` next to it (kept when it already holds this
draw's frame; a frame of another draw is first kept as `frame-<its review
id>.json`). The page is drawn from the reference as stored: the reference's
generation id binds the frame and the rulings. The page holds two kinds of item:

- *Dispute buckets* hold the tokens that need a ruling (count, disputed,
  boundary) and single-reader tokens, by the kind of the winning text, in this
  order: count differences (only where every run the candidates differ in is of
  digits, letters or mask characters `*` `#` `∗` `•` `●`); amounts whose
  candidates differ in their digits; other amounts; dates; identifiers (four or
  more digits); other numbers; words; presence (one text against "nothing" or
  `[?]`); word boundaries; punctuation; single reader (shown last).
- *Audit strata* hold the truth tokens (settled or probable, in the text), to
  measure how often the reference's truth is wrong: winning support from an
  exact line; else from a rebuilt row; else `order_uncertain`; else settled
  digits, settled words, probable digits, probable words.

A token's bucket or stratum is fixed when `consensus` builds the reference, so
rulings never move a token between buckets. Each bucket is a seeded random
sample (`--seed`, default 1): up to `--counts` (150) count differences,
`--amounts` (200) amounts whose digits differ, `--sample` (50) of every other
dispute bucket, `--audit` (150) of the settled audit strata and `--audit-other`
(100) of the other strata: at most 1,600 items. `--full` shows every dispute
item (the audit stays a sample). The *frame* (the reference's generation, the
seed and, per bucket, its population and the exact list of drawn items) is
embedded in the page, exported with the rulings and written to `frame.json`;
the review id is its hash. The first screen states, per bucket, how many items
exist and are shown, and what the sample can tell: the exact one-sided 95 %
lower bound on the winner-was-right rate if every shown winner is right, and
with one wrong.

Every item is located on its page (`src/review/locate.rs` has the rules) by the
best evidence it has, and says which, with a class number: 1 *exact* (its own
word box, or the one Vision word with its text between its nearest precise
anchors), 2 *on a located line* (an anchor on its reference line places it or
its span), 3 *between located words* (the nearest anchors before and after it
bracket a place on the page, drawn as a dashed zone), 4 *no reliable location*
(the whole page, nothing outlined; the caption says why). A located item
(classes 1 to 3) always has its own outline inside its crop. Class 4 items with
no ruling are set aside: out of the queue and of the open and progress counts,
with a box ("ask them too") that brings them back (kept with the page's
progress, off by default). The queue is: items ruled "wrong place shown" that
are shown at another place now, then items asked again (below), then the audit
strata, then the dispute buckets, last the class 4 items; within each, the
draw's order. Under the crop an item shows its reference line with the token
marked and at most one line above and below; dispute items also show the
candidates with their readers by family, and a count item says in one line what
differs, run by run.

Three kinds of item ask their own question:

- *Whole values* (`src/review/fragment.rs`): a token in a run of two to six
  adjacent tokens of one reference line that a reader read as one token or that
  two readers read with the same characters cut in other places. The item asks
  for the whole value and lists each reader's reading of the whole group. The
  answer still binds to the item's own token: the whole value is split back
  into the group's tokens and the item's piece is its answer. The ruling also
  keeps the whole value (`whole`); `apply-rulings` applies the token's answer
  only and does not change where the reference cuts the value.
- *Text present or absent* (presence items that are not whole values): "Is this
  text on the page at about this place?"
- *Table items* (`src/review/table.rs`): a token is tabular when its support
  includes a row rebuilt from geometry, its line order is uncertain, another
  token of its line has rebuilt-row support, or its Vision line is a cell of a
  grid row. It asks only for the value at its place, and shows the row as it
  lies on the page and the column's header.

Crops are greyscale JPEGs at about 150 dpi (a crop fitted to 1,500 x 900 px but
never below 100 dpi; the page steps down to 125 and then 100 dpi if it would be
over 150 MB). `review` prints the items by location class, the prior rulings
attached, re-queued and asked again, the tabular items by signal, the queue's
groups, per bucket the items drawn, done and open, and the resolution and size
of the page.

The page loads nothing: its Content-Security-Policy allows only its own script
and style (by SHA-256), `data:` images, no `<base>` and no form submission, and
the embedded items escape every `<`, `>`, `&`, U+2028 and U+2029, so no page
text can become markup or script. Open it with `open
private/corpus/panel/review/review.html`. Keys: on a dispute item, 1 to 9 choose
a reading, 0 "none of these" (type the text, Enter), x not there, u unreadable,
s skip; on an audit item, c correct, w wrong (type the right text, Enter), x,
u, s as above; on a whole value, 1 to 9 choose a reading of the whole value, 0
types it; on a presence item, y present here, 1 to 9 present but reads as
another reader's text, 0 type the reading, x not there, u unreadable. On every
item l means "wrong place shown" (a location fault, recorded in the export,
never an answer); on a class 4 item d dismisses it as such. Arrows or j/k move
(skipping set-aside items), n goes to the next open item, Esc to the overview.
Progress is kept in the browser's `localStorage` under a key bound to the
reference's generation id and the review id; "Clear progress" deletes it.
Export offers `rulings.json` (with the frame and the review id) as a download;
the browser saves it with its usual permissions (often readable by other local
users), so move it to `private/corpus/panel/review/rulings.json`. Import reads
one back.

`review --rulings FILE` embeds the rulings of a file of the same generation and
review id (the same seed and sample sizes; anything else is refused): their
items open as done and can be changed, and "Clear progress" leaves the embedded
ones. A ruling carries the *scheme* of the page that made it (the page's
scheme is 3; absent means 1). A scheme-1 ruling on a presence item, or on a whole-value item in the
amount, date, identifier or other-number bucket, is asked again (the item opens,
queued after the re-queued items); answering it keeps the earlier ruling in the
export's `superseded` list. A "wrong place shown" ruling is re-queued when the
item is located now at another place than the page it was made on showed. A new
ruling replaces the old one.

A ruling names the page, the token's occurrence signature and count, its
bucket, its candidates and the action (`panel-rulings/3`); a ruling made on the
page also carries `scheme` and, for a whole value, `whole`. A file may hold
`superseded` rulings, checked like the others and never applied.

`apply-rulings [--rulings FILE]` checks the whole file first (known keys and
types, sizes, a choice among the token's candidates, "nothing" only when
offered, no two different rulings for one token) and applies nothing if any
check fails. A ruling applies to the token with its signature and the same
candidates; after a rebuild (another generation id) only where the signature
was unique on its page then and now. Others are reported as stale. A ruled
token becomes `ruled` (with the chosen or typed text, or out of the text for
"nothing" and "not there") or `ruled_unreadable`, and keeps its candidates, its
bucket, its class and its text before; an audit answer "wrong", "not there" or
"unreadable" is a correction like any other. The changed page files and
`summary.tsv` are staged together and then renamed into place; applying the
same file again changes nothing. Rebuilding the reference drops rulings; apply
them again after `consensus`.

`estimate [--rulings FILE]` only reports. It refuses rulings of another
generation, a frame that does not hash to the review id, and populations that
differ from the reference's. Per bucket it prints the population and the items
drawn, answered, right (the ruling is the winner at build time), wrong,
unreadable (counted against the winner), cut (the winner's characters cut into
tokens in other places; counted against the winner), skipped, wrong place shown,
re-answer, untouched and stale. A bucket is eligible when every drawn item is
answered; otherwise its bound counts every unanswered item as wrong. The bound
is the exact one-sided 95 % lower bound on the right tokens in the bucket
(the finite-population Clopper-Pearson bound from the hypergeometric
distribution); a bucket shown in full has its exact rate. For the audit strata
it prints the error rate, its one-sided 95 % upper bound and the wrong truth
tokens it implies in the whole stratum, and their sums (a sum of separate
bounds, not a joint one). `accept --bucket KEY [--rulings FILE]` changes the
reference only for a dispute bucket that is eligible with a lower bound of 98 %
or more: its tokens without a ruling get class `accepted_by_sample` (the winner
kept; `score` counts them as truth).

`rulings-report [--rulings FILE]` only reports, in counts and shares: over the
answered dispute items, per reader and per bucket, how often the reader's
reading at the token is the ruling, how often the panel's winner is, how often
the ruling differs from it only in the cut, and how often the ruling is no
reader's reading.

`locate-check` (writes nothing) measures the location on every anchor: it
places each as if its box were unknown and prints per class how often the crop
holds the true box, the outline overlaps it or holds its centre. It then counts,
per class, the items with their own outline in view and the *violations* (a
place claimed, classes 1 to 3, with no outline in view), and exits with an error
if there is any violation. It also checks the whole-value splits on every page
and the table rows the consensus rebuilt against the rows the page builds from
the same line boxes.

### Scoring: `panel score`

`score --reading DIR` scores every `<page_id>.txt` in `DIR` (any reader's
folder, or a pipeline's text per page) against the reference. The order of the
reading's lines is decided once, on the whole reference, as a panel reading is
placed on a backbone (lines re-ordered only on evidence). The reading, in that
order, is placed first on the truth tokens alone and then, with its words left
over, on the other tokens, so a word cannot be taken from a truth token by a
neighbour that is not truth; merges, splits and line-end hyphens count as
correct, and are counted apart. A token whose text holds several words counts
once per word. Settled, probable, ruled and `accepted_by_sample` tokens are
truth (correct, wrong, missed, per token kind); count, boundary and disputed
tokens are reported apart against the panel's winner, another reader, neither,
or missing; words on single or ruled-absent tokens or between tokens are extra.
The placement is order-tolerant, not order-proof: `ord-lim` counts truth tokens
wrong or missed whose text the reading has among its words placed nowhere, and
the report gives the pages with any. With `--geometry`, the files are
`<page_id>.json` in Apple Vision's form; each is rebuilt into geometric rows on
the panel readers' evidence for that page and placed with its line boxes. The
tables are by handwriting label, dpi band, orientation, kind and handwriting
grade.

### Order-free scoring: `panel orderfree`

`score` places a reading on the reference in line order, so a table read by
rows by one reader and by columns by another costs the second its words.
`orderfree --reader NAME=DIR [--reader NAME=DIR ...] [--union NAME,NAME ...]
[--out FILE]` scores each reader's `<page_id>.txt` folder both ways with the
same reference tokens, roles, tokeniser and joins, and prints the two side by
side. Per page, as a multiset: a truth token is *present* if an unused readable
token of the reading has its text, or a join of the same characters (a merge, a
split, a line-end hyphen), each reading token used once; recall is present over
truth, per token kind (digit, word, punct). A readable reading token that
matched no reference token is *unmatched*; a `[?]` token is counted apart.
Review tokens are not scored (the reading has the panel's winner, another
reader's text, or neither). The output has the readers side by side (ordered
accuracy, recall, unmatched tokens), per reader and kind the truth tokens right
in order, present but out of order and absent, the union ceilings for each
`--union` (a truth token present in any of the readers), and by page class the
ordered and order-free rates. A multiset match can pair a reference token with
an equal token from another place on the page, so recall is an upper estimate
of the right word at the right place.

### Missing words: `panel diag-missed`

`diag-missed --run DIR [--extra NAME ...] [--txt NAME ...] [--cands NAME] [--dpi N]
[--out FILE] [--per-page FILE]` counts, order-free with the ordered score beside
it and split into digit tokens and other tokens, which truth tokens Apple Vision
lacks and who else has them. It reads the same run folder as `diag` (below);
each `--extra NAME` adds a run made with `scand process --expected` under
`DIR/missed/NAME/json/<dpi>.json` as a reading of its own; each `--txt NAME` adds
a reading from `DIR/missed/NAME/txt/<page_id>.txt` (lines of words, found by
page id); and `--cands NAME` names such a run made with `--show-text`, whose
`missed.words` hold every candidate of the missed-words stage with its text and
gate. The output has every reading's totals; how many pages hold 50, 80 and 95 %
of Vision's absent tokens; by page class Vision's recall, its absent tokens, and
how many of them Ovis has, Paddle has, and none of the three has; each extra
run's gain and unmatched added reading tokens (the false-addition proxy) over
the default run; and, with `--cands`, sets of candidates appended to the default
run's reading, each with its gain and unmatched count. A set's order-free count
is meaningful, its ordered one is not (its words are not in page order).
`--per-page FILE` writes one row of counts per page without the page id.
Nothing printed holds page text.

### Diagnosis: `panel diag`

`diag --run DIR [--dpi N] [--out FILE]` explains, in counts only, where what the
readers hold is lost between `scand process` with the two local readers and
Apple Vision alone, on a set of real pages. `DIR` holds `dpi.tsv` (page id and
effective dpi per line), `jpg/<page_id>.jpg`, and under `diag/` the readings
that `scand process --dump-readings` wrote for each dpi group
(`diag/dump/<dpi>/`) and its `--expected` file (`diag/json/<dpi>.json`); the
recorded default run (`cfgA/json/<dpi>.json`) and `--recover-missed` run
(`cfgB/json/<dpi>.json`) are optional. Vision reads the pages again, upright, as
`scand process` does, and scand's own `prepare_page`, `correct_with_layout` and
`decide_word` replay each page's correction on the dumped readings; no decision
is made by `panel`, and the replay is checked against the recorded words and
scand's summary. Vision's words, each reader's reading and the pipeline's text
are placed on the reference as `score` places them, and the output is one line
per key (`key`, then counts of digit, word and punct reference tokens): the
disputed and the replaced words against the reference, Vision's wrong and missed
tokens with the readers that held the reference's text and the rule that stopped
the correction, upper bounds by simulation, the form of Vision's errors, and the
words `--recover-missed` added. `--dpi N` runs one group, `--out FILE` writes
the lines to a file (created owner-only). `diag-orderfree --run DIR` gives the
`orderfree` tables for the readings `diag` holds (Vision in layout order, the
replayed pipeline, Ovis and Paddle from the dump, the recorded runs), also by the
state of the page's Ovis reading; `diag-design --run DIR` runs counterfactual
edits on the same inputs (see `src/diag/design.rs`).

### Other experiment commands

These measure `engine:ovis` and its options on real or synthetic pages and
print counts only; their module docs describe inputs and outputs.

| Command | What it measures |
|---|---|
| `panel paired --pages FILE --reader BASE=DIR --reader NAME=DIR ...` | token-by-token changes, against the reference, between a base run and other runs of the same pages, replacements included (`src/paired.rs`) |
| `panel glyph --pages FILE --run JPGDIR` | each page's print size as `--ovis-glyph-px` measures it, and the size `engine:ovis` reads it at under two pixel caps (`src/glyph.rs`) |
| `panel periodic --run TOKENSDIR` | where `engine:ovis`'s runaway guard would end each reading at other spans, from the token ids `ovis-read --out` writes (`src/periodic.rs`) |
| `panel detect --run TOKENSDIR --tokenizer tokenizer.json` | other runaway rules (tail repeat, hybrid) replayed on the same token ids, with their false positives (`src/detect.rs`) |
| `panel draft --pages FILE --run SCANDRUN --tokenizer tokenizer.json` | whether lookup-drafted speculative decoding would speed up the Ovis reader, simulated offline on its own greedy tokens (`src/draft.rs`) |

`paired`, `periodic`, `detect` and `draft` also take `--out FILE` and
`--per-page FILE`. Apple Vision does not run inside Claude Code's command
sandbox, which affects `collect`, `orient`, `diag*` and `glyph`.

Run `cargo test`, `cargo clippy --all-targets -- -D warnings` and
`cargo fmt --check` inside `tools/panel` to check the crate. The tests use
made-up text, fake CLI scripts, fake readers and blank page images only; no
test sends a request. `cargo test -- --ignored` also runs the review page's
script in headless Google Chrome (`PANEL_CHROME` names another binary) against
made-up pages: the keys, export and import, progress, set-aside items, items
asked again, the whole-value split against the Rust one, and hostile page text
that must stay text under the page's Content-Security-Policy. The location
tests build synthetic pages with every word's box known, let Vision drop or
misread words at random, and check that no precise box is ever another
occurrence's.

## Development gate

All five must pass, in the repository root, before a change is done:

```sh
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
```

`engine/ovis`, `engine/paddle`, `engine/lookup-draft`, `tools/corpus`,
`tools/synth` and `tools/panel` are separate crates (not workspace members);
run `cargo test`, `cargo clippy --all-targets -- -D warnings` and `cargo fmt
--check` inside the directory of one you changed.

The tests that need Apple Vision or ImageIO skip themselves inside the Claude
command sandbox (where `SANDBOX_RUNTIME` is set) and print `SKIPPED:` lines. A
verification run is made outside the sandbox with `REQUIRE_VISION=1`, which
turns every such skip into a failure, so a run that passes has run them all:

```sh
REQUIRE_VISION=1 cargo test
```

Every test that uses Vision starts with the Vision self-check of its own test
binary (`scand::vision::health::vision_for_test`). Each test binary name
(`vision_page-<hash>` and so on) compiles its own Vision model the first time
it runs, with its own chance of damage. If the model is damaged, the test
binary removes its own model cache and runs itself again with the same
arguments (its output says so; at most 14 cache removals); if that does not
help, its Vision tests fail with "Vision model cache damaged for this test
binary".

### Measurement hygiene

Each executable name has its own compiled Vision model, and a damaged one
loses text without an error. Before a measurement campaign, check every
binary that will read with Vision, under the name it will run as:

```sh
scand doctor                 # the scand binary
scand doctor --repair        # if it says DAMAGED
REQUIRE_VISION=1 cargo test  # the test binaries (each checks itself)
```

`corpus triage` and `panel collect` run the same check (and repair) when
they start; their log shows the verdict. A binary copied or linked under a
new name compiles a new model on first use, so check it again.

The daemon's idle unloading is measured by an ignored test
(`measure_idle_unloading`, `src/daemon/measure.rs`) that runs the release
`scand`, both engines and a scanner on loopback (DESIGN.md, "The job worker"),
with the engines loading from their default model folder, load-time check
included. It reports per job the time from the scan's start and from its end to
the published PDF, and the memory of the daemon, the worker and the engine
servers when idle, during a job and after the worker was released. Run it
outside the sandbox. A scratch home installed with `--home` provides the
programs and the models (put the pinned files, or APFS clones of them, in that
home's `.lmstudio/models` first; `cp -c` clones). The daemon runs as a copy
under another name, so that it has its own Vision model (under `HOME`
overridden, `doctor --repair` could not get a sound model for one named
`scand`):

```sh
./install.sh --home "$H" --no-download --no-sign
A="$H/Applications/Scand.app/Contents/MacOS"
mkdir -p "$H/m" && cp "$A/scand" "$H/m/scandm" && cp "$A/scand-apple-name" "$H/m/"
HOME="$H" "$H/m/scandm" doctor --repair
cargo test --release --lib --no-run    # prints the test binary's path
HOME="$H" SCAND_MEASURE_BIN="$H/m/scandm" SCAND_MEASURE_ENGINES="$A" \
SCAND_MEASURE_PAGES=/path/to/jpegs target/release/deps/scand-<hash> \
    measure_idle_unloading --ignored --nocapture
```

Optional: `SCAND_MEASURE_IDLE` (the idle time in seconds; default 20) and
`SCAND_MEASURE_SIDE_SECONDS` (how long the fake scanner takes per side; default
4).

## Credits and licences

`scand` (the root crate) and `tools/corpus`, `tools/synth` and
`spikes/vision-objc2` are licensed under the Apache License 2.0
([LICENSE](LICENSE)).

`engine/ovis`, `engine/paddle`, `engine/lookup-draft` and `tools/panel` are
licensed GPL-3.0-or-later (the `LICENSE` in each directory). They contain code
adapted from erisinky, a GPL-3.0-or-later project: the Metal compute wrapper
in both engines' `src/sys.rs`, the argmax kernels in
`engine/paddle/src/text.metal`, and the BPE merge loop in
`engine/lookup-draft/src/bpe.rs` (linked by the Ovis engine and by
`tools/panel`). `scand` runs the engines as separate processes over a pipe
(`ovis-serve`, `paddle-serve`) and links none of their code, so it stays
Apache-2.0.

Work this repository uses or adapts (the notices the licences require are in
[NOTICE](NOTICE)):

| Project | Licence | Used |
|---|---|---|
| erisinky, <https://github.com/Eriskii/erisinky> | GPL-3.0-or-later | as above |
| MLX, Apple Inc., <https://github.com/ml-explore/mlx> | MIT | in both engines: the structure of the steel GEMM and attention kernels, the summation order of the quantised matrix-vector product (qmv), the numerics of 8-bit affine dequantisation, and the erff of `mlx/backend/metal/kernels/erf.h` |
| mlx-vlm, Prince Canuma, <https://github.com/Neywa-Labs/mlx-vlm> | MIT | the packed Gated DeltaNet scan kernel of `mlx_vlm/models/qwen3_5/gated_delta.py`, ported to `engine/ovis/src/kernels/text.metal`; the Python reference runs (`engine/*/ref/`) |
| mlx-lm, Apple Inc., <https://github.com/ml-explore/mlx-lm> | MIT | the origin of that kernel, which mlx-vlm vendors from it |
| Pillow, <https://github.com/python-pillow/Pillow> | MIT-CMU | the 8-bit bicubic resample, ported to both engines' `src/preprocess.rs` |
| Hugging Face transformers, <https://github.com/huggingface/transformers> | Apache-2.0 | `smart_resize` of `qwen2_vl/image_processing_qwen2_vl.py`, ported to `engine/ovis/src/preprocess.rs` |
| PaddleOCR-VL processor code, PaddlePaddle Authors, <https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8> | Apache-2.0 | `smart_resize` of `image_processing_paddleocr_vl.py`, ported to `engine/paddle/src/preprocess.rs` |
| OvisOCR2, ATH-MaaS, <https://huggingface.co/ATH-MaaS/OvisOCR2> | Apache-2.0 | the model card's prompt and output post-processing (`engine/ovis/src/prompt.rs`, `engine/ovis/src/tokenizer.rs`) |
| Norbert Juffa's erff, <https://stackoverflow.com/a/35148199> | CC BY-SA 4.0 | through MLX, the erf of both engines' GELU |

Models. The repository contains no model weights. The engines read weights
that another tool such as LM Studio has downloaded, or that `scand install`
downloads from Hugging Face, at the revisions pinned in
[`models.json`](models.json) (see **Models** under "Install, update,
uninstall"); they are governed by their own licences:

- `sahilchachra/ovisocr2-int8-mlx` at revision `71dfdc08b499` (Apache-2.0,
  <https://huggingface.co/sahilchachra/ovisocr2-int8-mlx>), a conversion of
  `ATH-MaaS/OvisOCR2` (Apache-2.0), based on `Qwen/Qwen3.5-0.8B` (Apache-2.0,
  <https://huggingface.co/Qwen/Qwen3.5-0.8B>).
- `mlx-community/PaddleOCR-VL-1.8-8bit` at revision `4c7db27f2445`
  (Apache-2.0, <https://huggingface.co/mlx-community/PaddleOCR-VL-1.8-8bit>),
  a conversion of `PaddlePaddle/PaddleOCR-VL-1.8` (Baidu, Apache-2.0).
