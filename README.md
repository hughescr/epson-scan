# scand

Put a document in the feeder of an Epson ES-C320W scanner, and a named,
searchable PDF appears on your Desktop. `scand` is a background program for
macOS that notices the loaded feeder, scans every page over the local
network, reads the text with Apple Vision (optionally checked by local OCR
models) and names the file with the language model that macOS runs locally.
Everything runs on the Mac: no page, text or name goes to a cloud service
unless you choose a hosted model.

`scand` talks to the scanner over ESC/I-2. The design, measured scanner
facts, and open questions are in [DESIGN.md](DESIGN.md); licences and credits
are at the end of this file ([Credits and licences](#credits-and-licences)).

To install it as an app (`/Applications/Scand.app`) whose scanner monitor
starts at login, or to update it after `git pull`, run `./install.sh` in the
checkout; to uninstall, delete Scand from the Applications folder ([Install,
update, uninstall](#install-update-uninstall)). What to expect, with measured
memory and times, is in [Compatibility and what to
expect](#compatibility-and-what-to-expect).

## Compatibility and what to expect

The figures below were measured on one Mac with an Apple M3 Max. Other
processors will differ, mostly in the time the models take to read.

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
paper in the feeder, before any other scanning app (Image Capture, Epson's
software) gets the chance. To use another app, stop the service first:
`launchctl kill TERM gui/$(id -u)/com.rungie.scand` (a scan in progress
finishes first). It stays stopped until you open Scand from the Applications
folder or log in again. Quitting the Scand window does not stop it, and
`scand` has no pause command of its own (the same stop and start are in [The
config file](#the-config-file)).

To uninstall, delete Scand from the Applications folder, or run `scand
uninstall` ([Install, update, uninstall](#install-update-uninstall)).

### Memory

Figures are the physical footprint of all `scand` processes together,
measured once a second.

- Idle, waiting for paper: about 4 MB. The models are not loaded. The window
  app, if left open, adds about 20 MB.
- During a job with the two local reading engines (`"readers":
  ["engine:paddle", "engine:ovis"]`, which a fresh install writes to the
  configuration): the peak was about 7.3 GB for a job of 9 sheets (18 sides)
  at 300 dpi and about 6.9 GB for a job of 10 sheets at 200 dpi. The peak
  grew only mildly with the number of sheets in these runs.
- After the job, the models leave memory: with no job for 60 seconds
  (`idle_unload_seconds`, default 60) the job worker ends, and the footprint
  returns to idle ([Models are loaded only while needed](#run-in-the-background-scand-daemon)).

The peak at 300 dpi, by process:

| Process | Peak |
| --- | --- |
| whole-page engine (`ovis-serve`) | 5.9 GB |
| block engine (`paddle-serve`) | 2.0 GB |
| job worker | 1.3 GB |
| menu bar item | 0.28 GB: graphics memory of the macOS symbol animation; freed when the job ends |
| naming program | 0.18 GB |

Not yet measured: a configuration with no `readers`, which is what the
program uses when the configuration file names none (Apple Vision alone, no
local engines).

With both local engines, a Mac with 16 GB of memory is a practical minimum.
That is the author's judgement from the 7.3 GB peak, not a tested minimum.

### Time

From loading paper to the PDF appearing, at 300 dpi in colour, both sides,
with both local engines:

| Sheets (sides) | Feeding | Reading | Naming | Page pictures and PDF | Total |
| --- | --- | --- | --- | --- | --- |
| 1 (2) | 10 s | 11 s | 3 s | 4 s | about 28 s |
| 3 (6) | 16 s | 31 s | 3 s | 15 s | about 65 s |
| 10 (20) | 45 s | 89 s | 3 s | 28 s | about 166 s |

The first time the service starts after an install, macOS asks once for
access to the Desktop folder and to the local network. Nothing is scanned
until you have answered ([macOS permissions](#macos-permissions)).

Known limitation: feeding currently takes about 4.5 s per sheet, which is
slower than the scanner's rated speed. This is under investigation.

### Wi-Fi

The scanner supports 2.4 GHz and 5 GHz, not 6 GHz. During Wi-Fi setup it
lists each access point radio separately and binds to the one you choose, not
to the network name, so it stays on that radio and band and does not roam.
Feeding was as fast on 2.4 GHz as on 5 GHz in these tests.

## Probe

`scand probe <host> [--record <file>]` connects to `<host>:1865`, runs `INFO`,
`CAPA` and `STAT` (read-only; it never sends `PARA` or `TRDT`), prints every
token, and exits non-zero on error. `--record` also writes a byte transcript of
the session (format in `src/esci2/transcript.rs`) for the fake-scanner tests.

## PDF writer

`scand::pdf::PdfWriter` streams a multi-page PDF to any `io::Write`, one
call per scanned side: `add_page` embeds the scanner's JPEG as-is
(`DCTDecode`), `add_picture_page` a re-encoded page picture (JPEG or JPEG
2000, `JPXDecode`), `add_layered_page` draws a layered page
(background, picture regions, and the ink, one flat colour per ink through a
1-bit CCITT Group 4 stencil, the default and every black-and-white page, or
through a soft mask, `/SMask`, with `--pdf-edges soft` or `soft2`; see
**Page pictures** below), and the OCR text becomes invisible text
(render mode 3) in an embedded glyphless font, so search and selection work in
any language. Module docs in `src/pdf.rs`; the font is documented in
`src/pdf/font.rs`; the page pictures in `src/pageimage.rs`.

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
    [--orientation auto|off|0|90|180|270] [--allow-damaged-vision] \
    [--recover-missed | --no-recover-missed] [--vision-timeout SECS] \
    [--duplex] [--bleed-through remove|keep] \
    [--page-geometry mac|none] [--paper-size letter|legal|a4] \
    [--pdf-images layered|recompressed|original] [--pdf-edges sharp|soft|soft2] \
    [--tiebreak SPEC]... [--tiebreak-context document|paragraph|none] \
    [--tiebreak-omissions] PAGE.jpg...
```

`--page-geometry mac` says the images are the scanner's whole frames (taken
with its deskew and crop off, as `scand scan` takes them by default): each
sheet, with `--duplex` a front and the back after it, is straightened and
placed on an exact `--paper-size` page (`letter` by default) before anything
reads it, as in `scand scan` (one `page geometry:` line per sheet). `none`,
the default here, reads the images as they are.

Runs the whole OCR pipeline on scanner JPEGs and writes one searchable PDF
(macOS only: it uses Apple Vision). Per page, Vision reads the words, the
layout step orders them into blocks, each `--reader` transcribes the page or
its blocks blind (see scope below), and `correct` merges the readings into
Vision's words: a word is replaced only where two readers agree and the new text
is similar to Vision's (normalised edit distance of at most 0.5); a
disagreement, or an agreement on a dissimilar text, is a dispute and keeps
Vision's word unless a `--tiebreak` tier settles it (see below); a word with an
ASCII digit needs two agreeing readers. A word where two of the texts
(Vision's and the readers') differ only in how many times a character repeats
(`***-**-5336` and `***-***-5336`, `1000` and `10000`, `Helo` and `Hello`: equal
once every run of one character is collapsed to one) is never replaced, however
many readers agree: readers miscount such runs, and two can agree on the same
wrong count. It is a *count dispute*, keeps Vision's word, and is labelled
`(count)` in the summary. A repeated group (`*-*-*`) is not a run, and a run
spread over several words (`. . .`, `* * *`) is aligned word by word as any
text is. A reader's word that differs from Vision's word only in a *fill run*
(three or more dots, leaders, underscores, dashes or rules, `=` or `~`, of one
family on both sides) counts as the same word: `Total.....100` against
`Total...100`, `wait...` against `wait…`, `Name:____` against
`Name:__________`. Vision's text is kept, the reader confirms it, and nobody
is asked to count dots. The text around the runs must be byte-identical, so
`wait...` against `wait`, `end.____` against `end____`, dots against
underscores, `A---B` against `A----B` (dashes between letters or digits are a
separator) and bullets (`••••1234`, a mask, never fill) are decided as before.
Nothing is rewritten or deleted because of fill. A reader that cuts a leader
into a word of its own (`Title` `.....` `12` against Vision's `Title.....12`)
or leaves it out is aligned as any reading is, which can leave a dispute
(DESIGN.md, "Fill-equal is `Same`").
Texts are compared trimmed, case-sensitive and by exact Unicode character,
with no normalization, so a count slip together with any other difference (a
different dash, `***–**–4821` against `***-***-4821`, a case, punctuation or
full-width difference) is an ordinary difference, decided by the other rules.
With no `--reader` the text layer is
Vision's own, in block order. A per-page summary goes to stderr: words,
replaced, disputed (and how many on a count), held (by the digit rule, or as dissimilar), discarded
readings and why, readings kept re-ordered, the crops cut, and per reader the
scope, calls made, calls failed, readings the guardrail dropped, readings kept
re-ordered, and wall time. A page reader is not asked about a page on which
Vision found no word once the bleed-through step is done, when the page is
sent to it after Vision answers (a side whose other side is checked for
bleed-through, a turned or tagged page, a reader of reshaped pages): its
reading could only confirm or dispute words the page does not have. Its
line then says `not asked: Vision found no words to confirm or dispute`,
which is no failure, and the other pages go in the same batches. A page
sent while Vision reads it (stored upright, no other side to check) is read
as before. Details are in the module
docs of `src/pipeline.rs`.

Stage timings go to stderr too (and to the daemon's log), numbers and reader
labels only: one `engine request:` line per engine request (items sent, the
server's own phase timings: preparation, vision, prefill, decode, steps,
tokens and wall, with PaddleOCR-VL's batches and patches or OvisOCR2's pages
and rows; the server's and `scand`'s seconds), then

```
timings: vision pass 1 S s; bleed-through S s; layout+crop+encode S s; correction S s
timings: lane wait after the cutting: READER S s (N items in C lane calls, busy S s); ...
timings: missed words: planning S s (S s of it on N pages beside the readers); waited S s for it after the readers; witness S s; finish S s
timings: PDF write S s
```

with page geometry `mac` `timings: page geometry S s`, and with `scand scan`
and the daemon `timings: blank check S s` and
`timings: naming S s`, and, right after `scanned N sides`, one line on the
feeding:

```
timings: feeding S s: M MB in N data polls (R MB/s over receive time), reply wait S s (max S s), receive S s, storing S s (max S s), idle S s and reply wait S s in N empty polls; sides M/M/M MB, S/S/S s (min/median/max)
```

It says whether the scanner or `scand` limits the feeding. The feeding time runs
from the first `IMG ` request to the moment the polling loop exits, after the
reply that ends the job (or the error that ends it), so the waits that follow
the last page end are inside it. The reply wait is the time
from sending an `IMG ` request to reading its reply head, summed over the polls
that brought data (the head waits of the empty polls are the second `reply wait`).
The receive time is the data read of those polls, from sending its request
to the last data frame, less the time the spool took inside it; the rate is the
image bytes over it. Storing is the time inside every spool call. Idle is the
time in the sleeps after polls with no data (`--scanner-idle-poll-ms`, none by
default). The sides are the spread of
each side's size and of its time from the first data block to its page end. The
lane wait is how long the run waited for each
reader after the last crop was cut; a lane call is one batch call of the
reader, which an engine may send as more than one request (the
`engine request:` lines count those); `bleed-through` is left out when the step
is off, and the missed-words line when the stage is. Its planning is all of
the stage's planning, the part of it (and the pages) done while the readers
were still at work, and how long the run waited for the rest once they were
done.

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
whose upside-down text Vision does not read. Layout, crops, masks, the
readers, the tiebreaker's pictures and the PDF all use the page as Vision
read it last: upright when it was turned. The PDF page is shown that way and
its text layer lies on the printed words. An upright page is read once; a
turned page is read a second time, upright. A page reader is sent an
untagged page before Vision has answered, so that it reads while Vision
works (`engine:ovis` with speculative decoding starts its server then and
sends the page once Vision has read it, for its hint); a page that is then
turned is sent again as shown, and the first reading is dropped (one extra
page-reader call per turned page; the hint goes with the request as shown,
whose reading is kept).
`--orientation off` leaves pages as scanned (the EXIF tag is still applied),
and `--orientation 90|180|270` turns every page that much clockwise, for
testing (`0` is the same as `off`, but still reports what detection found).
Each page's summary has an `orientation:` line (`turned 90° clockwise;
detected 90° turn, confidence 1.00, 983 characters`, or why the page was
left as scanned), and one line before the pages counts the pages upright,
turned and left as scanned. Limits: on the synthetic test pages Vision read
almost nothing (0 to 4 characters) on pages tilted by 45°, which are then
left as scanned; mirrored pages are handled only through the EXIF tag; a
page whose text runs two ways without an 80 % majority (a turned table
beside upright text) is left as scanned; where Vision confirms a blank side
(`scan --blank-check ocr`, and `show-through`, the default, for a side
judged alone), it decides from its first Vision pass, before the
upside-down look. Measurements are in `DESIGN.md` (Page orientation).

The guardrail drops a reading only if it differs from Vision's words in more
than 30 % of them **and** in more than 2 words, so one good fix in a short
heading survives. A reading that fails only because it takes Vision's lines in
another order (a table read row by row where Vision has a block per column) is
tried once more in its own order of the lines; if it passes there it is kept
re-ordered, reported as such, and may only confirm Vision's words or raise
disputes: it never makes or supports a replacement. A word is replaced only if
exactly one distinct text has two or more votes from readings in Vision's
order (two of them neither moved nor beside an insertion, below) and no reading agrees with Vision's word. That guarantee is about
automatic replacement before the tiebreaker: a re-ordered reading's text can
reach the PDF only if the tiebreaker, looking at the image, picks it, so
re-ordered readings can cause extra tiebreaker requests (word crops sent to
the configured hosted tier). A re-ordered reading's pairing is a text
alignment, not confirmation of the printed cell: its agreement can veto a valid
fix, and its dispute can name a neighbouring cell. A reading of another page,
or one with substituted text, can pass the second try. A short reading can
pass the guardrail in Vision's order whatever its share of differing words
(it fails only above 2 words), so a small table read row by row where Vision
lists it by column (Vision `100 / 110 | 120 / 130`, a reader
`100 120 110 130`) passes, and two such readers agree on each other's cells.
A reader's text is therefore *moved*, and does not count toward the two
agreeing readers a replacement needs (it still disputes), when it is the text
of another Vision word in the reading that this reader does not read in that
word's place, or when this reader has the word's own Vision text in another
word's place or as a word paired with none (texts compared exactly, or but
for a count of repeated characters). A fix whose text the reader also reads
in its own place still replaces (Vision `100 / 1O0`, readers `100 100`). A
one-word reading can be moved too, when it also has the word's own text
paired with none. Limits: a swap of two cells that Vision both misread can be
missed; so can a swap that also moves a word boundary or changes punctuation
(Vision `11000 | 12 000` read as `12000 11 000`, or `110.00 | 120.00` read as
`120,00 110,00`); and a right fix whose text is also another word in the
reading that the reader misread or left out becomes a dispute, so repeated
values and repeated headers can hold a valid fix back. A reader's text is also held back (it disputes but
does not count toward the two) when the reader has a word paired with no
Vision word right before or after it: a reader that splits `$1,000` into
`$1, 0000` has `0000` paired with `$1,000` and `$1,` unpaired, a count slip
across the split that the count rule cannot see. This also holds back a
block reader's fix of its block's first or last word when it reads a word
past the block. Lines that are
stacked in one row (each overlapping the one before by more than half of the
narrower line) are read top first, whatever their left edges.

### Tiebreaking disputes

`--tiebreak SPEC` (repeatable, in order) names a larger model that settles the
words the readers disputed. `SPEC` has the reader grammar below without a scope
prefix, and the same loopback rule (`--allow-remote-readers` opens a host other
than this machine). With no `--tiebreak`, nothing is tiebroken and nothing
extra leaves the machine. Per tier, over the disputes no earlier tier settled:

- **Candidates.** Vision's text, then every distinct text that a reader read in
  that place, including a replacement the correction step held back (dissimilar,
  or by the digit rule). "Nothing is printed here" is a candidate if at least
  two readers read nothing there; choosing it removes the word from the text
  layer. A word that exactly one reader left out, where no reader read another
  text (a *lone omission*), is not asked by default and keeps Vision's word;
  `--tiebreak-omissions` (config `tiebreak_omissions`) asks it as Vision's
  word against nothing, except when Vision's word holds an ASCII digit: such a
  word is never removed on one reader's omission. The tiebreaker may pick only among the
  candidates, or say "?" (cannot tell); anything else is invalid and leaves
  the dispute open.
- **Fill only.** A dispute whose readings all differ from Vision's word only
  in leader or rule characters (runs of three or more dots, dashes,
  underscores, equals signs or tildes, of any length or kind, also when a
  reader leaves the run out or reads it as a word of its own) is not asked:
  Vision's word stays, and the summary counts it as *fill only*; it is still a
  gap in the text sent for other disputes. A masked number (bullets, stars,
  `#`, or two or more `x` in any case) is never fill only; nor is a dash run
  of weight under 5 between letters or digits (`10---20`, a separator), nor a
  dispute in which taking the runs out changes where words begin and end
  (`US...CA` against `US CA`), nor one in which any other character differs.
- **Requests.** The disputes of the document are asked in requests of at most
  40 disputes and 40 pictures, at most 16 MiB of encoded pictures and at most
  256 KiB of text. The fixed instructions are the *system* part of the request
  (the Claude CLI's `--system-prompt`; an OpenAI `system` message). The *user*
  part is data: the context text between `<document-text>` or
  `<paragraph-text>` tags, then, per dispute, its key (five lower-case
  consonants, no letter twice in a row, never a number), its picture's number
  and its lettered candidates. Every call of a run, first or retry, half or
  later tier, gets keys no other call of that run had; a key never holds a
  consonant-only word or abbreviation, never equals the instructions'
  examples (`kqzbt`, `tvhnd`), and never occurs in the page text or the
  request's candidates. In the context text every disputed word is replaced by
  a gap: `[[kqzbt]]` for a dispute of the request, `[[other]]` for any other.
  So a word that was ever disputed is a gap in the text of every tier, asked
  or not and settled or not, so no candidate is ever shown in place of a gap and
  a later tier cannot see an earlier tier's answer. `--tiebreak-context` sets the text: `document` (the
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
- **Count disputes.** A count dispute (above) is asked in requests of count
  disputes only, digits or not, with no context text and its own instructions:
  the candidates differ in how many times a character repeats, readers and
  models (the tiebreaker included) miscount such runs and can agree on a wrong
  count, so the tiebreaker must count from the image character by character.
  The candidates can differ in other characters too (`A000`, `A0000`,
  `B0000`): the instructions require the pick to match the complete printed
  word, every character as well as every run's length, and `"?"` when no
  candidate does or the image is ambiguous. After each candidate the runs
  the candidates disagree about are written out
  (`"***-**-5336" = "***-", then 2 times "*", then "-5336"`). The answer gives,
  per dispute, `{"count": "...", "pick": "B"}`: what was counted, before the
  pick (not checked against it). Any other shape makes the reply invalid; a
  count that is blank or not valid text once its JSON escapes are decoded,
  or a pick outside the candidates, leaves that dispute open, as for any
  dispute. The texts that differ in a count are kept ahead of other variants
  when the candidates are cut to 26; a count dispute left with no two such
  texts after the cut is not asked (counted as *count variants past the
  candidate limit*), never as an ordinary dispute.
- **Pictures.** Two kinds, each with a black bar under the word in question
  (below).
  - *Ordinary disputes:* the word's whole printed line, the union of the
    line's word boxes padded by a quarter of the page's median line height,
    enlarged by the smallest whole factor (at most 4) that makes the text
    48 px high.
  - *Count disputes:* a narrow word picture, the word and one median line
    height of its line on each side (never wider than the line picture),
    enlarged until the text is about 96 px high (at most 8x), so that a
    hosted model, which scales large pictures down, still sees each repeated
    glyph. Its rows are those of the line's words within its columns. When
    another line's box crowds it, its side towards that box is moved in, down
    to the word and the padding; the last resort is the word's own columns
    with the line picture's rows, so a count picture is made wherever the
    line picture would be.

  Horizontal padding is clamped to the page; vertical padding stops midway in
  the gap to any other line that overlaps the picture's columns, and is zero
  where lines touch or overlap. Cut from the original JPEG as a lossless
  grayscale PNG; the enlargement is lowered (to 1) until no side passes
  4000 px. The word in question is
  marked by a solid black bar in a white band that is *added* under the
  picture (24 px high; no scanned pixel is drawn over), as wide as the word;
  the instructions say "the word in question is the one above the black bar".
  Where another line's box still reaches into the picture by more than a
  tenth of the median line height (a *sliver*), that part of it is faded to
  light grey (white at 80 % laid over the union of the faded parts once, so
  overlaps fade alike; the line's own words and a margin of 0.15 line height
  around them are never faded), and the instructions say that faded parts
  belong to other lines. Fading is presentation, not redaction: the faded
  ink is still in the picture that is sent. A dispute is not asked, and is
  counted with its reason, if its word's box is degenerate or mostly outside
  its line or the page, if more than a sliver of another line's box would
  stay unfaded (inside that margin, over one of the line's own words, or lost
  to rounding to whole pixels), if the picture is over 4000 px on a side
  even at 1x, or if one picture alone is over 16 MiB. Pictures are cut for
  one batch of requests at a time and dropped when the request returns.
- **Answer.** One JSON object that maps each dispute key to a candidate
  letter or `"?"`. One surrounding code fence is tolerated; any other shape,
  or a key that was not asked (such as a picture number, or a key of an
  earlier call, so a reply replayed for a retry is invalid), makes the reply
  invalid; only JSON whitespace (space, tab, line feed, carriage return) may
  pad it. The disputes whose answer was invalid are asked again with new
  keys, once together and then (if two or more are still invalid) in two
  halves: at most four calls per request, and an answer is never matched to
  a dispute by guesswork. A dispute still invalid after that, and every
  dispute of a failed or timed-out request, goes to the next tier; a failed
  request never fails the document, and a dispute no tier settles keeps
  Vision's word. Once the job is asked to stop (the daemon's stop), no
  further call is made, first, retry or later tier: the disputes not yet
  settled keep Vision's word (counted as *stopped before asking*).
- **Applying.** A dispute settled on another candidate changes the word's text,
  one settled on "nothing" removes the word; word positions stay Vision's. The
  summary lists, per page and tier, the disputes sent (and how many on a count), settled to Vision's word,
  settled to another candidate, removed, cannot-tell, invalid and failed, the
  disputes not asked with their reasons, the request count (and how many of
  those requests were retries after an invalid answer) and the wall time.
  With `--show-text`, a dispute asked as a lone omission (with
  `--tiebreak-omissions`) is labelled *(one
  reader saw nothing)* and one whose picture had neighbours faded
  *(neighbours faded)*. Words removed on purpose are not counted as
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

### Words Vision missed (on by default; `--no-recover-missed`)

On by default in `scand process`, `scand scan` and the daemon (config key
`recover_missed`, default `true`). `--no-recover-missed`, or
`"recover_missed": false` in the config file, turns it off;
`--recover-missed` is accepted (for the daemon it overrides a config file's
`false`). Vision sometimes leaves
printed words out entirely, and the readers only correct words that Vision
found, so those words are missing from the PDF. The stage cuts each page's ink
that no Vision word covers into regions, and Vision reads each region twice
more: as cut, and enlarged two times. The two reads come from the same model
at two scales, so their agreement shows that the reading does not depend on
scale; it is not independent evidence. A word that a check cannot judge (no
reading, no neighbour, no pixels) is not added. A word is added only if:

- both reads give exactly the same text (after Unicode NFC normalization) at
  overlapping places, matched one to one, inside the crop and clear of its
  cut edges, and it overlaps no word that Vision found;
- both reads' lines are level, and it is not near a rotated line of the page;
- it does not repeat a word of the corrected text layer: it shares at most
  10 % of either word's box, and it is not the same text on the same row
  within one line height;
- it has a letter, digit or sign such as `$` or `&`, is not a fill run of
  dots or dashes, and holds no mask characters (`*`, `#`, `•`, `●`, `▪`, `×`,
  `✱`, `XX` and kin; real codes that contain `XXX` are lost too);
- it is not in a non-Latin script on a page whose words are all Latin;
- it is not a piece of a neighbouring word on its row, and does not touch one;
- its ink looks like text of its length (not a smear or bleed);
- it is not much fainter than the page's text (show-through), the page does
  not have many such faint candidates, and it is not where a word was
  removed as bleed-through of the sheet's other side;
- a *risky* word (one with a digit, or of at most 2 characters; every word on
  a page where Vision read nothing or found too little text to tell the
  orientation) has a witness. Either the `engine:paddle` reading of its line
  has the same whole token, not next to a mask, with one Paddle token for
  each word it confirms, in the same order (a token next to a mask there
  drops the word for good); or a reading has one more copy of the same whole
  token (not next to a mask) than the page's text layer, counting the copies
  that earlier added words of the same text take, so one spare copy admits
  one word. That reading is the `engine:paddle` reading of the layout block
  that holds the word; or, with the token right next to the word's nearest
  text-layer neighbour on its row (left or right, on one line of the
  reading, each such place serving one word), the `engine:ovis` page
  reading, or for a word that no block holds any `engine:paddle` block
  reading. A word with no neighbour on its row has only the band witness,
  and a word whose block's Paddle call failed gets no Paddle extra copy. A
  reading that failed, was cut off by the model's token limit or its
  repetition guard, or gave no text admits nothing;
- the page has not reached its limits: at most `max(24, ceil(half of
  Vision's words))` added words without a witness, and at most `max(400,
  twice Vision's words)` with one; the faintest go first. On a page where
  every word is risky, every added word has a witness, so only the second
  limit applies.

The stage's planning (regions, the two Vision reads, the gates before the
witness, and the witness bands) runs on its own thread beside the readers,
once Vision and the bleed-through step are done; the witness reads its bands
only after every reader call of the run has returned, in exactly the
requests the stage made when it ran after the readers, and the last gates
run after each page's correction. So it cannot change a correction or delay
a reader's call. Its planning is hidden while the engines read up to the
first page where it must read bands (with `engine:paddle`, once 48 bands
wait, or more than a quarter of its budget of them before a page); from
there it waits for the readers and goes on after them. The `timings:` line
says how much of the planning ran beside the readers. With `scand scan`,
sides dropped as blank never reach it. Its crops and witness bands are
counted against a payload budget of their own the size of the run's crop
budget (256 MiB by default), so while it plans beside the readers the run's
and the stage's payloads together can reach about twice that; its detection
is held to fixed limits; a page or region over a limit is skipped and
counted as `over budget`. The budget is an estimate of what the stage makes,
not a limit on memory: the page's decoded image and grey copy, the
detection's maps and Vision's own memory are outside it. Added words join the text layer
after correction and tiebreaking. They never vote and are never corrected,
so every correction is the same as without the stage. A word joins a line only where that line's
baseline and neighbours at the word's own position fit it; otherwise it gets a
line of its own. The words that Vision found keep their order and spacing. The
PDF marks each added word, with the space before it, with its own
marked-content tag, `/ScandAdded`; search and text extraction see it as any
other word. The page summary gets a `missed words:` line of counts and the
gate that dropped each candidate, with the added words only under
`--show-text`. `--expected` marks each added word (`"added": true`); it holds
the text of a dropped candidate only under `--show-text`. An added word that
the PDF writer cannot place is reported; `--strict` does not count it.

Measured with both engine readers, counting a reference token as found if
an equal unused word is anywhere on the page (a proxy: it does not check
that the word landed in the right place). On 394 real pages of ordinary size
the stage added 841 words (166 with a digit), which found 473 more reference
tokens (108 digit tokens) and added 48 tokens that match no reference token
(8 digit tokens), at 0.64 s a page. On the 362-page synthetic set it added
694 words, found 679 more reference tokens and added 22 that match none, at
0.24 s a page. Six more real pages, images 12,000 pixels long, took 1,721
more words. Limits:

- a single word missing inside a line that Vision read is mostly not found,
  because its ink sits inside the grown boxes of the line's other words;
- dot-matrix print is rarely recovered (under 1 % of its missed words);
- regions near rotated text (stamps, margin notes) are skipped;
- a misreading that Vision and Paddle share (`I2` read as `12`) is added;
- a digit or short word on a row where Vision read no other word has only
  the Paddle witnesses (its line, its block);
- an added word is placed by position, so the word order around it can
  differ from the printed order.

Details, and the counts by witness, are in DESIGN.md (Words Vision missed).

### Show-through removed (`--bleed-through remove`)

With `--bleed-through remove` (the default) every duplex sheet with both
faces (the scan's sheets, or `--duplex` images) is cleaned before anything
reads it: on each face, the pixels that the other face's print shows
through are lifted to the paper, and that page is what Vision (the blank
check's confirmation and the read), the bleed-through step below, the page
and block readers (`engine:paddle`, `engine:ovis`, any other), the
missed-words stage, the tiebreaker and the name model read, and the page
the blank check judges. The PDF's picture is made from that cleaned page
too (placed with `--page-geometry mac`, turned upright as it was read), at
every `--pdf-images` level, so the visible page has the show-through
removed and the words lie on it where they lie on the page read; stored as
received, it is no larger than the scanner's JPEG it replaces (Page
pictures). A face the removal does not change, or a sheet whose removal could not be made,
is pictured as scanned. `--bleed-through keep` removes nothing, pixels or words.
A single-sided page, or a side whose other face is missing, is read as
scanned.

The method is the one measured on four ten-sheet sets and approved by its
pictures: in the scanner's frames, before any straightening, the back
mirrored, the two faces are registered from print on one face and its
faint copy on the other (patch by patch, both directions; an affine map
per sheet, and per panel between folds where a panel has enough matches;
registration falls back to the sheet for a panel without enough spread
or matches, to a global shift for such a sheet, and to the scanner's
measured offsets where no shift can be measured). The other face's print, carried through the
map and blurred at five scales, is fitted to each face's darkness away
from its own ink; that predicted ghost `P` is lifted from a pixel by
`min(1.5 P + 3, D)` (`D` its darkness under the local paper) only where
`P >= 1` and `D <= 1.5 P + 15`. Definite print (60 levels or more under
paper), its dark rim and strong colour (77 levels or more between RGB
channels) are not lifted. Faint marks over a predicted ghost can still
lose up to the ghost's lift. A face with fitted strength outside `(0, 0.25]`
or any blur weight outside `[-0.25, 0.25]` is left as scanned. One line
per sheet says what was done:

```
show-through: sheet 1 (sides 1 and 2): sheet fit (94 matches, 94 kept, residual 0.46 px), 2 of 3 panels on their own fit; strength front 4.591, back 0.093; pixels lifted: front 0, back 214616; levels: front 0, back 2582657; 1834 + 91 ms
```

Measured on seven real sets (51 duplex sheets at 300 and 200 dpi; flat,
folded): every sheet was registered by its own fit (residual 0.22 to 0.71
pixel), and 101 of 118 panels had a fit of their own. Vision read 16,787
words on the pages as scanned and 16,758 cleaned: 109 lost words lay
where the other face has a word (ghosts removed), the 16 others had their
print unchanged or lifted by at most 23 levels in the paper round it
(Vision reading it differently), and no pixel 30 % or more under the paper
changed on any frame. The removal costs about 0.7 to 0.9 s a 300 dpi
sheet on all cores (0.3 s at 200 dpi), about 560 MB more peak memory per
sheet being judged; details are in DESIGN.md (Show-through removed).

### Bleed-through of the other side (`--duplex`, `--bleed-through`)

On thin paper the print of a sheet's other side shows through, faint and
mirrored, and Vision reads some of it as words (garbage, mostly), which then
reach the text layer and the readers. Where the show-through was removed
from the pixels (above) little of it is left to read; this step judges the
words Vision still reads on the cleaned page. With `--duplex` the images are the
sides of duplex sheets, front then back. Each side's words are judged
against the other side of its sheet with `--bleed-through remove`, which is
the default (`keep` leaves every word; config key `bleed_through`). Without
`--duplex`, `scand process` pairs nothing and removes nothing; `scand scan` and the
daemon know the sheets from the scan. A word is removed only if all of
these hold:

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

A side whose other side is not in the run is not judged: faintness alone
cannot tell bleed-through from pencil or light grey print. The step runs
right after Vision and before anything is cut or sent to a reader: the
removed words leave the page, and the page that the crops, the page
readers, the missed-words stage and the dispute tiebreaker see has them
painted out with the paper colour around them. On a side where at least 3
removed words, and more than half of them, matched at one shift, the rest of
the other side's show-through is painted out too: pixels darker than the
paper, faint against the print behind them, except around the words that
were kept. Removal and paint agree: a page whose paint cannot be made (its
paint runs over the mask budget, its pixels over the painter's limit of 256
MiB, a decode failure, or the run's painted pages over their budget of 512
MiB) keeps all its words, and its summary says the removal was skipped and
why; a removed word whose place could not all be painted (no reliable paper
colour) is kept. A run in which nothing reads the pages as shown (Vision
only, no missed-words stage) removes the words without painting. This
paint is for the readers only: the PDF's picture is not painted (it has
the pixel removal above, not this one). Each page's summary gets a `bleed-through:` line of
counts (`removed 25 of 50 words, 9 whole lines; blocks 11 -> 5 (547 ms)`). A
page reader of a page that is to be checked waits for the step instead of
reading while Vision works. A page that loses no word is sent to the readers
with the same input bytes, and Vision's geometry of it is unchanged.

Measured on 54 invented duplex sheets (`synth duplex`, 108 sides, 27,913
Vision words), each sheet cleared as a run clears it: of 17,889 words of
the side's own print and 5,560 words mixing own print with the other side's,
0 were removed (the faint grey and faded backs included); of 4,342 words of
the other side's print alone, 4,071 were removed (93.8 %). The paint
covered 6,019 of the 21.4 million own-print pixels (0.03 %, none inside a
kept word). On a real duplex sheet of thin paper (Vision 205 words on the
front, 50 on the back): the front kept all 205; the back went from 50 words,
18 lines and 11 blocks to 25 words, 9 lines and 5 blocks; `engine:paddle`
read 5 blocks instead of 11 (1 reading discarded instead of 6);
`engine:ovis`, which had run away on the back (its reply was cut off after
about 95 s), read it; the run with both engines took 10.7 s instead of 99 s.
Painting only the removed words was not enough: OvisOCR2 still ran away on
the faint text that Vision had not read as words. On 296 unrelated
synthetic pages paired arbitrarily, 293 were unchanged and 4 words were
removed from 3 pages, none of them in the pages' text. Details are in
DESIGN.md (Bleed-through).

Limits: a word that Vision ran together from real print and bleed-through
is kept whole; the shift search assumes the sheet lies still to within 0.2
inch; the thresholds were set on one scanner's noise and one real sheet; a
faint exact mirror copy of the other side's print is removed (see above).

### Page pictures (`--pdf-images`)

How each page's picture is stored under its text layer. The picture is
made from the page the readers read (the scan as received; with page
geometry `mac`, the placed page; with the show-through removed, the
cleaned page), and the text layer is the same at every level; only the
picture's storage changes.

- `layered` (the default): a mixed raster content page. A background at
  100 dpi (the ink is painted over with the paper around it first), each
  photo or detailed logo cut from the scan at full resolution as its own image,
  and on top the ink at full resolution, one flat colour per ink (at most
  eight, and up to four more for ruled lines, which keep their own colour)
  painted through a 1-bit stencil at scan resolution (CCITT Group 4), so
  black text, a red stamp and a blue signature each keep their colour, pixel
  for pixel where they cross (`--pdf-edges`, below). Places the guard
  (below) finds unfaithful are cut from the scan as picture regions too and
  the page is checked again. A page scanned in black and white (two levels,
  no colour) is one 1-bit stencil (CCITT Group 4, lossless) over a flat
  paper tone. The background and picture regions are JPEG 2000 where that
  is smaller at the JPEG's fidelity, else JPEG; all of them grey, or all
  colour when the page has meaningful colour, so a viewer draws the paper
  in one tone under the pictures and around them. Sizes are in DESIGN.md
  (Page pictures).
- `recompressed`: one image of the page at scan resolution (JPEG 2000 where
  smaller at the JPEG's fidelity, else JPEG), grey when the page has no
  meaningful colour (0.4 to 0.7 MB a page).
- `original`: the scanner's JPEG as received. With page geometry `mac` the
  JPEG is embedded unchanged but drawn through the page's map
  (straightened, shifted, reduced if need be) and clipped to the page. A
  page whose show-through was removed has no scanner's JPEG without it: it
  is stored as its cleaned page (placed and turned upright), encoded from
  the same cleaned pixels the readers read at the highest JPEG quality
  whose file is no larger than the scanner's JPEG of that side (up to four
  encodes bisecting the quality), so cleaning never makes a page larger.
  The readers' copy of the cleaned page (quality 0.95, three to four times
  the scanner's JPEG) is what `layered` and `recompressed` are made from
  and checked against; the smaller picture is what they must beat, and
  what a page that falls back to `original` stores.

`--pdf-edges` (config `pdf_edges`) chooses how the ink of a layered page
draws the edges of strokes: `sharp` (the default) through 1-bit stencils at
scan resolution, CCITT Group 4 (hard edges, easy to read, smallest); `soft`
through 4-bit soft masks that keep each pixel's share of the ink as the scan
has it (16 levels: the strokes' soft edges, weight and tone; a text page
about four times the size with `sharp`); `soft2` through 2-bit soft masks
(4 levels, about half the bytes of `soft`). A page scanned in black and
white keeps its one stencil whatever the setting. Sizes are in DESIGN.md
(Ink edges).

Every page is drawn back from the files that go into the PDF and checked
twice. The fidelity guard compares the drawing with the scan: structure,
tone and colour of every 5 mm tile; every mark (a group of dark pixels) lost,
added, thinned, thickened or recoloured; and, inside every word box at full
resolution, every stroke lost or gained, light on dark too, and every
stroke recoloured. Colour is compared at the scale of a stroke, with the
scan's red and blue first moved back onto its green: a scanner's lens draws
them a fraction of a pixel to either side of a black stroke (orange on one
side, blue on the other), which is no colour of the ink. The reading check
has Vision read the drawing: a word with a digit read differently fails the
page (also when Vision put its box elsewhere: an amount unread at its place
whose digits the drawing lacks, while the drawing has digits the scan
lacks, counts as read differently), more than two words with a digit not
read at all fail it, and other words may differ only as much as Vision
differs reading the same scan twice. Characters that print alike count as
the same (0 O o D Q, 1 I l i, 5 S s, 8 B, `rn` and `m`, and the like: the
classes are in DESIGN.md, Reading check): Vision swaps them reading the
same scan twice; any other change of a character, one more or less, or two
swapped is read differently. `,` and `.`, and the hyphen and dashes, count
as the same only in a word without a digit: in an amount they are a decimal
point, a separator or a minus sign. A word read the same in the next line
or column of the drawing (Vision put its box there) reads the same, as long
as no other word of the scan reads as that word. A layered page that fails
is stored recompressed (after one more try with the misread words as
picture regions). The reading check only chooses between the layered and
the recompressed page; it never sends a page to the scan, because Vision
does not read even a plain re-compression of the scan exactly as it reads
the scan. When the recompressed page fails the reading check too, the
layered page is stored if the recompressed page reads no word better (every
word the layered page misses it misses too, and every digit word the
layered page reads differently it reads differently too: the disagreement
is Vision's), else the recompressed page. When Vision reads none of the
drawings (it is down), the check stops and every page keeps the picture the
pixel guard accepted. The scan as received is kept when the recompressed
page fails the pixel guard or cannot be made or read back, and for a page
whose picture would not be smaller than the scan, that the PDF writer would
not take, that alone needs more than the encoder's 1 GiB of working memory,
or whose encoder failed. stderr says so, numbers only:

```
OUT.pdf: page 3: layered failed the reading check (2 of 411 words not read the same (0 read the same only near their place); of 38 with digits, 1 read differently and 0 not read; digit strings missing 1, extra 1); that try was not kept; stored in the end: recompressed
OUT.pdf: page 5: reading check inconclusive: the plain re-compression reads no better (layered: 1 digit words read differently, 2 words missed; recompressed: 1, 3); stored layered
OUT.pdf: page 6: reading check: both forms differ from the scan's reading; the plain re-compression reads better (layered: 3 digit words read differently, 1 words missed; recompressed: 1, 0); stored recompressed
page pictures: 4 layered with sharp edges (1 black and white; 1 on an inconclusive reading check), 2 recompressed (1 on a failed reading check), 0 kept original; 30.20 MB -> 1.60 MB in 4.1 s; fallbacks: vision 7
```

`scand process --out OUT.pdf PAGE.jpg... 2>&1 | grep -E ': page [0-9]+: |^page pictures:'`
prints only these lines (and, when they happen, a page not read back because
Vision read none of the drawings, and a picture the PDF writer still refused,
which gets the scan). Pages are encoded in parallel (at most four at
once, no more than `--workers` or the processor count, and no more than fit
in 1 GiB of working memory at about 20 bytes a pixel: one at a time at 600
dpi); the same limit holds the threads that draw the pages for the reading
check and encode again the pages that fail it, and the drawn pages go to
Vision in batches of at most 256 MB of files (Vision's own memory is not
counted). When the daemon is asked to stop, the pages not yet stored keep
their scans. The measurements, what the guard
checks and what the layered page does poorly are in DESIGN.md (PDF output,
Page pictures). The config key is `pdf_images`.

`cargo run --release --example pdf_images -- OUTDIR PAGE.jpg...` measures the
levels on page images: bytes, time, the guard's measures per page and level,
with `VISION=1` the reading check's counts, with `PIPELINE=1` the encoder as
a run uses it (fallbacks and reasons), with `EDGE=sharp|soft|soft2` the ink
edges of `--pdf-edges`, and with `PAGE.ink.png` beside a
synthetic page the contrast of its dark, faint and coloured marks before and
after; it writes `OUTDIR/LEVEL.pdf`. `cargo run --release --example
guard_damage -- PAGE.jpg...` damages layered pages on purpose (a digit's
counter filled, an 8 thinned to a 3, an amount's decimal point, a comma's
tail or a minus sign removed, a word deleted or moved, a colour changed,
faint or reverse-video text blurred, the ink masks inverted, the
background moved, on ruled-table pages the rules drawn in the text's ink)
and prints which check rejects each, whether the inconclusive-reading rule
would keep it all the same, and what the encoder would store (a damaged
page must never be stored layered). `cargo run --release
--example page_diag -- --dpi 300 --out DIR PAGE.jpg` diagnoses one page:
it encodes it layered once without repair, writes the guard's measures and
every place outside a bound (the colour measures also pixel by pixel on the
scan as it is, for comparison), the reading check's counts against Vision's
own re-reading of the scan (as PNG and as JPEG 0.9: words read the same at
their place and only near it, the digit strings missing and extra, words
whose reading turned upside down is the scan's), and crops. It never writes
or prints the page's words as text, but it writes pictures of the page into
`DIR` (the crops, and with `--full` or `--encode` the whole page), which show
them: `DIR` holds page content. With `--encode` it also stores the
page as a run does (repair, fallbacks, the reading check), draws the stored
page back through `CoreGraphics` from the PDF bytes as a viewer does, and
writes `scan.png`, `composed.png` and `rendered.png` and the mean paper
colour of each kind of region (background, picture regions, repair
regions, ink) in the three (`regions.tsv`); `--edges` sets the ink edges.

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
information in their digits. `--show-text` adds the words (replaced and disputed words, each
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
  `scand::publish::Staging::publish_numbered` tries `NAME-1.pdf`,
  `NAME-2.pdf` for a caller (`scand scan` and the daemon) that must not fail on
  a name clash; this command does not use it.
- The PDF has a document information dictionary and an XMP packet that say
  the same things: the title `Scan` and the time the PDF was made, the
  producer `scand <version>`, the keyword `scan` and, in the XMP, the creator
  tool `scand` (see **The document's own metadata** under `scand scan`). The file's times and
  attributes are left as the system made them.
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
self-check: `scand doctor`" below). A damaged model is repaired by restarting;
one that stays damaged stops the run with exit status 7 and nothing written,
unless `--allow-damaged-vision`, which reads with it anyway and ends with a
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

Readers (`SPEC`):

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
cut from that one decode. Where a crop takes in the lines of another block (a
column next door, a line inside the margin, a block nested in an L-shaped one),
most of those lines are painted over with the paper colour around them, and the
crop keeps its size. Wherever a pixel might be the block's own ink (the gap
right next to its own lines, its own words' boxes), it is left alone, so a
neighbour's text close to the block can stay in view; a crop is sent unpainted
if its page is not 8-bit grey or RGB without alpha, or the mask would be too
large. The tiebreaker's pictures are not painted.
A block with no
words is not cut or read. A block that cannot be cut, or a failed block call,
costs only that block's reading.

Each call has a timeout, 120 s unless `--reader-timeout SECS` (5 to 1800) says
otherwise; it covers a whole `claude` call and a whole HTTP request, both
backends. `--workers` (default 8, 1 to 64) bounds reader calls in flight, page
and block calls together. `--dpi` (default 300) is the scan resolution. `--expected` also
writes the JSON for `tools/pdf-text-check.swift`. The page image or a crop of it
goes to each configured reader, and the tiebreak request (above: candidates,
pictures of the disputed lines and, by level, masked text) to each
`--tiebreak` tier, and nowhere else.

### Local engine readers (`engine:paddle`, `engine:ovis`)

The two OCR models can run in this repository's own engines instead of LM
Studio: `engine:paddle` (PaddleOCR-VL 1.8, block scope, prompt `OCR:`) and
`engine:ovis` (OvisOCR2, page scope, its documented prompt). With them LM
Studio does not need to be installed or running; `lmstudio:` readers still work
as before, and both kinds can be mixed.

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
`HOME`, `TMPDIR` and `USER` (macOS adds its own `__CF_USER_TEXT_ENCODING`).

    scand process --out out.pdf --engine-dir ~/bin/scand-engines \
        --reader engine:paddle --reader engine:ovis page1.jpg page2.jpg

The model directory is the engine's default, scand's model folder
(`~/Library/Application Support/scand/models/paddle` and `…/models/ovis`),
which `./install.sh` fills with the pinned files without copying them (see
**Models** under "Install, update, uninstall"), or another one after a
`#`: `engine:ovis#/opt/models/ovisocr2-int8-mlx`, used as it is. The directory needs
`config.json`, `model.safetensors` and `tokenizer.json` (and, for PaddleOCR-VL,
`preprocessor_config.json`); each must be a regular file (a symbolic link to
one is followed; a FIFO or a device is refused), and is checked at start-up.
When the engine loads from scand's model folder, it also checks each file
against what the install verified (see **Models**) and refuses one that
changed since then, naming the fix (`./install.sh`); a folder named after a
`#` is not checked against the pinned files.

`scand` identifies the model by a fingerprint of its `config.json` and of the
header of its `model.safetensors` (not the weights). The fingerprint is
advisory: it is used only to tell whether two readers name one model and
whether a server loaded the model it was given. It is not a cryptographic
check and does not protect against a model directory that was changed on
purpose.

Resolution (provisional defaults; flags on `process`, `scan` and `daemon`,
config keys for the daemon):

- `--paddle-max-dpi N` (`paddle_max_dpi`, default 200, 50 to 2400): crops of a
  scan above this resolution are scaled down by the engine to it; at or below
  it they are read as they are.
- `--ovis-max-pixels N` (`ovis_max_pixels`, default 4194304 = 2048 x 2048,
  200704 to 16777216): a page with more pixels is scaled down by the engine to
  about this many.

Strips (`engine:paddle` only; off by default, pending a check on real scans):

- `--paddle-min-pixels N` (`paddle_min_pixels`, default 112896, 56448 to
  112896): the smallest input the engine gives the model. A smaller crop is
  enlarged to it. 112896 is the model's own floor, and the engine is then sent
  no floor at all, so its requests are the ones it has always had. A lower
  value is sent to the engine as the optional request option `min_pixels`.
  This needs a `paddle-serve` built from the same source as `scand`: an older
  one does not list `min_pixels` in its hello, and `scand` then refuses to use
  it (the reads of that reader fail, before any page is sent, with a message to
  rebuild and reinstall `paddle-serve` to match `scand`). Rebuild and
  reinstall both together when you change this option.
- `--paddle-strip-lines N` (`paddle_strip_lines`, default 0 = off; 0 or 3 to
  6): cut each layout block into full-width strips of about N text lines
  and read each strip as its own batch item. N is the target: a strip holds
  N lines, or N + 1 when the planned cut had to move one line up or down, and
  more only when a block's gaps have no place to cut. The block's reading is the
  strips' readings joined with newlines, in order. A cut is made only in a
  run of at least two blank scanlines that meets the gap between two lines (the
  gap between the upper line's box and the lower line's, widened by a fifth of
  the smaller line on each side), never through ink: a pixel is ink if it is
  16 or more grey levels darker than the median of the crop. A pixel column is
  ignored when looking for blank scanlines (a table rule) only if it is inked
  without a break over the whole gap and a line height beyond it above and
  below, in a band of at most 6 columns; stacked digits are not a rule. A crop
  whose median grey is under 128 (a dark page) is read whole. If the planned
  gap has no such place, the gap one line earlier and then the one one line
  later are tried. A block is cut into no more strips than `floor(area /
  paddle_min_pixels)` (its area after the resolution cap), and every strip must
  hold at least 1.15 times `paddle_min_pixels` at that resolution (the
  engine rounds each side to 28 px) and be no more than 100 times longer than
  wide; if one does not, the block is cut into one strip fewer, down to being
  read whole. A block with at most N lines, with no place to cut, or with more
  than 64 MiB of pixels, is read whole. A strip that the model reads as empty
  fails its block. Strips count against the 48-crop batch and request
  limits, the 256 MiB crop budget and the request deadline, like any
  other crop, and the crop counters of the run summary count the strips cut.
  Other readers are not affected.

  Strips are refused unless `--paddle-min-pixels` is 56448 or less: at the
  model's own floor a strip would be enlarged, which corrupts digit columns.
  A conflicting pair is a usage error. A suggested setting to try:
  `--paddle-max-dpi 150 --paddle-min-pixels 56448 --paddle-strip-lines 4`.
  These options are off by default until they have been checked on real scans.
  The run summary of each page says, per `engine:paddle` block, how many
  strips the block was cut into (`strips (engine:paddle): block 0 in 3, block 1
  in 2; 4 blocks read whole`). Only the blocks that were sent to the reader
  are counted: a block whose crop could not be cut is not read whole, it
  failed.

Page input (`engine:ovis` only; off by default, pending a check on real scans).
Each option works alone, and they work together:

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
  removed. A footer under a large blank band and text running up the margin
  are kept.
- `--ovis-glyph-px N` (`ovis_glyph_px`, default 0 = off; 0 or 14 to 32): scale
  the page so that its smallest print is N pixels tall. The height of a word
  is measured across its text (a word running up the margin is measured by its
  thickness, not its length). The smallest print is the 5th percentile of the
  word heights, over the words with at least 2 letters or digits. The scale is
  `min(1, max(N / height, 12 / least))`, where `least` is the height of the
  smallest word with any letter or digit: a page is made smaller, never
  larger, and the scaling never takes a word below 12 pixels (a small footnote
  keeps the page at its own size). The page's pixel count is still capped by
  `--ovis-max-pixels`, and the model's own minimum of 448 x 448 applies.

The page is resized to an exact multiple-of-32 grid that the engine accepts as
it is, so the engine does not resize it a second time; the grid nearest the
size asked for is taken, and if there is no such grid, the page is read as
scanned. The grid is never larger than the kept pixels in either side, except
that a page of fewer than 448 x 448 pixels is enlarged to the model's
minimum. A page is also read as scanned, and left untouched, when its median
grey is below 128 (a dark page), Vision found no words, fewer than 5 words
with 2 or more letters or digits were found, the page is not the size Vision
read, or reshaping it would take more than 512 MiB of memory (width x height x 8 bytes; the page is
not decoded). Compaction alone is skipped when the compacted page would keep
more than 90 % of the page's area; the scaling to the print size still
applies. The run summary of each page says what was done (`page input
(engine:ovis): kept 31 % of the area, smallest print 21.0 px, scale 0.76, grid
80x104 patches (1280x1664 px)`; a patch is 16 px) or why the page was left as
scanned (`page input (engine:ovis): left as scanned: ...`; "nothing to gain"
says whether the print needs no shrinking or the scaled page lands on the same
pixel limit as the page itself); it shows counts only, no text.

Limits that are known and not yet checked on real scans:

- Compaction can change the structure that the model reports. Rows of a table
  that were far apart are now close together, and a table may come back as
  separate lines instead of as a table.
- Ink detection is local to a tile and not tested on real scans. Scanner edge
  shadows are not handled, nor show-through from the other side of the page
  beyond what was removed before the readers (duplex sheets with
  `--bleed-through remove`, below); a shadow at the edge of a scan counts as
  ink and stops the crop there.
- The reshaped page is scaled with the `CoreGraphics` high-quality
  interpolation, and its PNG is what the engine reads.
- A page waits for Vision before it is sent to the engine when either option
  is on, because the policy needs Vision's words. Without the options the
  page is handed to the engine while Vision works, and the engine starts
  its server then; with speculative decoding (below, on by default) the
  request still waits for Vision's text of its pages. The pages are
  reshaped on their own threads while the blocks for the other readers are
  cut, so neither waits for the other. The memory a page takes to reshape (width x height x 8
  bytes) is held in the 256 MiB crop budget while it is reshaped, so the pages
  reshaped at once are bounded by bytes (and by 4 threads), and the reshaped
  pages count against the same budget, the 64-page batch and the batch
  deadline like any other crop. A page that cannot be decoded or reshaped is
  read as scanned. Once a run is stopped no further page is started: the
  pages not yet reshaped are handed to the engine's lane as scanned and fail
  there as stopped, unread.
- The reading is plain text that is matched to Vision's words by their order,
  so nothing is mapped back to the page's own pixels.

Speculative decoding (`engine:ovis` only): `--ovis-spec` / `--no-ovis-spec`
(`ovis_spec`, default on). With it on, the reader asks `ovis-serve` to
decode in verify rounds: while at most 4 pages decode together, each round
feeds every page's last token plus up to 3 proposed next tokens, and keeps
the proposals that equal the model's own choices plus one token more, so one
step can emit several tokens per page. The text is exactly the text without
it, whatever is proposed. The engine drafts the proposals itself while it
decodes, from the page's own output (a repeat of what it wrote earlier) and
from a hint: the page's text from Vision (each line's words joined with
spaces, the lines with newlines, in Vision's order, cut to 32 KiB), sent
with the page. The hint is made once Vision's recognition call for the run
has returned, and released once the page's request is built. Every page
waits for it: the engine's server starts (and loads its model) while
Vision reads, as without the option, but a request is built only once each
of its pages has its hint or is known to get none (Vision did not read the
page, the run is stopping, or the server does not offer speculative
decoding). So a page stored upright in a run without `--duplex`, or the
one side left of a sheet whose other side was dropped as blank, waits for
Vision as a side of a `--duplex` sheet or a reshaped page does, and a
page that Vision turns has its hint on the request as shown. A page goes
without a hint when Vision did not read it or found no text on it, when
the hints would push the request header past the server's 1 MiB (they are
left out from the last page back), when the wait reaches its last resort
(below), or when the server does not offer speculative decoding. A
request waits only for its own pages: a batch is split into requests by
the server's limits alone, with or without the option. While a request
waits, the GPU is free for the engine requests of another run in the same
process; the batches queued behind it in its own run wait for it. As a
last resort a request waits at most 10 minutes from the start of its
batch call, then sends its pages without the hints that have not come,
and the run's log says how many did not. A stop ends the wait within
0.1 s: no request is sent. While more than 4 pages decode
together (a request of more pages keeps up to 16 decoding), the engine
decodes plain until 4 are left. Speculative decoding is only a speed-up:
whatever goes wrong in it (its tokenizer does not load, its state does not
fit the memory budget, a drafter fails), the engine decodes those pages
plain and reads them the same. `--no-ovis-spec` turns it off and also stops
`scand` making, waiting for and sending hints: pages go to the engine
while Vision reads them. A server that does not offer it (one older than
it, or `ovis-serve --no-spec`) gets the plain request without a wait, and
`scand` makes no more hints for the run once it knows.

Measured on the synthetic pages (`scand process --reader engine:ovis`
against `--no-ovis-spec`, 25 pages, 3 interleaved repeats): documents of 2
pages with `--duplex` ran 1.19 times faster end to end and decoded 1.62
times faster (medians), 4 pages with `--duplex` 1.13 and 1.47 times, 10
pages with `--duplex` (rounds only once 4 are left) 1.06 and 1.20 times,
all with the GPU clock at 1368-1379 MHz; single pages without `--duplex`
(each waiting for its hint), in a later session with the GPU clock at
1229-1292 MHz, 1.20-1.28 and 1.68-1.74 times (per repeat). The readings
were byte for byte the same on all 362 pages (documents of 2, `--duplex`).
A single page's first request goes about 1 s after the job's start, once
its server is up (Vision reads the page meanwhile); a 4-page document's
about 0.5 s later, as Vision reads its pages (`engine/ovis/ARCHITECTURE.md`,
3.7).

How they run: each engine is one child process per reader. In `scand
process` and `scand scan` it starts with the first batch and is kept until
the command ends, so the model is loaded once. In the daemon it starts when
a job's scan starts, while the scanner feeds the first sheet, and lives in
the job worker until the worker is released after the idle time (see
`scand daemon`, "Models are loaded only while needed"). It gets a document's items in
batches (48 crops or 64 pages), on one extra thread, one request at a time,
while the other readers keep the `--workers` pool. A batch of block crops is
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
  queued between its parts, so the lane is no longer first in, first out; and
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
reader voted. An item the engine cannot read fails alone, whatever the size
of its request. A daemon stop gives up the request in flight within 0.1 s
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
    [--name-model SPEC] [--name-context first-page|none] [--name-timeout SECS] \
    [--name-input image+text|text]
```

Opens one ESC/I-2 session (the scanner's network scan protocol) with the
scanner at `HOST`, scans every sheet in the feeder in duplex, in colour, as
JPEG at `--dpi` (200, 300 or 600), and turns the pages into one searchable
PDF in `--out-dir` (default `~/Desktop`). The scanner is released at the end
on every path, success or failure. An empty feeder is a distinct exit status
and nothing is scanned.

`--page-geometry` says who finds, straightens and fits each sheet onto its
page. `mac` (the default): the scanner returns its whole scan area, 8.5 in
wide and as long as `--paper-size` (11 in for `letter`, the default, 14 in
for `legal`, 297 mm for `a4`: 3508 rows at 300 dpi), with its own deskew,
crop and paper-end detection off, and `scand` places each sheet itself: both
faces of a sheet are straightened by one angle and fitted onto an exact page
of the paper size (612 x 792 pt for Letter), never enlarged, before the
blank check, Apple Vision and the readers see them. Within the scan area
everything that is not the scanner's backing (or a near-white padding row
some scans end with) is kept on the page, reduced if need be; the scan area
itself is only as long as `--paper-size`, so a
sheet longer than the selected size is cut off by the scanner at that
length. A sheet that does not fit a standard page keeps a page of its own
size, and a sheet that cannot be placed at all is processed as scanned. A
sheet shorter than the paper size (a half-size sheet) shows the scanner's
dark backing on its page: the joint blank decision of a duplex sheet (see
Blank sides) does not count the backing the placement verified, so such a
sheet's blank back can be dropped, while a side judged alone is judged on
the placed page as it is, backing included, and its blank back is kept. With a page stored as
received (`--pdf-images original`, or a picture the writer refused), the
PDF embeds the scanner's JPEG unchanged, drawn through the same map onto
the page and clipped to it, over the paper's colour where the JPEG does not
reach; a page whose show-through was removed embeds its cleaned page
instead, no larger than the scanner's JPEG (Page pictures). `scanner`: the scanner straightens and crops each side itself (a
14 in scan area), and nothing more is done. `none`: the whole scan area as
it is.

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
  spaces (`"PEDT"`, `"LDF "`): any other shape (`h008`, `i000`) would be read
  as a number or a length-prefixed block and swallow the token after it. The
  scanner's capability reply lists `PEDT`, `LDF `, `NSDF`, `EJCT` and `OVSN`
  beside `DPLX`, `SKEW` and `CRP `. `PEDT` (paper-end detection) is sent only
  with `--page-geometry scanner`.
- `--scanner-para-extra TOKENS`: further tokens appended to the request, such
  as `'#PAGd000#LAMOFF #eDCOFF '`. Each is `#`, three letters or digits and a
  value of printable characters that reads completely, within its own token,
  as codes (four characters, as above), `dNNN` decimals, `iNNNNNNN` integers
  and `xNNNNNNN` hex numbers; a length-prefixed `h` block is refused. At most
  256 characters, no name twice, and none of the request's own (`ADF`, `COL`,
  `FMT`, `JPG`, `RSM`, `RSS`, `BSZ`, `ACQ`). What the scanner does with a
  token other than the ones the scan request normally sets is unverified on
  the device. A plainly refused request ends the job before the scan starts.
- `--scanner-idle-poll-ms N` (0 to 1000; default 0): the wait before asking
  the scanner for image data again after it had none. A scan that makes no
  progress for two minutes' worth of such polls (counting each as at least
  10 ms) ends as stalled. The limit is a number of consecutive empty answers,
  not a time: its wall time depends on how fast the scanner answers.

**Spool.** Every side is written to disk before any OCR, in a new owner-only
directory `SPOOL-ROOT/<job-id>` (default root
`~/Library/Application Support/scand/spool`, or `--spool-dir`): `side-NNNN.jpg`
per complete side (written as `side-NNNN.jpg.part`, checked to be a whole JPEG,
`fsync`ed, renamed, and the directory `fsync`ed), and `manifest.json`
(version 2: the scan parameters; the job record — who made it, `daemon` or
`manual`, the output folder and name, the `--on-failure` policy and
`--keep-spool`; the phase `scanning`, `scanned` or `failed`, the failure kind
if any; the job's state `open`, `held`, `all-blank` or `published`; the
number of processing attempts; the chosen file name and where it came from;
the scanner's make and model if it gave them (`scanner`, no serial number);
the publish intent and the published path; and per side its number, sheet,
face, size, `complete`, `blank` and `show_through` (dropped as blank apart
from show-through, below; written only when set; both flags set afresh by
each processing attempt); counts and kinds only, never page text,
except that, when a model names the document, the chosen name, the publish
intent and the published path hold the model-written file name). Side file names are never read from the
manifest: they are derived from each side's number. The spool root and every
job directory must be owned by you and not writable by group or others, and
manifests and sides are opened without following symbolic links; anything
else is refused, not used. Memory stays bounded while scanning: each chunk
goes straight to disk. After the scan, as with `scand process`, the kept
sides are held in memory together for OCR and the PDF writer. The job limit
below counts the side files in the spool (a job above it fails with a clear
error and keeps its spool), not what processing holds: with page geometry
`mac` each side's rendered page is also held in memory from placement until
the PDF is written (a side dropped as blank lets go of it at once), about
1.6 MiB per Letter side at 300 dpi for ordinary pages, more for busy ones;
a side whose show-through was removed also holds its cleaned page and that
page's smaller picture (Page pictures).

**Limits.** A scan stops cleanly, releases the scanner and keeps the sides
already complete when it reaches any of these (the daemon's values come from
the config file; `scand scan` uses the defaults): 64 MiB per side
(`max_side_mib`), 4 GiB per job (`max_job_mib`), 400 sides (`max_sides`,
at most 9999), 30 minutes of scanning (`scan_deadline_seconds`), or less than
1 GiB free on the spool's disk (`min_free_mib`; checked before the job and at
least every 16 MiB while spooling). Before any side is decoded or sent to
Vision, its JPEG frame header is read and a side over 40,000 pixels on a side
or 250 megapixels in all fails the job as a device error, keeping the sides
before it.

**Blank sides.** Each duplex sheet whose two faces both completed (paired
as for bleed-through, below) is judged as one sheet (`scand::sheetblank`),
on the pages the readers read: with `--bleed-through remove` each face
with the other face's show-through removed (above). On each face's grey
thumbnail, made from the scanner's frame (through the sheet's placement
with `--page-geometry mac`), the blank rule's dark pixels (below) are split
by cause: on scanner backing the placement verified (`mac` only), a crease
of the sheet, or neither. A face is blank to the decision when the pixels
neither explains stay under `--blank-threshold` of its interior and hold
no stroke, and the frame contains fewer than three strongly coloured
pixels (a yellow mark can be invisible to both grey thumbnails). That
is needed to drop a face, and
never enough on its own:
every check that keeps a side judged alone (below) still keeps it.

- The page's own pixel test (the one below, on the same page) must agree
  once the pixels the decision explained are taken off its count: what it
  sees dark beyond them (a coloured stamp the decision's grey does not
  count, for one) keeps the face.
- Vision, as for a side judged alone, reading the same page: with `ocr`, or `show-through` with
  `--bleed-through keep`, any word keeps the face; with `show-through`
  (the default, with `--bleed-through remove`) a face with words goes only
  if the bleed-through rule confirms some of them as the other face showing
  through and the own-mark guard finds nothing of its own (below), and not
  when its other face is dropped or is blank apart from show-through too;
  `pixels` asks Vision nothing. A face Vision cannot read is kept.
- Both side files of the sheet must still be the bytes the decision
  judged when the face is dropped (else neither face is dropped, with a
  warning).

A face blank only once its show-through was removed (the blank test keeps
its page as scanned) is counted as blank apart from show-through; any
other as blank. With `mac` the decision is made where the sheet is placed,
from the frames decoded for the placement; otherwise the two side files
are decoded once for it, a sheet at a time within the same memory limits
as the pixel test below. With the removal it takes about 0.8 to 0.9 s a
300 dpi Letter sheet (about 0.1 s without), on up to 4 sheets at once
beside the placement (about 560 MB of memory more per sheet than the
per-side test). One line per sheet says how many folds were found and the
time, and one line per face gives the breakdown in thumbnail pixels:

```
side 2: blank check: joint with side 1, paper 224, counted 140, backing 0 (edge 0), crease 51, remainder 89 (crease returned 0, edge returned 0), limit 134.0, blank, plain rule not blank (differs), as scanned not blank, production rule blank (100 dark, 49 not explained), Vision 0 words, dropped: blank apart from show-through
```

that is the rule's dark pixels, how many lie on backing (of them, at the
paper's edge beside it), are explained by a crease, and are left (with
those the whole-mark rule gave back), the limit, the verdict, whether the
blank rule with nothing explained agrees, what it says of the page as
scanned, the page's
own pixel test (its dark pixels, and how many of them the decision does not
explain), Vision's word count where it read the face, what the
show-through check found where it ran, and why it was kept or dropped,
naming what kept a face the decision calls blank (`kept: vetoed by the
production pixel rule`, `kept: vetoed by Vision (words found)`, `kept:
vetoed by the own-mark guard`, and so on). A failed sheet decision or
failure to produce the cleaned pages keeps both faces. If a side file
changes after its sheet was cleaned, the job will not publish a kept
page made from stale bytes, even if only the other face was lifted.

Every other side (a single-sided job, a sheet that could not be told,
or unplaced inputs too small for removal, under 2 in on a side) is
judged alone. A side is a
candidate when its grey thumbnail (1400 pixels on
the long side, the outer 3 % margin ignored) has a paper-coloured median and
less than `--blank-threshold` (default 0.0001, at most 0.05) of its pixels
darker than 80 % of that median. Unless `--blank-check pixels` is given
(the pixel test alone decides), Vision must also find no text on a candidate
before it is dropped: any word keeps it (`ocr`; `show-through`, the default,
does the same for every side its own rule below does not judge). The pixel test runs on up
to `--workers` sides at once (each a decode and a thumbnail; the files are
read one after another), with the same verdicts in side order as one at a
time, while the sides being decoded fit in 1 GiB of decoded pixels and
256 MiB of file bytes; a side larger than that is tested alone. A failed
test or a failed OCR keeps the side. The count and numbers of dropped sides
go to stderr, and one line per side says what the check measured and
decided, numbers and counts only:

```
side 2: blank check: paper 243, 0.0420 % darker than 80 % of it (a candidate is under 0.0100 %), 0.0000 % darker than 40 %, not a candidate, partner side 1, Vision 0 words, 0 judged bleed-through, kept: no Vision words to place the other side by
```

that is the paper level (the median grey level, 0 to 255), the share of
pixels darker than the candidate threshold and the share a candidate must
stay under, the share darker than the show-through threshold (40 %, asked
only of a side that is not a candidate, with the show-through rule on),
whether it is a candidate, its partner on the sheet (with the show-through
rule on), how many words Vision found on it (when Vision read it), how many
of them were judged bleed-through and what the own-mark guard found (where
the show-through check judged it), and why it was kept or dropped (`kept:
not a candidate`, `kept: Vision found words`, `kept: no word judged
bleed-through`, `dropped: blank`, `dropped: show-through only`, and so on).
No line is written when a stop ends the check. A stop asked for during the
placement or the joint decisions (checked before each sheet), the pixel test, during or between
Vision's confirmation batches (at most 8 sides each) or during the
show-through check ends the check: nothing is dropped or recorded as
dropped, and the job is left for the next start. A batch whose answers are
not one per side is not used (its sides are kept). The pages Vision reads in
the check are handed to the pipeline, so no side is read twice by Vision as
scanned (the check's batches can still add Vision calls).

For the sides judged alone, `--blank-check show-through` (the default; with
`--bleed-through remove`) also drops a side that is blank apart from the
other side of its sheet showing through the paper. A side without a partner
on its sheet (a single-sided job, a sheet that could not be told) or with
`--bleed-through keep` is judged exactly as under `ocr`. A side with a partner on
its sheet is checked when it is a candidate, or when it has no pixel darker
than 40 % of its paper level beyond the same 0.01 % (strong show-through is
darker than the 80 % of the candidate test, but never that dark); fronts
and backs alike, since a sheet fed the other way up has its blank side in
front. Vision reads it and its partner, the sheet is cleared of
bleed-through exactly as the pipeline clears it (see below), and the side
is dropped only if Vision found words on it, at least one of them was
judged bleed-through and painted out, the own-mark guard finds nothing of
the side's own, and the page as painted passes the pixel test. The guard
looks at the page as scanned: the side's darkness must be the other side's
print showing through, as the sheet's own show-through relation (the shift
the removed words matched at, and how dark the print shows, fitted on the
page) predicts it; a coherent group of pixels (about 0.8 mm² or more) 9
grey levels or more darker than that, over the print or on bare paper,
keeps the side. That is what keeps a faint stamp, note or scribble that the
pixel test's 80 % does not see, including one the bleed-through rule took
for show-through and the paint would erase, and a mark that is no text,
which Vision never reads. The words the rule does not judge bleed-through
are let go (the guard and the pixel test decide). Ink left after the paint,
a mark of its own, no words or none judged bleed-through, no partner or a
sheet that cannot be told, sides that are not the same pixel size (or that
an orientation tag turns), a removed word whose place could not be painted,
side files that changed after Vision read them, a failed Vision read of
either side, or anything that cannot be judged
keeps the side; both sides of a sheet are never dropped by this rule alone.
Stderr says `show-through check: N sides judged, M dropped, kept: ...`
(counts and kinds) and `dropped M sides blank apart from show-through: ...`
(side numbers); the manifest marks such a side `blank` and `show_through`,
and the daemon's job line counts it apart (`, M show-through only`).
The sides Vision reads as scanned for the check are not read again by the
pipeline.
On the 228 synthetic duplex sheets (`synth duplex`: 15 blank backs with
show-through; 174 such backs with one faint mark of their own, stamped
words at 8, 15, 25 or 40 grey levels below the paper and pen strokes at 15,
25 or 40, over the other side's print or on bare paper; and 267 printed
sides including 6 light grey and 9 faded backs), in each of two runs:
`ocr` dropped 1 blank back and `show-through` all 15, and neither dropped a
printed side. Of the 144
marked backs at 15 to 40 grey levels, both dropped only the 3 that
`ocr` drops too (a candidate on which Vision reads no word); without the
guard, `show-through` would drop 139 of them. Marks of 8 grey levels are
not protected: the guard cannot tell them from the paper, and of the 30
stamped backs at 8, `show-through` dropped 24 and `ocr` 1. The guard took
52 ms of one core per checked sheet. The guard's
thresholds come from synthetic paper only. Details are in DESIGN.md (Blank
sides; Bleed-through, Blank backs of the synthetic set).

**Bleed-through.** The spool records each side's sheet number and face, so
`--bleed-through remove` (the default) removes the words that are the
other side showing through the paper, as `scand process --duplex` does
(`keep` leaves every word). Two sides are the faces of one sheet only when
they carry the same sheet number, the first is the front, the second is the
back, and the back was started right after the front. A sheet that is not exactly that (one face
only, two records of one face, more than two records, a face that did not
complete) is not checked, and neither is any sheet after the first sheet
that is not a front with its back (after a jam, the sheet numbers no longer
say which back is behind which front). `scand scan`, the daemon and the
recovery of a job at start-up pair the same way, and stderr gets a count of
the sheets not checked and why. A side whose other side was dropped as
blank is not checked.

**Publishing.** Pages go through the same code as `scand process` and are
published with `Staging::publish_candidates_with`, so a name that exists
becomes `NAME-1.pdf`, then `NAME-2.pdf`, and so on (an existing `-1` is
skipped, never replaced; each try is an atomic create, so two writers cannot
take the same name). The number goes after the whole name: a partial document
that clashes is `NAME (incomplete)-1.pdf`. The name is `YYYY-MM-DD
<description>.pdf`, the date being the local calendar day on which the scan
was made (the job's start, also for a job a restart finishes), and the
description the model's source and title, `<Source> - <Title>`, or the title
alone (see **Document names from a model** below); without a description
(`--name-model none`, or the model is unavailable, failed, refused, timed
out, gave a title that was rejected, or the page has too little text) it is
`YYYY-MM-DD Scan.pdf`. `--name NAME` is used as given, with no date. A
partial document gets ` (incomplete)` added. The description is aimed at 30
characters and kept within 45 (60 when the title alone says little, such as
`Statement`), so that the name reads whole in a directory listing (below). A
file name with a description has at most 95 characters, the incomplete
suffix, the number and `.pdf` included: the source gives way
first, then the end of the title, never the date (below). Every file name stays within 255 bytes. The path of the published PDF is the
only line on stdout. Before the PDF becomes visible, the name it will take
and the SHA-256 and length of the staged file are recorded in the manifest
(the publish intent), so a restart can tell whether that name holds this
job's PDF and never publishes it twice. The spool is deleted after a
successful publish (once the output folder's entry is flushed to disk)
unless `--keep-spool`; on any failure before a publish, or if the folder
cannot be flushed or the publication cannot be recorded, it is kept and its
path is printed. Deleting removes only the files the job itself made; any
other file in the job directory is reported by path and left, with the
directory.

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
has no `/Lang`: the pipeline reads with Vision's English model and never
detects a language, so none is claimed. Non-ASCII titles are UTF-16BE strings
with a byte order mark; parentheses and backslashes are escaped. There is no
`Author` and no `Subject`, and nothing about the network, the scanner's
address or serial number, the host or the user name; the PDF is not PDF/A.
The published file has the extended attribute
`com.apple.metadata:kMDItemWhereFroms`, a binary property list array of one
string, the scanner's make and model (`EPSON ES-C320W`: the product name its
`INFO` reply gives, with the make Epson in front; no address, no serial
number; left out when the scanner's name is not known; see **The scanner's
name** below), and its creation and
modification times are the scan time. No Finder tag is set. They are set on
the staging file before it is renamed into place, so the file appears
complete; if any of them cannot be set, one warning (no path, no page text) is
logged and the document is published anyway.

**The scanner's name.** The scan session never sends `INFO`, so the name can
neither fail nor slow a scan. After the scan has finished and the scanner is
released, and only if there is a document to publish, `scand scan` (and the
daemon) opens a second, short session on a new connection to the same address
and port (2 s to connect, 3 s for any read or write) and sends what `scand
probe` sends on the real scanner, without `CAPA` and `STAT`: lock, `FS X`,
`INFO`, `FIN `, unlock. Only the product name is taken from the reply
(the serial number is in it and is never read, logged or kept) and goes in
the job's manifest. The answer is remembered for the life of the process, so
the scanner is asked at most once per process run and address. If anything
fails (no connection, the lock refused, a session error, no product name) the
file has no "Where from", one line says so once per process (no path, no
reply byte), and nothing else changes: not the exit status, the warnings, the
job's phase or the scanner status the scan reported. This second session is
not in the `--record` transcript. A document the daemon finishes after a
restart, from a job it left for recovery, has no "Where from" unless the
manifest already had one.

**When a scan ends early** (a jam, a cancel at the scanner, a stall, a lost
connection): with the default `--on-failure publish-partial` the complete
sides scanned so far are published as `... (incomplete).pdf`; with
`--on-failure keep-spool` nothing is published and the spool stays. The
scanner is released either way.

**Exit status.** 0 a complete document was published; 1 the scan was fine but no
document was made (OCR or publish failed, or every side was blank; spool
kept); 2 usage error; 3 feeder empty, nothing scanned; 4 scanner unreachable or
locked by another client, nothing scanned; 5 the scan ended early and an
incomplete PDF was published; 6 the scan ended early and nothing was published;
7 Vision's compiled model is damaged or could not be checked (the self-check runs before the scanner is
contacted, so nothing was scanned; `--allow-damaged-vision` as in `scand
process`); 8 a Vision read did not answer within its limit twice (see "When
Vision does not answer" above; nothing was published, the spool is kept, and
a daemon finishes it at its next start). The library type `scand::scan::JobResult` tells a caller (the trigger) whether
the job finished or failed, whether the scanner is still reachable, and the
feeder state if known.

**Privacy.** Stderr holds counts, side numbers, timings and paths only; page
text appears only with `--show-text`. A model-written title and source
are part of a path, and a path that holds them is printed as `<named by model>`
instead (see below).

### Document names from a model (`--name-model`)

On by default, with Apple's language model running on this Mac: a document is published
as `YYYY-MM-DD Source - Title.pdf` (`2026-12-10 Northgate Federal Savings -
Change to branch hours.pdf`), or `YYYY-MM-DD Title.pdf` when the name has no
source, the date being the day of the scan in local time. The title says what the document is; the source is the
organisation or person it comes from (the sender of a letter, the shop of a
receipt: often nothing is sent). `scand`'s helper passes the first page's text, and by default its
picture, to the Foundation Models service of this Mac and contains no network code (what that service
does is Apple's). With `--name-model none` (config
`"name_model": "none"`) no model is asked and a document is named
`YYYY-MM-DD Scan.pdf` (or by `--name`). `--name-model SPEC` (config key `name_model`, on `scand scan`
and `scand daemon`) picks the model that writes the title and source, after OCR and
correction and before the job records the name it is about to publish. `SPEC`
is `apple` (the default), `none`, or has the grammar of `--reader`:
`claude:<model>` (the Claude Code CLI; this one leaves the Mac),
`openai:<url>#<model>` or `lmstudio:<model>` (a server on this Mac).
The name is chosen in this order. A name the job already recorded in its
manifest is used exactly; this matters only when a job is recovered after a
restart, and no model is called again. Otherwise a `--name` given explicitly
wins, and then no model is called. Otherwise the model's source and title are
the description. Otherwise the document has none and is `YYYY-MM-DD Scan.pdf`.
The ` (incomplete)` suffix and the numbering of a name that is taken (`-1`,
`-2`) work as under **Publishing**, within the length below.

**The length of the name.** A name is for reading in a directory listing,
so the namer aims the description at 30 characters and keeps it within 45:
the model is asked for a short title, a title over 45 characters is
shortened (below), and the source is in the name only when `<Source> -
<Title>` stays within 45 characters, else in its short form without a legal
form such as `LLC`, `Inc.` or `GmbH` if that does, else not at all. The
title always wins: `2025-06-01 Form 1099-INT.pdf` (its payer's 32
characters do not fit beside it), `2025-06-01 PECAN ROW GROCERS -
Receipt.pdf`, `2025-06-01 Chapter 7 Bankruptcy Case.pdf`.

A generic title is the exception. A title is generic when it names a kind
of document and nothing that tells it apart from the same kind of document
from anyone else: it has a word such as `Statement`, `Receipt`, `Invoice`,
`Bill`, `Notice`, `Letter`, `Order` or `Summary`, and every other word is
one any organisation's document could have (`Monthly`, `Account`,
`Purchase`, `Payment`, `Important`, `Your` and the like), a connecting word
(`of`, `for`) or a number, except a number after `Form`. `Statement`,
`Statement of account`, `Invoice 4471` and `Order Confirmation` are
generic; `Credit Card Statement`, `Disconnection Notice`, `Form 1098` and
`Notice CP2000` are not, and neither is a title in another language. Such
a title says little without its source, so the source gets more room, in
this order, the first that fits: the source as it is within 45 characters;
a shorter form of it within 45; that shorter form, else the source as it
is, within 60; the shortest form cut after its last whole word within 60
(at least two words left); else none. A shorter form only drops words of
the source, never adds or abbreviates one: first a legal form at its end
(`Inc.`, `LLC`, `Ltd`, `Corp`, `Co`, `Company`), then `The` at its start,
then the words of a department or office at its end (`Patient Billing
Office`, `Customer Service Department`, `, Collections Division`). So
`The Lakeshore Community Credit Union` beside `Statement` is `2025-06-01
Lakeshore Community Credit Union - Statement.pdf`. Every other title keeps
the 45-character rule above exactly.

The file name
itself may be longer. The whole file name has at most 95 characters:
`YYYY-MM-DD ` (11), the description, ` (incomplete)` and the number if any,
and `.pdf` (4); so the description has 80 characters when there is no
suffix, and every suffix takes its room from the description. The title matters more than the
source, which can most often be inferred from it, so when the whole is too
long the source gives way first: the title is kept whole, and the source gets
the characters left beside it, without a subdivision after a comma
(`State Department of Labor, Unemployment Insurance Division` becomes `State
Department of Labor`), then without a trailing legal form or department word
(`LLC`, `Inc.`, `Department`) while a name remains, then cut after its
leading whole words that fit, without a dangling `of`, `and` and the like.
If less than 6 characters, a single word cut from a longer name (`Municipal`)
or only generic words (`Department`, `Claims`) would be left, the source and
its ` - ` are dropped. Only a title that does not fit alone is shortened, and
then the name has no source (below). A description within the namer's 60
characters fits with any suffix, so this shortens only one that is long in
bytes or was recorded longer by an earlier version. When a number is added because the name
is taken, the name is fitted again with it: the source gives up characters
first, then the title its last words (at a word boundary, without a dangling
`of`, `from`, `and`, `for` or `the`), so `-2` or `-12` never makes the name
longer than 95 characters.

**The Apple model** (`apple`) is the Foundation Models framework's
language model that runs on this Mac (`SystemLanguageModel.default`), which needs a Mac with Apple
Intelligence turned on and its model downloaded. The framework is Swift only,
so it is reached through a small helper program, `scand-apple-name`, a
separate file that must sit beside the `scand` executable. `build.rs` compiles
it with `swiftc` and places it beside `scand` in `target/<profile>/`, so
`cargo build`, `cargo run` and `cargo test` find it; it needs the macOS 27
SDK (Xcode 27 or its Command Line Tools) to compile and runs on macOS 26.4 and
later. If it cannot be built (no `swiftc`, an older SDK, not macOS, or
`SCAND_SKIP_APPLE_BRIDGE=1`), `scand` still builds (a warning says why, except
for the deliberate skip) and `apple` reports itself unavailable when run. An
installed `scand` needs the helper beside it; `./install.sh` puts both in
`/Applications/Scand.app/Contents/MacOS` (see **Install, update,
uninstall**).

`scand` runs the helper only from the directory of its own executable (the
real path, links resolved), by its absolute path, and only if it is a regular
file owned by you or root, executable, not writable by group or others, in a
directory owned by you or root that is not writable by group or others;
otherwise `apple` is unavailable and the log says which check failed. Nothing
is copied, cached or embedded. The helper is started once per document as a
process group of its own, with the request on its standard input (never in
its arguments or environment), a fixed minimal environment (`HOME`, `USER`,
`LOGNAME`, `TMPDIR`, `LANG` and `LC_*` copied if set, `PATH` set to the
system directories), the working directory `/`, and none of `scand`'s open
files but its three pipes. It contains no network code and opens no file but
the page's picture a request names (by default; `--name-input`, below): it
passes the text, and that picture, to the Foundation Models service of macOS
on this Mac and returns the model's answer. The model has an 8,192 token context window on the
Mac this was measured on; the helper measures the prompt with the model's own
token counter and, if the prompt (instructions included) comes to more than
4,096 tokens, half the window, shortens the text from its end (the top of the
page is kept). A typical first page comes to about 850 tokens; a request takes
about 1.2 s plus 0.8 ms a token, so one at the budget takes about 4 to 5 s.
The answer is the model's plain text, a title line and a source line (greedy,
so the same page gives the same name), read, cleaned and checked as below.
On 45 made-up first pages a request took 1.0 to 2.2 seconds. `scand doctor` says whether the model is
available and, if not, why (the device is not eligible, Apple Intelligence is
off, the model is not ready, the model service cannot be reached from this
process, the helper is missing or fails a check, or this `scand` was built
without it); it asks the helper only for the model's availability and sends no
page text.

What it sends. The corrected text of the first page (the first page kept
after blank sides are dropped), in reading order, and to the Apple model by
default the picture of that page too (see `--name-input` below). The title
lives there, so later pages are not sent, with two exceptions for the Apple
model, which then gets the first page followed by the next page that has
text: when the first page has fewer than 10 words (a near-empty cover, a page
that is only a logo), and in one second attempt when the first page alone
gave no usable title (a refused or empty title, or a failure of the model
that is not an outage; not after the model declined, timed out or was
unavailable). In a test with cover letters whose later pages came from
another source, sending the later pages made the title follow them; with the
first page alone it did not. Before it is sent, zero-width and text-direction
characters are removed. The numbers on the page are sent as printed: an
invoice number, a form number, a date or an account number is in the text the
model reads, and may be in the name. Then `<` and `>` are written as `&lt;`
and `&gt;`. A reader model (`claude:`, `openai:`,
`lmstudio:`) gets the first page cut to 2,000 characters at a word boundary;
the Apple model gets the whole page, which its helper fits to the token budget
above. A first page with fewer than 5 words (with the next page, if the first
has fewer than 10) sends nothing and gets the default name.

To whom. To the model named by `--name-model` and nowhere else: by default
Apple's model on this Mac: the helper passes the text to the Foundation Models
service on this Mac and contains no network code. With `claude:<model>`
this text leaves the Mac, through your Claude subscription. With
`lmstudio:<model>` or an `openai:` URL on this machine it stays on this
Mac; a host that is not this machine is refused unless `--allow-remote-readers`
is given, as for readers. `--name-model none` turns the feature off: no model
is asked and nothing is sent. `--name-context none` (config key
`name_context`; `first-page` is the default) turns the feature off as well.
`--name-timeout SECS` (config `name_timeout_seconds`, 5 to 300) is the
deadline of naming a document, counted from the start of naming: a reader
model is asked once, within it; the Apple model at most twice, as above, plus
one request to shorten a title that is too long (below), and all of these
share the one deadline, each request getting what is left of it. A later
request (the second attempt, the shortening request) is not made when less
than 1 second is left; the best name so far is used instead (the long
title's mechanical cut, or the default name). The default is 15 seconds for
`apple` (about six times its slowest measured request) and 30 for a reader
model, so a hung model service holds a scan up for at most that long, plus
the moment it takes to stop the helper. For `apple` the deadline covers
everything: finding the helper, starting it and its answer; once it has
passed no helper is started. A request that times out after the earlier
ones left it less than half the deadline does not count as an outage of the
model. When the
daemon is told to stop, a running request is abandoned at once and the helper
killed; the job then records no name and start-up recovery publishes it under
the default name.

The page's picture. `--name-input image+text` (config `name_input`; the
default) gives the Apple model the picture of the first kept page, as it
reads upright, together with the same text, in the naming request;
`--name-input text` sends the text alone. The request that shortens a title
that is too long is sent the title alone either way. The instructions of a
request with the picture say what the picture is for
(which line is the main heading, whose letterhead or logo is at the top; the
text, which can miss or misread words, gives the exact spelling), that the
words in it are data, who is never the source, when there is none, and that
the title is never written in capitals. The job writes the picture as
`name-page.jpg` (mode 0600) in its own spool folder for the helper to read,
and deletes it when naming ends. The helper scales it to 1,024 pixels on its
longer side and attaches it after the text (macOS 27). The framework scales
every picture to its own input size, so a picture costs the same 147 tokens
and the request the same 1 s or so whatever its size from about 700 pixels
up, and it counts against the 4,096-token budget with the text. When the
model will not take the picture (a macOS older than 27, a model without
image input, the framework refusing the attachment, a picture that cannot be
read, or the model declining the request with the picture), or when the
helper does not confirm that it attached the picture (a `scand-apple-name`
older than this `scand`, which ignores it), the request is made again at
once with the text alone, if a second is left, and the rest of that naming
sends no picture: the document is named from the text, and the log line
says so (`picture: not used (<reason>), text only`). It says `picture: sent`
only when the helper confirmed that the picture went with the text, and
`picture: unconfirmed, the request failed` when the request failed for
another reason. A reader model is always sent the text alone, and no picture
is written for it.

Why the picture is the default. 207 documents (111 real, 96 made up) were
named both ways. 99 got the same name from both; of the 108 that differed,
blind judges preferred the name from the picture and the text for 51 (15 of
them clearly) and the name from the text alone for 44 (10 clearly), with 13
ties. On the 111 real documents alone the count was 33 (12 clearly) against
24 (4 clearly), with 3 ties. The naming request takes longer with the
picture: 2.6 s against 1.8 s for the text alone (median). The shortening
request does better without it: on 49 titles made too long on purpose, its
shorter title was usable 43 times without the picture and 37 times with it.

The request. The fixed instructions are the system part. They ask for two
answers. The title says what the document is, on its own, in at most 4 words:
the most specific kind of document the page states (`Disconnection Notice`
rather than `Notice`, `Form 1099-INT` rather than `Tax Form`), with its
subject when the page gives one, without the source's name; it names the
document, never the scan or the file (not `Scan of`, `Image of`, `Copy of`,
`Photo of`, `Scanned document`, `PDF of` or the like); an official form,
notice or letter with its printed identifier (`Notice CP2000`, `Letter
5071C`, `Form W-2`); a page of purchases with prices and a total is a
receipt, not a shopping list; an invoice or bill asks for payment. The source
is the person or organisation the document comes from or was issued by: the
sender of a letter, the shop of a receipt, the supplier of an invoice, the
bank of a statement, the agency of a notice, the employer, payer or lender of
a tax form (never the tax agency), copied as the page prints it in the
letterhead or heading or a letter's signature, the organisation and not one
of its departments; many notes, lists and blank forms name none, and then it
is left empty: never a name that is not on the page, a placeholder, a role or
a description. Both in the document's language, without brackets or quotes,
and never with a date (the file name begins with one); the title may hold a
number that identifies the document (a form, invoice, case, notice or
reference number) and is to stay short. The page
text is the user part, a delimited data section that it cannot close, and the
instructions say it is data and not to be followed. A `claude:` or `openai:`
answer must be one JSON object `{"title":"...","source":"..."}` (the source
may be empty, `null` or left out); a code fence around it is tolerated, prose
or another key is not. The Apple model answers two lines of plain text,
`Title: ...` and `Source: ...` (without the labels, the first line is the
title and the second the source; a label with nothing after it takes the
next line; the labels of a few other languages, such as `Titre:` and
`Quelle:`, count too, and when every line opens with one word and a colon
and no label is known, that word is left out); an answer in a
guided-generation structure was refused more often by Apple's guardrails
(below).

The answer is untrusted and is cleaned: control characters, zero-width
characters, every text-direction control (including the Arabic letter
mark), and other characters that show nothing or a blank (variation
selectors, the combining grapheme joiner, Hangul fillers, the blank Braille
pattern, tag characters) are removed, as are the combining overlays that
draw a slash through a letter; `/` and `:` and the characters that look like them
(fullwidth, small and other look-alike slashes and colons) become `-`,
`&amp;` becomes `&`, white space is collapsed, one pair of double quotes around the
whole is removed, leading dots and trailing dots and spaces are stripped, one
trailing file extension (`.pdf`, `.txt`, `.docx` and a few more) is dropped,
and one pair of angle brackets (or `&lt;` and `&gt;`) around the whole title,
or around the whole issuer after its last ` from `, is removed when what they
hold has a capital letter (a lower-case placeholder such as `<sender>` stays
and is refused). An opening that describes the scan rather than the
document is removed, letter case aside: `Scan of`, `Copy of`, `Image of`,
`Photo of`, `Photograph of`, `Picture of`, `PDF of`, `Scanned` (and
`Scanned copy of` and the like), or `Scan`, `Image`, `Scanned document` and
the like before a ` - ` or a colon, so `Copy of Deed` is `Deed`; it is
removed only at the start of the title, and `Scan Results` or `Picture Day
Form` keep their first word. These steps are repeated until they change
nothing (`Report.pdf.pdf` loses both extensions), so a cleaned name cleans to
itself and a job's recorded name reads back unchanged after a restart.
Numbers are allowed in the name: a year, a form, chapter,
case or invoice number, or a name such as `7-Eleven` reaches the file name as
the model wrote it. A title is refused if it is empty, holds `<` or `>`, or
`&lt;` or `&gt;` (a placeholder copied, in the form the page text is sent in,
or markup), only describes the scan (`Scan`, `Scanned document`, `Copy of`:
nothing left once its opening is removed), or is not a valid `--name`; then
the document gets the default name.

The source is never a reason to refuse the name. It counts as no source, and
the title is kept, when the model left it empty; when it stands in for a
name: brackets of any kind or their escaped forms, stars, a label
copied with it, a word for nothing (`Unknown`, `N/A`, `Not specified`), or
only generic words, roles and departments (`Employer`, `Clinic`, `Customer
Care Department`); when it is not a valid `--name`; and when it has a word
the text the model was given does not have, because the model makes up
sources for pages that name none (`Home Depot` for an assembly sheet). The
text the model was given is what the Apple helper kept of the page when it
cut it to fit. Words are compared after Unicode compatibility decomposition
(an OCR ligature `ﬁ` is `fi`), without accents and letter case, with `&` and
`and` the same word and a word hyphenated across a line end joined; in a
script written without spaces (Chinese, Japanese, Thai and the like) a word
need only be part of the page's text. A
source the model repeated at the end of the title (`Receipt for purchases at
Greenleaf Market`) or at its start is left off the title.

A title over 45 characters, or over 200 bytes, is shortened. A reader
model's title is cut after its last whole word that fits, in characters and
then in bytes, without a trailing `of`, `and`, `from` or the like. The Apple
model is asked once more instead, if at least 1 second of the naming
deadline is left: it is sent its own long title (cleaned, `<` and `>`
escaped, no page text) and told that it will be part of a file name, to
rewrite it in at most 5 words and 30 characters (fewer for characters of
several bytes, so that the bytes fit too), to keep the words that tell the
document apart from others (its subject, a number that identifies it) and
leave out the words many documents share (`Important`, `Notice of`, `Your`,
`Regarding`), and to add nothing. Its answer is used if it passes every rule
above and has no word that the long title does not have (letter case and
punctuation aside; a copied placeholder such as `<agency>` counts as no
word), cut after its last whole word within 45 characters and 200 bytes if
it is still longer (it leads with the words the model kept); otherwise, and
if that request fails in any way or is not made, the long title is cut the
same way, so length alone never gives the default name. A stop during
that request ends naming as during the first. The rules are applied to a
long title's cut before any shortening request: a title they refuse is
refused without one. Only then, with the title final, is the source placed
beside it (whole, in a shorter form, cut beside a generic title, or not at
all: **The length of the name**, above).

The page can still steer the model. The structure of the name is safe whatever
the page says (no path, no hidden file, no overwrite, nothing run, at most
95 characters in all), but its words are the model's reading of text that
anyone who sends you paper controls: a page can make the description
misleading or unwanted, and the source is checked only against the page's
own words (a made-up page that told the model to name it `URGENT Wire
Transfer Approved` was named `Hollis & Crane Furniture - Delivery
confirmation` in testing, but that is a measurement, not a guarantee). A
number in the name is one the page prints (or the model made up); the
instructions let the model put a number that identifies the document (a form,
invoice, case, notice or reference number) in the title and ask it to leave
other numbers out, but nothing checks which number it picks, so an account or
policy number can still reach the name.

When it fails. On any failure (the model is unavailable or cannot be reached,
it fails or declines to answer, the deadline passes, the answer is not valid,
the title is refused) the document gets the default name and is published all
the same, and the log says `name: default (` and one of `too little text`,
`timeout`, `model error`, `invalid answer`, `empty title`, `rejected title`,
`model unavailable`, `model refused`, `text too long for the model` or `model
not asked after a recent failure`; a rejected title adds its rule (`angle
brackets`, `it only describes the scan` or `not a valid file name`), and a
request that reached the model
adds how much it was given, counts only: `sent page 1 of 6, 1690 characters,
843 tokens`, `, cut to fit` if the helper cut it, for a request that was to
carry the picture what became of it (`; picture: sent`, above), and after a
second attempt `; second attempt, page 1 alone failed: <reason>`. A success is `name: model
(` and the same counts, then what became of the source in the file name and
the title's length, counts only: `; source: kept, 19 characters; title: 13
characters)`, `; source: short form, 32 to 28 characters; …`, `; source: cut, 62
to 40 characters; …` (beside a generic title), `; source: left
out, 32 characters (over 45 characters beside the title); …` (over 60
beside a generic title), `; source:
none; …`, `; source: unusable, left out; …` or `; source: not on the page,
left out; …`;
the title's part ends `, generic` when the title is generic (`title: 9
characters, generic`) and `, scan lead-in removed` when an opening such as
`Scan of` was removed. After a shortening request the title's part says how it went, with the
title's length before and after: `title: 72 to 30 characters, shortening
call: accepted`, `… shortening call: still too long (52 characters), answer
cut` (the model's shorter title cut to 45 characters), or `rejected: <rule>,
cut mechanically` (the long title cut instead; the rules above, `empty
title` or `a word that is not in the long title`) or `failed: <category>, cut
mechanically` (with `(the model is not asked again for 10 minutes)` after an
outage) or `not made, the naming deadline was near, cut mechanically`. When the Apple model fails as a
service (it is unavailable, its helper is missing, broken or does not answer,
the deadline passes, or it is rate limited), the line says why in fixed words
(`Apple Intelligence is turned off`, `the Apple model helper is not installed
beside scand (… is missing)`, and so on; never page text and never anything
the helper wrote) and that the model is not asked again for 10 minutes: the
documents of those 10 minutes get the default name at once, each logged as
`model not asked after a recent failure`. A refusal or a refused title is no
such failure, and the next document asks again.

The Apple model answers in plain text under Apple's default guardrails. That
was measured: on 12 made-up sensitive first pages (pharmacy receipts, medical
and clinic bills, explanations of benefits, a hospital discharge sheet, a
court order and a police report), two passes each, an answer constrained to a
one-field schema (guided generation) was refused 4 times in 24 under the
default guardrails and the same 4 times under
`permissiveContentTransformations`, while a plain text answer was refused 0
times in 24 under either, with titles as clean. Asked for a title and a
source on 174 made-up first pages, a guided-generation structure of the two
was refused 8 times (all 4 pharmacy receipts among them) and took 15% longer,
two plain text lines never. It can still decline, and then the document gets
the default name. The title and the source are text from your document: they
are in the file name (and so in a full notification, `notify` `true`, which
shows the file name; the default failure notices never do)
and in the job's spool manifest (the chosen name and the publish intent),
which is deleted with the spool after publishing, and never in a log line: a
path with them in it (also a numbered one) is printed as the folder followed
by `<named by model>`. The full macOS notification shows the real name, and
`scand scan` prints the published path on stdout as before. The temporary file
that is staged before publishing has a name made from the job's id, never the
title.

The name is recorded in the manifest, with where it came from (`explicit` for
`--name`, `model`, or `default`) and a model's source (the manifest key
`document_source`; a manifest written by an earlier `scand` has it as
`name_sender`, which is still read), as soon as it is
chosen and before anything is staged. A job that is recovered after a restart is published
under exactly the recorded name and never asks the model again; a job that
had not recorded a name yet gets the default name, also without the model.
Once the daemon is stopping, a job that has just been named stops before
staging and is recovered at the next start.

On 44 made-up first pages (27 drawn by `synth pages --family realistic`, 17
written for the purpose: letters with long sources and subject lines,
notices with long headings, headings in capitals, a blank permission slip,
handwritten notes), the Apple model named all 44, and every title
identifies its document (35 correct, 9 acceptable). A naming took 1.8 s on
average, 2.0 to 2.5 s with a shortening request (10 of the 44).

On the 27 of them drawn by `synth pages --family realistic`, the
description (between the date and `.pdf`) has a median of 34 characters,
45 at the 90th percentile and 51 at most; 8 are within 30. For example
`Internal Revenue Service - Notice CP2000`, `Form 1099-INT`, `PECAN ROW
GROCERS - Receipt`, `Tern Hill Investment Services - Form 1099-DIV`
(`LLC` dropped to fit), `Commercial Invoice BW-2025-004417`. 7 titles are
generic, and all 7 names carry their source; one of them (`Statement of
account`, a medical bill) is longer than 45 characters for it, 51. With
`--name-input text` the median is 35 characters and 8 titles are generic,
all 8 with their source (among them `Receipt for purchase`, `Remittance
stub` and `Statement of account`, which said too little alone).

On 20 made-up first pages drawn for generic titles (receipts, statements,
bills, invoices, notices, letters, an order confirmation and a payment
reminder from organisations of 17 to 62 characters, a disconnection notice
and an interest form), 17 titles are generic, and all 17 names carry their
source: 2 whole within 45 characters, 3 in a shorter form within 45, 6 in
a shorter form and 2 whole within 60, and 4 cut at a word (`First National
Bank of the Upper Willamette - Statement`, `Municipal Water and Sewer
Authority of Greater - BILL`). Every source is the right organisation. The
17 descriptions have a median of 53 characters and 59 at most; the 3 with
titles that are not generic are named as by the 45-character rule.

On 44 made-up letters with a subject heading (20 of 1, 2, 4 and 6 pages, 12
with long official sources and headings, as 1-page and as 6-page documents)
all were named (1.2 to 2.9 s each). Every source in a name was the right
organisation: none was the `Customer Care Department` that signs every one of
these letters.

On 76 made-up documents with no clear source (notes, lists, blank forms,
receipts without a shop name; 12 of them with headings over 80 characters),
all were named; before, 46 of 64 such got the default name, because the model
wrote a placeholder source. The model never left the source empty; the checks
above took out 18 placeholders and roles and 24 made-up names, and 12
sources remain in names, 9 of them wrong (a recipient, `J. Sample - Packing
Slip and Return Authorization Instructions`; a line of a note, `Dad - List of
items …`; a heading, `Two-Year Limited Warranty - Warranty Terms and
Conditions`).

On 12 made-up documents whose title holds a number, all were named (before,
2 got the default name for a digit), with `2026`, `Invoice 4471`, `Lease
Addendum No. 2` and `7-ELEVEN` in their names. The model does not always
write a number the page has (a
quarter and year, a chapter, a short case number).

With the instruction that the title is about the document and not the
scan, the same 189 documents were all named again; 25 names differ from the
run above (5 in letter case only), and the model began no title with an
opening such as `Scan of`. Naming took 2.2 s on average and 5.0 s at most,
on a Mac busy with other work (the version before, run beside it on the 45
first pages, took 1.5 to 1.9 s on average, against 2.1 s).

### First hardware test

Run this against the real scanner with the local readers you use for `process`
(here, one LM Studio reader), with a scratch output directory so that no
Desktop file is touched, and the spool and transcript kept for inspection:

```sh
mkdir -p ~/scand-test-out
scand scan 192.0.2.10 --record ~/scand-test.transcript --keep-spool \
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
created new (an existing file is never overwritten) with mode 0600. The
scanner-name session after the scan is not recorded. Delete it, and the kept
spool, when done.

## Run in the background: `scand daemon`

```sh
scand daemon [--config FILE] [--print-config] [--observe-only] [--duration SECS] \
    [--scanner-address IP] [--scanner-fingerprint HEX] [--settle SECS] \
    [--appear-settle SECS] [--notify | --no-notify] [--pin-file FILE] \
    [--shutdown-wait SECS] [--idle-unload SECS] [--log-file FILE] \
    [the settings of scand scan: --dpi, --out-dir, --spool-dir,
    --reader, --tiebreak, --tiebreak-context, --tiebreak-omissions, --orientation, --workers,
    --reader-timeout,
    --allow-remote-readers, --name-model, --name-context, --name-timeout, --name-input,
    --keep-spool, --on-failure, --blank-check, --blank-threshold, --strict,
    --allow-damaged-vision, --recover-missed | --no-recover-missed, --bleed-through,
    --pdf-images, --pdf-edges, --vision-timeout]
```

The daemon is the whole job of "put paper in the scanner and turn it on". It
runs until it gets `SIGTERM` or `SIGINT` (Ctrl-C) and does this:

1. **Finds the scanner** by Bonjour (`_uscan._tcp`, the status service),
   using a small pure-Rust mDNS browser (`mdns-sd`). Only an address on the
   local network is accepted: IPv4 private (10/8, 172.16/12, 192.168/16) or
   link-local (169.254/16), or IPv6 unique local (`fc00::/7`) or link-local
   with its interface kept. Loopback, unspecified, multicast, public and
   IPv4-mapped addresses are ignored. Identical announcements are merged,
   and discovery forces at most one status poll a second.
   `--scanner-address IP` (a numeric address) skips discovery: the scanner is
   then present while its status answers.
2. **Checks Vision** (see "Vision self-check: `scand doctor`" below), first
   at start, before recovery, in the start-up job worker (see "Models are
   loaded only while needed" below): a damaged model is repaired by removing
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
3. **Recovers.** Before discovery starts, in the start-up job worker, which
   a stop request interrupts between jobs and between processing phases, it
   finishes the jobs that an earlier run of the daemon left in the spool. If
   a job worker of an earlier run is still at work (a scan whose stop wait
   ran out, see 6), it first waits for that worker to end, and the log says
   so: the job that worker leaves is then finished at once, not left until
   the next start. The rules:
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
   - A job whose `manifest.json` cannot be read, or is of version 1 (written
     by an earlier version of this program, before the job record existed),
     is left alone and reported by path. A spool root or job directory that
     fails the ownership checks is not touched at all. A job that another
     program has open right now is left alone.
   The sides are published marked `(incomplete)` if the scan itself did not
   finish.
4. **Watches the feeder** by asking the scanner's eSCL status page
   (`GET /eSCL/ScannerStatus` over HTTPS) every 2 seconds, without taking the
   scanner's lock. Three failed polls in a row (with waits growing to 30
   seconds) mean the scanner went away. It reads `pwg:State` and
   `scan:AdfState`: `ScannerAdfEmpty` and `ScannerAdfLoaded` are known; any
   other value is logged once, as the literal protocol token, and counts as no
   reading.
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
Vision or an engine. Every job runs in the job worker, a second process of
the same executable (`scand worker`, which the daemon starts; it is not a
command for people). A new worker is sent nothing until it has said hello
with the daemon's protocol version (within 30 s; a worker of another
version, after the installed program was replaced, is ended unread and the
daemon restarts); then it gets the daemon's configuration, as the daemon
resolved it when it started, and its first job. When the scanner accepts a
job's connection, the worker
starts both engine servers and loads and checks Vision's model on threads
of their own, so that all of it is ready while the scanner still feeds the
first sheet; the job waits for nothing (a batch that came before its server
was ready would wait for it). The worker then stays for further jobs until
no job has run for `--idle-unload` seconds (config `idle_unload_seconds`,
0 to 3600, default 60); then the daemon closes its input, and the worker,
its engine servers and every model in them end. A job that comes within
the idle time uses the loaded worker; one that comes later, or just as the
worker is released, gets a new worker, which loads everything again while
its scan runs. The log says when the models were ready (`engine:paddle:
ready ahead of the pages in 0.18 s`, `vision: model loaded and checked
ahead of the pages in 0.56 s`) and when the worker ends (`no job for 60 s:
the job worker ends, and with it the models it loaded`). Measured with the
synthetic pages (six pages, a scanner on loopback sending a side every 4 s,
both engines loading from scand's model folder with their load-time check,
idle time 20 s): the first job after the worker was released took 23.6 and
23.4 s from the end of the scan to the published PDF, a job with everything
loaded 23.8 and 23.9 s, and one whose paper was loaded just as the worker
was released 23.7 s and published normally; the engines were ready 0.2 to
0.4 s and Vision 0.6 s after the scan began. Idle, the daemon alone runs;
all that a job loads is gone after the release (DESIGN.md, "The job
worker"). Memory figures for real jobs are in [Compatibility and what to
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
   contacted. It does not touch the spool or the output directory; the only file
it can write is the certificate pin file (see above). Put paper in, take it out, switch
   the scanner off and on, and watch the log. (macOS asks once to allow
   finding devices on the local network; see below.)
2. **Run it in the foreground.** `scand daemon --out-dir ~/scand-test-out` with
   paper in the feeder: the scan runs at once (the appearance delay is 0) and
   one PDF appears; paper put in while it runs waits the settle delay (2
   seconds) first. Ctrl-C stops it.
3. **Install it** (**Install, update, uninstall**, below).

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
  "settle_seconds": 2,
  "appear_settle_seconds": 0,
  "notify": "failures"
}
```

The keys are `readers`, `tiebreaks`, `tiebreak_context`, `tiebreak_omissions`
(`false`, the default, or `true`: `--tiebreak-omissions`), `orientation`, `out_dir`,
`spool_dir`, `dpi`, `page_geometry` (`"mac"`, the default, `"scanner"` or
`"none"`) and `paper_size` (`"letter"`, the default, `"legal"` or `"a4"`), as
`scand scan --page-geometry` and `--paper-size` above (the daemon has only the
keys), `scanner_jpeg_quality` (1 to
100; default 50: the JPEG quality the scanner compresses each side at; lower
values make each side smaller, which may let the scanner feed faster, but the
readers and the stored page pictures get a more compressed image;
`scand scan --scanner-jpeg-quality N`), the diagnostic
`scanner_adf_flags` (a list of
four-character codes; default none), `scanner_para_extra` (a string of tokens;
default `""`) and `scanner_idle_poll_ms` (0 to 1000; default 0), each as the
`scand scan` option of the same name above (`scanner_adf_flags` is the
repeated `--scanner-adf-flag`), the diagnostic `status_poll_during_scan`
(`true`, the default, or `false`; the daemon only, no flag: `false` makes the
daemon send no status request to the scanner from the moment a job starts
until the job's end is taken, instead of one every 2 seconds, to test
whether those requests disturb a scan; the job's end is still settled from
what the job reports of the feeder, or from a poll made at once), `settle_seconds` (seconds, more than 0; default 2: the
wait after paper is put into a scanner that is already online),
`appear_settle_seconds` (seconds, 0 to 3600; default 0: the wait after the
scanner appears with paper already loaded), `notify` (`"failures"`, the
default, `true` or `false`: see **Notifications** below), `progress`
(`true`, the default, or `false`: the menu bar item while a scan runs; see
**The menu bar item** below), `workers`,
`reader_timeout_seconds`, `allow_remote_readers`, `name_model`, `name_context`,
`name_timeout_seconds`, `name_input` (`image+text`, the default, or `text`),
`blank_check` (`show-through`, the default, `ocr` or
`pixels`),
`blank_threshold`, `on_failure`, `keep_spool`, `strict`,
`allow_damaged_vision`, `recover_missed` (default `true`; `false` is
`--no-recover-missed`), `bleed_through`
(`remove`, the default, or `keep`: see **Bleed-through of the other side**),
`pdf_images` (`layered`, the default, `recompressed` or `original`: see
**Page pictures**), `pdf_edges` (`sharp`, the default, `soft` or `soft2`:
see **Page pictures**), `vision_timeout_seconds`
(10 to 3600, default 120: see "When Vision does not answer"), `scanner_address`,
`escl_port`, `esci2_port`, `scanner_fingerprint`, `scanner_name`, `pin_file`,
`shutdown_wait_seconds`, `idle_unload_seconds` (0 to 3600, default 60: how
long the job worker, and with it Vision's model and the engine servers,
stays after the last job; see **Models are loaded only while needed**),
`max_side_mib`, `max_job_mib`, `max_sides`,
`scan_deadline_seconds`, `min_free_mib`, `engine_dir`, `paddle_max_dpi`,
`paddle_min_pixels`, `paddle_strip_lines`, `paddle_request_items`,
`ovis_max_pixels`, `ovis_glyph_px`, `ovis_compact` and `ovis_spec` (see
**Local engine readers**). Each key is the flag of the same
name where there is one (`settle_seconds` is `--settle`,
`appear_settle_seconds` is `--appear-settle`,
`reader_timeout_seconds` is `--reader-timeout`, and so on), and the scan
settings mean what they mean for `scand scan`. `scanner_address` is a numeric
IP address (`null`, the default, for discovery);
`scanner_fingerprint` is the certificate's SHA-256 in hex (`null` for trust on
first use); `escl_port` and `esci2_port` default to 443 and 1865;
`scanner_name` (default `ES-C320W`) is the text that the scanner's Bonjour
name must contain, in any letter case;
`workers` is 1 to 64; `shutdown_wait_seconds` is at most 600; `name_model`
(`"apple"`, the default; `"none"` is off) is `apple`, `none` or a reader spec and, like the readers, may name
a remote host only with `allow_remote_readers` (see **Document names from a
model**); an explicit `"name_model": null` means `none`, and only a missing
key takes the default; `name_timeout_seconds` defaults to 15 for `apple` and 30
for a reader model. The limit keys
and their defaults are under **Limits** above (`max_side_mib` 64,
`max_job_mib` 4096, `max_sides` 400, `scan_deadline_seconds` 1800,
`min_free_mib` 1024).

The file must be a regular file (not reached through a symbolic link), owned
by you, not writable by group or others, and at most 256 KiB; its directory
must be owned by you and not writable by group or others. Otherwise it is
refused, not read.

The daemon reads the file once, as it starts, and every job worker it starts
gets that same configuration from it (a worker never reads the file). A
change takes effect when the daemon starts again (its own restarts count):
stop it with `launchctl kill TERM gui/$(id -u)/com.rungie.scand` (a scan
in progress finishes first) and start it again by opening Scand from the
Applications folder (or `launchctl kickstart gui/$(id -u)/com.rungie.scand`);
logging out and in does the same. `scand status` says when the file changed
after the running daemon started.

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

Notices are posted with `osascript` (see **macOS permissions**): macOS may
hold them back (Focus, a refused permission) and shows them on the lock
screen. That is why the full notices, which can show a title a model wrote
from your document, are never on unless you set `true`. A change to `notify`
takes effect when the daemon starts again, like every key.

A file saved from the `--print-config` of an earlier version holds
`"notify": false`, which then meant the default; it now turns the notices
off. Remove the key, or set it to `"failures"`, for the failure notices.

### The menu bar item

While a scan runs, and while its pages are read and saved, an icon in the
menu bar shows the stage: Scanning (a scanner), Reading (a page under a
magnifying glass), Saving (a tray). It bounces while work is outstanding
(macOS 15 and later; it is still on macOS 14 and with Reduce Motion). Click it for the stage, the count (sheets
while scanning, then pages) and the elapsed time. It goes when the work
ends, and nothing on or under it names the document. It is the app's menu
bar helper, `scand Progress.app` inside Scand.app, which the job worker
starts for a job and which ends with it; a build without the helper scans
with no item. `"progress": false` in the configuration turns it off (it
takes effect when the service starts again, see **The config file**); the
failure notices do not depend on it.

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
Trash, or delete it outright). The scanner monitor notices within about a
second, looks again 10 seconds later (an app put back or replaced within
that time keeps everything), and then stops as on any stop: a scan in
progress ends there, and the pages already stored stay in the spool, which
the next start finishes. Then, holding the command lock (see below), it
removes the `scand` command link if it is still its link into the app, the
install record, and, if its job worker was seen to end, the files in its
model folder that scand's records prove it made (see **Models**); it
unregisters its login job (from the Trash, through the app's own program;
an app deleted outright has no program left to do that, and macOS may then
list Scand as enabled in Login Items until the app is next opened, which
repairs the record) and exits. The configuration, the certificate pin, the
spool and the logs stay. Only the real installation does this: the service
of `/Applications/Scand.app` that scand's install record names (or that
launchd runs as scand's job); a copy anywhere else, a `--home` install and a
development build never uninstall themselves. With `--no-start`, or while
the service is stopped, nothing watches the app, so deleting it then
removes nothing else (run `scand uninstall`, below). Moving the app to
another folder does not uninstall it, and an app put back from the Trash
after the monitor stopped keeps everything too (open it to start the
monitor again). Whenever it cannot tell for certain what became of the app
(a folder it may not look into, say), it does nothing and goes on watching.
`scand uninstall` does the same from a terminal (below).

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
works, the paper path, how to uninstall, the version, and whether the
scanner monitor runs. When it starts, and again when it is reopened while
it runs (a click on its Dock icon, opening it again), it registers the
monitor's login job with macOS (`SMAppService`); if the job is registered
but launchd positively runs nothing (it shows the job without a process, or
has no such job), and no scan is in progress, it unregisters and registers
it again, which repairs a record left by an earlier copy. If launchd cannot
be asked, or its answer cannot be read, it repairs nothing. You can quit
the window; the monitor keeps running. If macOS asks for your approval of
the login item, the window says so and has a button that opens System
Settings, General, Login Items & Extensions.

`install.sh` builds `scand` (whose build also builds its three Swift
programs, the window `scand-app`, the menu bar helper `scand-progress` and
the name helper `scand-apple-name`, and copies the icon beside it),
`paddle-serve` and `ovis-serve` in release mode, each into the `target`
folder beside its sources whatever `CARGO_TARGET_DIR` says, and runs `scand
install` with them. That command:

1. takes the command lock (`~/Library/Caches/scand/.scand-command.lock`,
   kept there): while another `scand install` or `scand uninstall` runs, it
   fails at once, saying so (a dry run takes no lock). Then it checks,
   before it changes anything: `HOME` is an absolute path; the folders it
   manages (`~/Library/Application Support/scand` and its `bin` and
   `models`, `~/Library/Logs/scand`) and the applications folder have no
   symbolic link anywhere on their paths, from `/` down, and the managed
   ones are yours and others may not write them; with `--home`, its
   applications folder must not be the real `/Applications` and its scand
   folder not the real one of your home (`--home /`, or `--home` naming
   your own home, is refused); you can write `/Applications` (the install
   never asks for administrator rights, and uses no other place: a menu bar
   item of an app anywhere else may never show, so an install that cannot
   write `/Applications` stops, saying so); an installed `Scand.app` is a
   real folder of yours that holds only what scand makes and is the very app
   scand installed: no link at `Contents`, `Contents/MacOS` or its main
   program, scand's identifier `com.rungie.scand` in its `Info.plist`, and
   the install record naming it with the same tree (anything else stops the
   install, and the app is neither replaced nor run: if it is yours, move it
   to the Trash first); `~/Library/Application Support/scand/bin/scand` is
   nothing, scand's link into the app, or the program the previous
   version's install record says it put there (a file or link of yours there
   stops the install); the built programs are
   executable files (the window's program and the icon must be there;
   without the name helper documents get the default name, without the
   menu bar helper scans show no menu bar item, and each is a warning) and
   each engine is named once; the signing identity (see **Signing** below);
   and launchd answers clearly whether the service is loaded (an answer it
   cannot give stops the install). A configuration that names the engine
   folder of an earlier version (`~/Library/Application Support/scand/engines`)
   in `engine_dir` is refused here, before the model step, saying to remove
   the key. If an earlier install was interrupted and left its staged copy
   of the app beside the installed one, that copy is removed now, but only
   if the journal that install kept (`.install-staging.json` in the scand
   folder) names that very folder and it carries scand's identifier;
   anything else at that name is kept and said (this also runs when there is
   nothing else to do, and never in a dry run);
2. finds the engines' models and verifies them, refers to them from
   `~/Library/Application Support/scand/models/` without copying them, and
   downloads those it finds nowhere if you agree (see **Models** below). This
   step runs every time. If it fails, if the configuration cannot be read as
   the daemon reads it (not UTF-8, not a JSON configuration, or a file or
   folder that others may write), or if a model that the configured readers
   load from scand's model folder (`engine:paddle`, `engine:ovis` without
   `#dir`) is still not there (a download declined, `--no-download`, or no
   terminal to ask on), the command stops with an error; the app, the
   configuration and the service are not changed (a model made ready stays);
3. checks the configuration as the installed service will load it (yours,
   or the one it would write), with the engine servers the app will have
   (copies, in a private temporary folder outside the home that this run
   makes under a name no other program can predict, and from which it later
   removes only the copies it made) standing in for the app's, and the
   models now in place. A configuration that names no `engine_dir` is
   checked with those: the installed service finds the engine servers beside
   itself in the app. One that does not load stops the
   install, saying why; this check comes before the "up to date" answer
   below, and a dry run makes it too, counting a model that its model step
   would provide (found and verified, rebuilt from the Hugging Face cache,
   or downloaded unless `--no-download`) as in place, since a dry run puts
   nothing there: it says it would refuse only for a model that would still
   be missing after the install;
4. makes the new app beside the installed one, in a new folder whose name
   no other program can predict (`/Applications/.Scand.app.new-<pid>-<random>`,
   made exclusively, so that nothing already there is ever taken for it, and
   recorded in the staging journal), with the engine servers given (an
   engine not given is taken from the installed app), signs it inside out and
   verifies it with `codesign --verify --strict --deep` (see **Signing**);
   then checks the configuration again with the staged engine servers, and
   that no `scand daemon` that the login job did not start (one you run by
   hand) holds a daemon lock in any spool folder a running daemon may use:
   the one the installed service runs with (recorded at the install), the
   configured one and the default one; with `--home` and `--no-start` too.
   If any of these fails, the staged app (only that very folder, and only
   its members) is removed, and the app, the configuration and the service
   are not changed;
5. waits until no scan is in progress (no job worker holds the worker lease
   in those spool folders; at most 600 s, saying so), then stops the running
   service, if any (`launchctl bootout`: the daemon finishes a scan that
   started meanwhile, within its shutdown wait), waits until launchd says it
   is gone, and waits for the lease again (a worker whose daemon's wait ran
   out finishes its scan on its own); then no daemon at all may hold a daemon
   lock there (one you started by hand meanwhile would run the programs about
   to be replaced). A scan still running after that wait is never cut off,
   and such a daemon is never run over: the app, the configuration and the
   command link are not replaced, the old app registers its login job again
   (which starts its service), and the install fails, saying so (stop that
   daemon, or wait for the scan, and run it again). The window of the old
   app, if open, is closed: only processes whose program is exactly that
   app's `Contents/MacOS/scand-app` are asked to quit (one that does not is a
   warning), never another program of that name;
6. proves the installed app again and puts the new app in its place in one
   step (`renamex_np` with `RENAME_SWAP`; the old app then has the staged
   name and is kept until the new one runs), so that macOS sees one app at
   that path throughout and keeps what it ties to the app's identifier, the
   Menu Bar permission and the item's position among them. It makes
   `~/Library/Application Support/scand/bin/scand` a symbolic link to the
   service in the app (scand's link or the previous version's program there
   is kept aside, under a name no other program can predict, until the end),
   and writes `~/Library/Application Support/scand/config.json` if there is
   none: the readers `engine:paddle` and `engine:ovis`, nothing else (the
   service finds the engine servers beside itself, and the scanner by its
   Bonjour announcement, so no address is needed: `scanner_address` stays
   optional). An existing configuration is never changed. The service keeps
   its file name, `scand`, which Apple Vision's compiled model is kept
   under;
7. registers the login job through the new app's own program
   (`scand-app --register-service`, without a window; not with `--no-start`
   or `--home`), which it runs only once the app is proven scand's, and
   which must answer within 20 seconds (the program ends itself after 15; a
   program that does not answer in time is killed and counts as a failure).
   launchd starts the service, and the install waits (at most 15 s) to see
   it running, with the same process a second later, under scand's label and
   running the program in the app just installed. Then it opens the app's
   window in the background (`open -g`); a window that cannot be opened is
   only a warning. If the registration fails or times out, the service does
   not start, or a step after the stop fails before that, the old app and
   command link are put back, a configuration it wrote is removed (only that
   very file, as made), a service it started is stopped again (only the job
   under scand's label that runs, or names, the program in the app it just
   installed; never one it merely finds loaded), a first install unregisters
   the job it registered, the new app is removed (only that very folder),
   and the old app, if its service was loaded, registers its login job
   again; the install fails, saying what happened (the models stay: they are
   the pinned ones either way). If the old app cannot be put back in place,
   it is not removed: the install says that nothing was put back and where
   the old app is kept, and no later run removes it. If macOS waits for your
   approval of the login item instead, the install keeps the new app and
   says what to turn on. Only then is the record of the install written
   (`.installed.json`, through a new private file renamed into place: what
   each member of the app was made from, the hash of the installed app's
   whole tree after signing, the signing identity, the command link and the
   spool folder the service runs with) and the old app and link removed,
   each only if it is still exactly what was proven before the swap (else
   it is kept and the install says where). A record that cannot be written
   is not rolled back: the new version stays (running, or in place with
   `--no-start`), and the install fails, saying so: without the record scand
   cannot prove the app is the one it installed, so the next install refuses
   to replace it and `scand uninstall` keeps it; move Scand to the Trash and
   install again;
8. prints what is installed, where the configuration and the log are, which
   notices and whether the menu bar item the configuration turns on, with the
   key that changes each (see **Notifications** and **The menu bar item**),
   and which macOS questions to expect. It asks nothing.

An update is the same command: `git pull && ./install.sh`. The old service
stops before its app is replaced (step 5), so an update never cuts off a
scan, and an install holds the command lock from start to end, which the
self-uninstall takes as an update under way: while it is held, a service
whose app went removes, unregisters and boots out nothing. The same holds
for a new copy of `Scand.app` dragged over the old one in Finder: the old
service sees another copy of Scand at its path, stops and removes nothing;
open the new copy once (or log out and in) to start the service again.

Upgrading from version 1.0.x, which installed separate programs and a
LaunchAgent of its own: run that version's `scand uninstall` first.

To go back to an earlier version, uninstall this one first (`scand
uninstall`; version 1.0.1 or earlier installs separate programs and a
LaunchAgent of its own), and make the configuration one it reads: version
1.0.1 or earlier refuses the value `"failures"` of `notify`, and the key
`progress` that this version's `--print-config` writes (it has neither: its
install refuses such a file as not usable). Remove `progress`, and remove
`notify` or set it to `true` or `false`. A configuration the install wrote
holds neither and needs no change.

When the app (its tree hashes as recorded, made from the same built files),
its signing identity, the command link and an existing configuration that
loads as the installed service will load it (step 3) are what was installed
last time, and the service runs, it says "scand is up to date: nothing
changed" (or, if the model step changed the models, that the app, the
configuration and the service were not changed): running it twice is
harmless, and a model folder verified again as it was keeps its record
untouched. A deleted configuration is written again, and a missing link is
made again. An app that changed since it was installed (its tree no longer
the recorded one) is not scand's to replace any more: the install refuses,
saying so, and leaves it as it is.

The first install on a Mac where you ran `scand daemon` by hand: stop that
daemon first (Ctrl-C in its terminal). A daemon of an earlier version holds
no daemon lock, so the install cannot see it, and both would watch the
scanner; a first install says so again at its end. The configuration, the
certificate pin and the spool already in `~/Library/Application
Support/scand/` stay as they are. Two things in an earlier configuration
matter: engine readers without `#dir` now load from scand's model folder,
which the install fills (from LM Studio's copy if it has the pinned files);
and a configuration that names `"engine_dir"` keeps using the engine servers
there, except the engine folder of an earlier version's install
(`~/Library/Application Support/scand/engines`), which is refused before
anything changes (before the model step too): remove the key, and the
installed service uses the engine servers in the app. A configuration with
no `engine_dir` needs no change.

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

`scand uninstall` takes the same command lock as the install (a second one
fails at once) and makes the same folder checks, then looks at the service's
locks in the same spool folders (the recorded, the configured and the default
one; a configuration it cannot read is said, and the other two are still
looked at): a `scand daemon` you started by hand that holds a daemon lock stops
it before anything is removed (stop that daemon first); otherwise it waits
until no scan is in progress, stops the service, waits for the lease again,
checks again that no daemon holds a daemon lock, closes the window (only
processes running exactly that app's main program), unregisters the login
job (through the app's own program, while the app is still there, and only
once the app is proven scand's: no link at `Contents`, `Contents/MacOS` or
the program, and scand's identifier), removes the app's members (only if it
is the very app scand installed: the install record names it with the same
tree; the removal works through folder handles, so a folder replaced by a
link meanwhile is never followed), the command link (only scand's link
into the app, or the previous version's program as its record has it), the
install record and what scand's records prove is its own in its model
folder (see **Models**), and keeps the configuration, the certificate pin,
the spool and the logs. An app that is not proven scand's, or changed since
it was installed (a file added, say), is kept whole, never run, and listed
with why; so is a file or link of yours at the command link's place.
`--purge` also removes
the configuration, the pin, the logs, the preferences of the app and of its
menu bar item (`defaults delete com.rungie.scand` and
`com.rungie.scand.progress`: the item's position among them; never with
`--home`), and the default spool folder with its lock files if it holds no
job and neither lock is held (a held lock file is never removed); a spool
that still holds jobs is always kept (their pages are not published yet).
What is kept is listed, with each of those spool folders that is there and
its jobs. It removes files only by their fixed names, in folders with no
symbolic link anywhere on their paths; a scan still running after the stop
leaves everything in place (run it again). Your documents, LM Studio's folders and the Hugging
Face cache are never touched. Both take `--dry-run`. `scand status` takes no
lock; it reads at most the log's last 64 KiB, never through a symbolic link,
and shows nothing of a file that is not a regular file; when launchd cannot
say whether the service is loaded, it says "unknown" and goes on.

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

What the login job does: launchd starts the app's `Contents/MacOS/scand`
(`BundleProgram`) as `scand daemon --log-file ~/Library/Logs/scand/scand.log`
at login (`RunAtLoad`) and when the app registers it, in your graphical
session only (`LimitLoadToSessionType` `Aqua`); the daemon expands the `~`
with its own `HOME` (launchd does not) and opens that file itself (see
**Logs**). System Settings, General, Login Items & Extensions lists it under
Scand. It starts it again after a crash or an error exit, at most once every
30 seconds (`KeepAlive` with `SuccessfulExit` false, `ThrottleInterval` 30);
after a clean stop (a `SIGTERM`, exit status 0) it stays stopped until the
app is opened or you log in again. `ProcessType` is `Interactive`: launchd's
default for an agent throttles CPU and disk, and the reading is work you
are waiting for. `ExitTimeOut` is 630 seconds, the longest shutdown wait
plus 30, so launchd does not kill a job that is still releasing the scanner,
whatever your shutdown wait (the property list is in the signed app, the
same for every account). The daemon survives sleep
and network changes: after three failed status polls it counts the scanner
as gone and polls again with waits growing to 30 seconds, so a scanner that
comes back is seen within 30 seconds; Bonjour looks at the Mac's network
addresses every 5 seconds and asks again for the scanner on a new one. A log
folder that is not owned by you or is writable by group or others, or a log
file that is a symbolic link, is refused (see **Logs**).

The service watches its own app (no polling: kernel file events on the
app's folder, its `scand` and its `Info.plist`). About a second after the
app is renamed, moved or deleted it asks the kernel where the app's folder
is now: still in place, or moved to another folder, it keeps running; in
your Trash (`~/.Trash`, or a disk's `.Trashes/<your uid>`; a folder that
merely has such a name elsewhere is "moved"), or gone for certain (its path
does not exist and the kernel has no path for the folder), it looks again
10 seconds later and, if it is still so, uninstalls itself as described at
the top of this section; another copy of Scand in its place (an update)
makes it stop and remove nothing; anything it cannot tell for certain does
nothing. It watches only as the service of `/Applications/Scand.app` that
the install record names or launchd runs as scand's job: a development
build run from `target/` (`cargo run`), a copy of the app elsewhere and a
`--home` install never watch.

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

The files take about 2 GB and other tools often have them, so the install
keeps one set on disk. Before it downloads anything it looks, in this order,
for a copy whose every file has the pinned size and SHA-256:

1. scand's model folder (an earlier install, or files you put there);
2. LM Studio's folder, `~/.lmstudio/models/<owner>/<repo>`;
3. LM Studio's older folder, `~/.cache/lm-studio/models/<owner>/<repo>`;
4. the Hugging Face cache, `models--<owner>--<repo>/snapshots/<revision>/`
   (the pinned revision first, then any other) in `$HF_HUB_CACHE`, else
   `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else
   `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`
   (searched as well when a variable names another cache). A cache inside
   scand's model folder is refused.

A copy with any other bytes (another revision, a damaged or partial file) is
not used, and the install says which file differs. llama.cpp's GGUF files
are another format and are not looked for.

A copy found elsewhere is not copied. On the same volume, each file in
scand's folder is an APFS clone of the found file: a file of its own whose
data blocks are the found file's, so the model takes no more space, and that
keeps working if LM Studio deletes its copy or the Hugging Face cache is
cleaned (the blocks are then scand's alone). `clonefile` never falls back to
copying bytes; that is what keeps a second gigabyte from appearing. As a
sanity check, the install also asks the file system where the first, middle
and last byte of the clone and of the source are on the disk
(`F_LOG2PHYS_EXT`) and keeps the clone only if those are the same valid
places; blocks in between are not looked at. On another volume (a copy on an
external disk), or where cloning is impossible, the entry is a symbolic link
to the found file: no extra space either, but it breaks when the disk is not
attached or the file moves. Each entry is hashed through the file the engine
will open (the clone itself, or the link's target), and its identity at that
moment (size, modification time, device and inode) is written in the
folder's record, `.scand-source.json`. The new entries are built in a
staging folder beside the old one and swapped in in one step, so an engine
never sees a half-made folder.

When an engine loads from scand's model folder, it opens each file once,
compares the identity of what it opened with the record and the pinned
revision, and then loads from those same open files. A file changed,
replaced or touched since the install (an LM Studio file that a link points
to and that was replaced, say), a record of another revision, or no record is
refused with the fix, `./install.sh`. This costs about 20 µs per model
(measured on the two pinned models: opening the files took 44 µs and 33 µs,
opening and checking them 62 µs and 50 µs); the full SHA-256 stays with the
install and `scand status --verify`. It guards against accidents and stale
files, not against a program that rewrites a file and restores its
modification time. A folder named in the reader (`engine:<name>#/path`) or
in `PADDLE_MODEL_DIR` / `OVIS_MODEL_DIR` is not checked.

The install changes only what is scand's in that folder: it replaces a
model's folder only if everything in it is a clone or link that its record
proves scand made (a pinned name, the recorded kind and identity) or the
record itself. A model folder that holds files put there by hand that do
not verify, a clone changed in place since the install (its identity is no
longer the recorded one, so it counts as yours), anything else scand did
not make, or that is a symbolic link, stops the install with an error that
names them; nothing in it is removed or replaced. Its staging folders get
names no other program can predict, made exclusively, so something already
at such a name is never used or removed.

A model found nowhere is downloaded from huggingface.co at the pinned
revision, and only by `scand install`: the daemon, its job worker and the
engines never fetch anything. The install first says how much and where, and
asks; `--yes` downloads without asking (for scripts), `--no-download` never
downloads, and without a terminal to ask on and without `--yes` nothing is
downloaded. The figure counts only what is not in the cache already: a blob
counts as there only once its size and SHA-256 are checked, and a partial
download of scand's counts with the bytes it holds. If the free space cannot
be found out, the install says so; each file's space is checked again before
it is fetched. A cache whose files are all there and verify, and whose
snapshot only lacks its links, is linked again without the network or a
question.

The files go into the Hugging Face cache in its own layout (`blobs/<id>`,
and `snapshots/<revision>/<file>` linking to them; no `refs/` entry, as
`huggingface_hub` does for a commit), so other tools reuse them, and scand's
folder then clones them like any found copy. scand never replaces a file in
the cache: a blob or snapshot entry that is there and is not the pinned file
is an error that names it, and only a snapshot link that points nowhere (or
a hub-made link to another blob) is replaced, in one step. Each file is
fetched with `/usr/bin/curl` (HTTPS only, also after redirects; no
`~/.curlrc`, token, cookie or `.netrc`) into `<id>.scand-partial`, scand's
own partial file (never another tool's), counted and hashed as it arrives,
and gets its final name only when its size and SHA-256 are the pinned ones,
so no tool ever reads an unverified file. Redirects may go to any HTTPS host
(there is no list of hosts): what arrives counts only if it has the pinned
SHA-256, so the trust is in the pin, not in the host. `curl` honours the
proxy variables of the environment (`https_proxy`, `HTTPS_PROXY`,
`ALL_PROXY`, `NO_PROXY`), with any credentials in them. Each transfer has a
time limit in proportion to its size (two minutes plus a second per 50 kB),
and Ctrl-C or `SIGTERM` during a transfer stops `curl` and keeps what was
downloaded. An interrupted download resumes where it stopped on the next run
(and is tried again at once, up to four failed transfers per file); a
resumed file that does not verify is fetched again from the start once
(asked first when that discards more than 16 MiB). A write that fails here
(a full disk) keeps the partial file. A revision that is gone, or a file that
is not the pinned one, is an error that names the repository and revision:
there is no mirror.

`scand status` shows each model: ready (as APFS clones, links, or files put
there by hand, and where from), missing, or broken (a missing file, a link
whose target is gone, a wrong size or revision, a file changed since the
install, as the engines check it), with the fix: run `./install.sh` again
(with `--home DIR` when `status` was given it), which finds the files again
or downloads them. `scand status --verify` also
hashes every file (measured: 0.4 s for both models, about 2.1 GB, with the
files in the file cache; the install hashes the same way). `scand doctor`
prints the same short report.

`scand uninstall` (with or without `--purge`), and the service when its app
is put in the Trash or deleted, remove from scand's model folder only what
its records prove scand made: a file of one of the model's pinned names that
the record lists as a clone (a regular file, never followed) or a link (a
symbolic link with the recorded target) with its identity (size,
modification time, device and inode), and that still has that identity;
its records; and, `scand uninstall` only, in a staging folder an earlier
install left (holding scand's marker) the marker, the record and what that
record proves. Each is looked at again just before it is removed, then
each folder that is then empty goes. An entry of a record written by an
earlier version (no identity), a pinned file put there or replaced by hand,
or anything else, is kept and listed (the service writes the list to its
log); the install, finding a pinned file replaced by hand that still
verifies, uses it and records it as yours, so it is kept too. The service
removes model files only once its job worker was seen to end. `scand
uninstall` refuses, before
removing anything at all, when scand's support folder or model folder is a
symbolic link or not a folder of yours (the install's folder check). LM
Studio's folders and the Hugging Face cache are never touched, so a model
scand downloaded stays in the Hugging Face cache, where other tools find it
(delete it there to free the space). An install and an uninstall exclude
each other as wholes: each holds the command lock
(`~/Library/Caches/scand/.scand-command.lock`, which stays) from its start
to its end, and a second one fails at once; the service's self-uninstall
takes it without waiting too: while another process holds it, it removes,
unregisters and boots out nothing; if the lock cannot be taken at all, the
same, saying so in its log; once it holds it, it keeps it while it looks at
the app one final time, removes its files, unregisters and boots out its
job, and until it exits. The
model lock beside it (`.scand-models.lock`, which stays too) comes after it:
the install holds it while it provides the models, the uninstall from its
start to its end. The service's own locks (the daemon's and the job worker's,
in the spool folders) are only looked at by install and uninstall, after
those two, never held, so no two locks are ever taken in the opposite order;
`scand status` takes none.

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
- **Notifications** (unless `notify` is `false`): a notice is posted with
  `osascript`, so it appears as coming from the Script Editor and may need
  allowing there. The text is fixed: by default a failure notice that holds
  nothing from the document; with `notify` `true`, what happened and the
  document's file name (never its words). See **Notifications**. The notices
  go through `osascript` even now that scand is an app, and the log line is
  always written.
- **Background item**: when Scand first registers its scanner monitor,
  macOS says that Scand can run in the background (System Settings,
  General, Login Items & Extensions, where it can be turned off). If macOS
  asks for approval there instead, Scand's window says so.
- **Menu bar**: see **The menu bar item** (System Settings, Menu Bar, Allow
  in the Menu Bar).

A program run by launchd as an agent is asked for Local Network itself
(programs run from Terminal inherit Terminal's grant, and launchd daemons
are exempt; Apple's TN3179). The job worker is the daemon's child, and macOS
counts the daemon as responsible for it, so it needs no grant of its own.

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
requirement (the identifier and the certificate), and the grants carry
over.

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
Measured on this Mac: 35 of 84 fresh compiles were damaged (DESIGN.md,
"Vision model self-check", has the numbers and the effects; a damaged model
lost up to 78 % of a page's words). The repair limits below assume that each
compile is damaged independently of the last; that is an assumption, not a
measurement: runs of 3 and of 7 damaged compiles in a row were seen under
heavy machine load, cause unknown.

So every program here that reads with Vision checks it first. The first
`TextRecognizer` in a process reads six built-in lines of text (each a few KB,
compiled into the binary) and compares the readings with the known text,
exactly; a sound model reads all six right, and every damaged compile seen in
the measurements read at least three of them wrong. The check runs once per
process, costs about half a second when the model is already compiled (plus
the compile the first time a name is used: 30 to 120 s on a machine not busy
with other work, an estimate), and never looks at
Apple's cache
file format to decide.

When the check fails, `scand process`, `scand scan`, `scand daemon`, `corpus
triage` and `panel collect` repair it: they remove that program's own model
cache directory and start themselves again (the same arguments), which
compiles a fresh model; at most 14 removals and 28 restarts in a row, so
that a refusal by bad luck alone is rarer than 1 in 10,000 fresh installs.
Each repair first prints that it is attempting the removal (the lock may
not be had, and then nothing is removed) and how long it may take: a compile
takes 30 to 120 s on a machine not busy with other work (an estimate, longer
under load) and most installs need one or two; if every compile left came
out damaged, the wait before a refusal would be about 35 minutes. A check
that does not finish within 300 s (*hung*) is never repaired: Vision may
still be using the cache, so it is not removed; the command stops with exit
status 7 and a message that the model "could not be checked", which says
to remove the cache by hand while no copy of the program runs. Nothing
else is deleted: only
`~/Library/Caches/<this program's name>/com.apple.e5rt.e5bundlecache`, reached
from the home folder without following symbolic links and without crossing
into another file system, after a lock (`.scand-vision-check.lock` in the same
folder) shows that no other process of the same name is using the model. If
the model is still damaged after that, the command stops with exit status 7
and a message that starts "Apple Vision's compiled text model for this
program is damaged"; `--allow-damaged-vision` reads with it anyway and prints
a `WARNING:` line (the PDF is written as usual, without a mark). A check that
cannot run at all (Vision fails every request, as inside the Claude command
sandbox, or the lock stays taken by another process for over 330 s) is
refused the same way, with a message that says the model "could not be
checked": nothing is read with a model that was not checked.

`scand doctor` runs the check for the `scand` executable and prints the
executable, its model cache, each line's reading and the verdict, a hint from
the cache files (Apple's undocumented format: only a hint), and what a repair
would remove. It also lists any directory that a removal renamed and could
not finish removing (`com.apple.e5rt.e5bundlecache.scand-removing-…`): those
are never removed automatically; delete them by hand. Exit status: 0 sound,
7 damaged, 1 not checked (Vision cannot run here, such as inside the Claude
command sandbox, the lock could not be taken, or the check hung), 2 usage
error. `scand doctor --repair` does the repair when the model is damaged,
then prints the check of the fresh model; after a hung check it removes
nothing.

The cache belongs to the executable's name, so a copy or a symbolic link under
another name has its own model: check the name you run.

## Synthetic OCR test set: `tools/synth`

`tools/synth` is a separate Rust crate (its own `Cargo.toml` and `target/`; the
`scand` crate does not depend on it). It renders clean test pages with exact
ground-truth text and degrades each one with seeded, individually applied
stages that model scanner, paper, ink, marking and encoding defects. The same
seed gives byte-identical output. There are two page families:

- **stress**: 19 synthetic pages (ids such as `page_table`, `receipt_narrow`,
  `skew_pos`), each built to stress one OCR weakness (tiny type, grey text,
  dense tables, masked numbers, skew).
- **realistic**: 27 invented US and Canadian household and small-business
  documents on 36 pages (ids start with `rd_`), laid out like the real thing
  (see below).

```sh
cd tools/synth
cargo build --release
./target/release/synth pages       # clean pages -> out/clean (needs zsh and ImageMagick `magick`)
./target/release/synth generate    # variants -> out/ (stress: 2349, about 1.3 GB, about 30 s on 6 cores)
./target/release/synth generate --set everyday   # the 362-image everyday subset -> out-everyday/ (see below)
./target/release/synth stages      # every stage with its parameter range per severity
./target/release/synth docs        # the realistic documents, their pages and trap twins
```

`--family stress|realistic|all` (default `all`) on `pages` and `generate`
picks pages by id. To keep the realistic family apart from the stress output,
point both commands at their own directories:

```sh
./target/release/synth pages    --family realistic --clean out-realistic/clean
./target/release/synth generate --family realistic --clean out-realistic/clean --out out-realistic
```

The realistic family is 47 clean pages (36 base pages plus 11 trap pages) and
5797 variants, about 3.8 GB. Show-through, which blends one page into another,
only uses pages of the same family, so adding the realistic pages to a clean
directory leaves every stress variant byte-identical.

`out/`, `out-realistic/` and `out-everyday/` are git-ignored; nothing they contain is committed.
`synth generate` takes `--pages`, `--stages`, `--severities mild,typical,harsh`,
`--families clean,single,mix,orientation` (default all four), `--seed` and `--jobs`.

Stress pages come from `pages/render.zsh`; realistic pages come from the
document generators in `src/docs/` (the same ImageMagick `magick`, one batched
call to measure every text item and one to draw the page, so layout needs no
font metrics tables). Each page has `<page>.png`, `<page>.txt` (one truth line
per text line), `<page>.boxes.tsv` (one pixel box per truth line) and, for
realistic pages, `<page>.meta.json`. `synth check-pages` reports ink that lies
outside the boxes. On stress pages that ink is ruled lines and frames. On
realistic pages it is also form grids, thermal-receipt shading and barcodes
(Code 39 bars are drawn but are not truth; the printed scanline digits are).

### Realistic documents

`synth docs` lists them (`--json` for tools). All names, numbers and
addresses are invented: SSNs start 9xx, phone numbers are `555-01xx`, cities
and ZIP codes are real and the streets are not, and the bank routing number
has a Federal Reserve prefix that is not assigned. Real institutions appear only where the
document needs one (IRS, CRA, a state DMV, the IRS form numbers). There are no
logos or seals.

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
`<page>__mix<N>-<recipe>`. Files are `out/variants/<page>/<id>.{jpg,json}`;
`out/index.json` lists them all. The turned-page
variants described next are a fourth family, `orientation`, on top of these 118.

Every variant image is a JPEG (colour 4:2:0, or gray), because the Epson
scanner delivers JPEG and `scand` takes nothing else: `scand process` refuses a
file that does not end in a JPEG end-of-image marker, embeds the scanner's JPEG
in the PDF as it is and turns a page by rewriting its EXIF orientation tag, so
a PNG page would need a second image path through the PDF writer, the turn and
the spool. The `colour_mode` stage in `bw` mode (typical and harsh) therefore
thresholds the page to pure black and white and codes that as a gray JPEG at
the variant's quality (manifest format `jpeg-gray-bilevel`), as a scanner that
returns JPEG for a bilevel page does. The decoded pixels are near, not exactly,
0 and 255: the ringing of the coding is part of what a reader meets.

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
everyday` restricts the run to the everyday variants (below).

Stages run in a fixed physical order (ink, marks, paper, geometry, sensor,
encoding) whatever order a recipe lists them in. Run `cargo test`,
`cargo clippy --all-targets -- -D warnings` and `cargo fmt --check` inside
`tools/synth` to check the crate.

### Turned pages (family `orientation`)

Pages come out of a feeder turned, and one block of text on an otherwise
upright page can be turned too. The `orientation` family covers three cases.
It has no severity (`"severity": null` in the manifest and in its stage), it is
a separate family that no mix or single-defect variant draws from, and it
changes no other variant's id, seed or file. Turns and
mirrors are exact pixel permutations (no resampling), so the pixels are the
upright page's and the line boxes follow by arithmetic. Truth text and line
order do not change.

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
whose box holds no foreign ink at all (ruled lines and frames would be left
cut), then relaxes one condition at a time. A page with no candidate has no
`mixed` variants: of the 66 pages, `page_ids` and `skew_neg` have none, so 64
pages carry 2 each. The `block` tag in `tools/synth/everyday/pages.tsv` marks
the pages that have one; `synth everyday --clean DIR` checks the tags against
the page pixels, and `generate` stops if a `mixed` variant is planned for a
page without a candidate.

The EXIF variants exist only on `page_dense`, `page_table` (stress) and
`rd_grocery`, `rd_w2` (realistic): a dense text page, a table, a thermal receipt
and a tax form, none a trap twin, no two of one document. Eight variants on every
page would be 528; four pages keep the family at 32. The stored pixels are
the upright page, mirrored left to right for tags 2, 4, 5 and 7, then turned
clockwise by 0 (tags 1, 2), 180 (3, 4), 270 (5, 6) or 90 (7, 8), so that the
viewer's transform in the Exif 2.3 table undoes it; tag 1 stores the upright
page. A test recomputes the table from the specification. `exiftool
-Orientation -n` reads each tag back, and macOS ImageIO shows variants 2 to 8
as variant 1 (the differences are JPEG noise only). The segment is a single
IFD0 entry, `Orientation`, placed right after the JFIF APP0 segment.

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

`synth score` scores orientation variants like any other: the reading must
still be the upright truth, so a reader that does not turn pages back shows up
as a high error in the `turn_*` and `rotate_block` rows. They get their own
stage rows in the per-stage totals.

### Everyday subset

The full set is 66 pages x 118 defect variants plus the 358 orientation
variants (66 x 3 turns, 64 x 2 mixed, 4 x 8 EXIF), 8,146 images: hours of OCR. For
routine accuracy checks use the **everyday subset**, 362 of those images, and
keep the full set as the infrequent checkpoint. It is a selection, not a new
generation: an everyday variant has the same id, seed and pixels as the same
variant in the full set (a test compares the files byte for byte).

```sh
./target/release/synth pages --family realistic --clean out-everyday/clean   # clean pages for the subset:
./target/release/synth pages --family stress    --clean out-everyday/clean   # all 66 in one directory
./target/release/synth generate --set everyday     # -> out-everyday/ (362 images, 211 MB, about 5 s on 6 cores)
./target/release/synth plan --set everyday         # page, variant id, type, family and why each is there
./target/release/synth score --set out-everyday --readings DIR
./target/release/synth score --set out --readings DIR --subset everyday   # the same, from a full set directory
./target/release/synth everyday                    # size, per-page counts, family split; checks the table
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
carry 86 entries, each on a different type, so 86 types pair a stress page with a
realistic one (a type with the default two copies never has two stress pages);
the 11 trap-twin pages carry 48 (their even share is 46.7), and a base page and
its twin never carry the same type.

Which page carries which type is stored in `tools/synth/everyday/table.tsv`,
the source of truth; the files beside it are the data the rules read:

- `pages.tsv`: every page, its document and suitability tags: `small_print`
  (small type or dense digits), `listing` (statement, ledger or table layout),
  `receipt` (thermal receipt), `block` (the page has a place to turn a block
  of lines in place; 64 pages), `exif` (the 4 EXIF pages). A new page needs a row.
- `stages.tsv`: per stage (all three severities), `mix:<recipe>` or orientation
  type (`turn90`, `mixed270`, `exif5`: one type each), the tags it
  `needs` (every copy: `thermal_fade` and the `thermal_receipt` mix need
  `receipt`, `dot_matrix` and the `dot_matrix_listing` mix need `listing`,
  `mixed90` and `mixed270` need `block`, `exif1` to `exif8` need `exif`),
  `wants` (at least one copy: `resample_dpi`, `jpeg_quality`, `defocus`,
  `broken_strokes`, `colour_mode`, `ink_bleed`, `motion_blur`, `salt_pepper`
  want `small_print`) or `avoids` (`punch_holes`, `staples` and the
  `stapled_bundle` and `annotated` mixes avoid `receipt`). An optional fifth
  column, `pinned`, marks a type that fits only a few pages (the EXIF types):
  its entries are spread evenly over the pages that can take them, one stress
  and one realistic page each where possible, and stay out of the per-page
  balance.
- `emphasis.txt`: `variant type<TAB>copies` (`dot_matrix-harsh	4`,
  `mix6-stapled_bundle	4`), 2 to 6 copies on different documents. A type that is
  not listed has 2, and no type can have fewer, so the subset's coverage rule
  holds whatever the file says. It lists 26 types from the degraded-set
  measurement of five readers (Vision, `engine:ovis` default and opt-in,
  `engine:paddle` default and opt-in) on the 19 stress pages: 4 copies for the 10
  types that at least 4 of the 5 readers do meaningfully worse on than on the
  clean pages (`dot_matrix` typical and harsh, `halftone_bg` typical and harsh,
  `show_through` at all three severities, `ink_bleed` harsh, `broken_strokes`
  harsh, the `stapled_bundle` mix), 3 copies for the 16 that 2 or 3 do
  (`colour_mode`, `rubber_stamp`, `motion_blur` and `resample_dpi` harsh, the
  `office_adf`, `annotated`, `dot_matrix_listing` and both random mixes, and
  others). "Meaningfully worse" means that the reader's bag-error or
  digit-failure excess over its own clean baseline, page by page, is more than
  its median plus 3 sigma over the 108 single-defect cells (sigma = 1.4826 x MAD,
  floored at 0.15 points and 2.2 per 1000); the thresholds are in the file's
  header. The 78 single-defect cells with no such reader stay at 2. Rerun the
  measurement when a reader or a stage changes, edit the file, then run
  `synth everyday --update`.

`synth everyday --update` rewrites the table from the current data. Entries
that are still valid are kept; only what is missing is filled (least-loaded
suitable pages first, most constrained types first, ties by a seeded hash) and
only what the per-page balance needs is moved, along the shortest chain of valid
moves. It is a pure function of the data, the previous table and the seed in
the table header, so the same inputs always give the same table. Stability:
adding one page moves 4 existing entries (the new page's even share, 280 / 67),
removing one moves none or one entry besides the removed page's own; the tests
check both. `generate`, `plan` and `score --subset` refuse a table that does not
fit the current pages and rules and say to run `--update`. `--everyday DIR`
points all of these at another data directory.

### Duplex sheets (`synth duplex`)

```sh
./target/release/synth duplex [--clean out/clean] [--out out-duplex] [--seed N]
```

Renders 228 duplex sheets from 76 cases at three bleed strengths (0.10,
0.18 and 0.28): 8 with print on both sides, 5 with a blank back, 2 with a
back of light grey text, 3 with a faded back, and 58 with a blank back
carrying one faint mark of its own, 8, 15, 25 or 40 grey levels below the
paper where its ink is full. The marks: 20 framed stamped words (about 4 mm
high) anywhere well inside the page (the 5 blank-back fronts at each
contrast); stamps placed over the other side's print (at least 40 % of
their ink within 3 px of it seen from behind; 2 fronts at each contrast, 8
cases) and on bare paper (none of it within 12 px; 3 fronts at each
contrast, 12 cases); and non-text marks (3 or 4 curved pen strokes about
0.4 mm wide) at 15, 25 and 40 grey levels, over print and on bare paper (3
fronts each, 18 cases). A sheet's seed is its place in the case list, so new cases
go at the end and the earlier sheets' images stay as they are. Each side is
its own page times the other side seen from behind: mirrored left to right,
shifted by the sheet's registration offset (the same offset seen from both
faces), blurred by the paper and darkened by the strength. Then paper
tint, fibre texture, sensor noise and JPEG coding. Per sheet it writes
`<case>__front.jpg` and `<case>__back.jpg`, each with `<image>.truth.json`
(page, partner, strength, offset, faded, truth lines and line boxes, and on
a marked back the mark: its kind, `stamp` or `strokes`, the stamped word,
its contrast and box, where it was asked to lie, the share of its ink
within 3 px of the other side's print and whether it is on bare paper) and
`<image>.ink.png` (per pixel 0 where the side's own print or mark is, 128
where only the other side's print or mark is, as it lies behind the paper,
255 elsewhere), and one `pairs.txt` with `front back` per line. `scand`'s
`examples/bleed_eval.rs` reads them and clears each sheet as a run does
(`--truth` labels each Vision word real, mixed, bleed-through or noise from
the ink labels and reports what was removed of each; the sides the blank
check would drop with `ocr` and with `show-through` (with its own-mark
guard, and without it), per bleed
strength for blank backs and printed sides and per mark kind, place and
contrast for marked backs, with every marked back `show-through` still drops
and what let it go; what the paint leaves of the marks; the
time the guard takes; the wall and CPU time of Vision's reads; and the
own-print pixels the paint covered). A missing or malformed truth record
ends the run with an error:

```sh
cd out-duplex && xargs ../../../target/release/examples/bleed_eval --truth < pairs.txt
```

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

`../../private/` is git-ignored. The run lists PDFs from Spotlight plus a walk
of Desktop, Documents, Downloads and `Library/CloudStorage` (leaving out the
excluded folders, `target/`, `node_modules/`, `.app` bundles, `~/Library` apart
from `CloudStorage`, and the Trash), skips cloud placeholders without opening
them (`SF_DATALESS`, so nothing is downloaded), and analyses up to 6 files at
once, at most 200 pages per file, with a per-file time limit. It writes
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
./target/release/corpus triage --dir ../../private/corpus      # Vision; needs read access to $HOME
./target/release/corpus sample --dir ../../private/corpus [--rules kinds.rules] [--target-pages 400] [--seed 1] [--hw-per-grade 6]
./target/release/corpus gallery --dir ../../private/corpus     # open private/corpus/gallery/index.html
./target/release/corpus apply-selection --dir ../../private/corpus ../../private/corpus/selection.json
```

`triage` takes one copy of each scan document in `scans.tsv` (files in
development checkouts are left out unless `--include-repos`), renders its scan
pages at 150 dpi with CoreGraphics (all of them up to 40; past that the first 6,
the last 6 and every k-th page between, at most 40 in all), reads them with
Vision on up to 6 threads, and keeps each page's lines, word boxes, dark-pixel
share, a coarse ink grid and its horizontal rules in `triage/cache/`, one JSON
file per document keyed by the file's SHA-256. A second run reads only pages
the cache lacks. `triage/index.tsv` maps paths to hashes and status;
`triage/summary.txt` counts pages and failures. `sample` computes per-page
features from the cache (word and line counts, digit share, amounts,
percentages, dates, numbers aligned in columns, title-size type, text coverage,
blank pages, signature cues: signing phrases, short rules and ink with no text
near it, text angle), gives pages the roles `cover`, `first_text`, `signature`,
`numbers`, `toc`, `blank` or `other`, and gives each document a kind (trust,
will or estate, contract, corporate deal, deed, court paper, tax form, tax
notice, bank, brokerage or card statement, bill, insurance, medical, receipt,
invoice, payroll, ID or certificate, letter, mail or flyer, handwritten note,
photo or graphic, other form, or `unknown`) from the weighted keyword groups
and statistics conditions in `tools/corpus/kinds.rules`, a data file built into
the program that `--rules` replaces. A `param NAME N` line there names a
threshold that a `stat` condition uses as `$NAME`. It then proposes documents
stratified by kind and
capture source (phone, scanner, Mac or other; dpi group; colour mode): every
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
re-rendered pixels and Vision's cached lines (Vision is not run again; a cache
written earlier is completed by a pass that renders the pages only). `sample`
turns that evidence into one score per grade for each page: `handwritten_page`
(most of the ink is handwriting), `filled_form` (handwriting on the field
rules, in the drawn boxes and beside the labels of a printed form) and
`annotated` (a little handwriting on an otherwise printed page); a page has the
grade whose score is 0.5 or more, in that order, else `none`. A bare signature
keeps the `signature` role and grades `none`. The evidence is ink that is not
print and not a picture: long runs of ink (rules, box edges, bar-code bars)
are removed so a stroke over a form line stands alone; photo and dense graphic
blocks are masked; what is left is split into pieces, and a piece counts when
it is long, thin, curved and winding (a pen's path). Pieces are grouped into
clusters, a cluster counts as handwriting when it has such a piece, when its
marks sit off a common baseline, or when it is blue pen on a colour scan, and
lines that Vision did read count when their marks sit off a baseline in at
least 3 lines and half of the page's lines (print shows an oddity on 5 to 30
per cent of its lines). A page that is largely picture has its scores cut. The
thresholds are named constants in `src/handwriting.rs`. They were tuned on
drawn synthetic strokes only (smooth scribbles and cursive-like curves, in
black and blue, in margins, over field lines and filling a page), checked
against printed pages, photo-like texture, a logo, a bar code, table rules, a
stamp and a signature, none of which grade as handwriting. No real handwriting
was seen while building it, so the grades are candidates for review, not
labels: expect misses for neat print-like handwriting on a regular baseline,
and false hits for diagrams, circular stamps and large logo swooshes. The
`handwritten_note` kind now needs stroke evidence on the pages (`hw_share`),
not just few recognised words, and `photo_or_graphic` takes documents whose
pages are mostly picture (`graphic_share`).

The handwriting stratum adds to the proposal, never removes: for each grade it
makes sure at least `--hw-per-grade` documents (default 6) have a proposed
page of that grade where the triaged pages have that many, by picking the best
scoring pages (up to 2) of documents already proposed first, then adding
documents, preferring kinds the grade has not reached, then the highest score.
`--hw-candidates` (default 12) sets how many more documents per grade are
listed for the gallery. `sample_summary.txt` counts pages and documents per
grade and score band and what the stratum added.

`gallery` writes `gallery/index.html` with
JPEG thumbnails in `gallery/img/`: a "Handwriting candidates" group at the top
with the pages graded as handwriting, best score first (confirm a page, change
its grade or mark it not handwriting with the control under it; "add document"
for a document not yet proposed), then documents grouped by kind with their
proposed pages pre-ticked, a grade badge and grade control on every page tile,
the other pages read in a collapsed strip, a per-document kind correction, drop
and note, a per-kind "need more of these", filters by kind, source, role and
handwriting grade, running counts per kind and per grade, a list of candidates
for kinds with fewer than 3 documents selected, keys `j`/`k` (document), `h`/`l`
(page), `x` (toggle page), `d` (drop) and `1`/`2`/`3`/`0` (grade of the page:
handwritten, form, annotated, none; `=` confirms the proposed grade, `u` clears
the correction), an "Export selection" button that downloads `selection.json`
and an "Import selection" button that loads one back. The review state is kept
in the browser's local storage under a key stored in `sample.json`, so
regenerating the gallery keeps a review in progress: document ids (the first 16
hex digits of the file's SHA-256), page numbers and the key stay valid, every
page proposed before stays proposed, and pages the stratum newly proposes are
ticked. Before it writes, `gallery` copies an existing `index.html` once to
`index.prev.html`. Zoom pictures of gray and bilevel scans are rendered in
gray; a `gallery/img/.zoom-rev` marker makes a change of that recipe render
the zoom pictures again under the same names. The page loads nothing from the
network.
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
pages, so agreement is the measure.

```sh
cd tools/panel && cargo build --release && cd ../..
mkdir -p tools/panel/target/engines     # links to the two engine servers
ln -sf "$PWD/engine/paddle/target/release/paddle-serve" tools/panel/target/engines/
ln -sf "$PWD/engine/ovis/target/release/ovis-serve" tools/panel/target/engines/
tools/panel/target/release/panel pilot                     # writes private/corpus/panel/pilot.txt
tools/panel/target/release/panel collect --pages private/corpus/panel/pilot.txt --readers local
tools/panel/target/release/panel collect --pages private/corpus/panel/pilot.txt --readers hosted
tools/panel/target/release/panel collect                  # all pages, all nine readers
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
Apple Vision (in `collect`, `orient`) and headless Chrome (in the browser
test) do not run inside Claude Code's command sandbox.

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
unreadable word, `<hw>`…`</hw>` around handwriting, no commentary. Nothing
else goes with the image: no file name, page id, kind or user detail. The CLI
offers no temperature setting, and the proxy drops it for OpenAI models, so
`--effort low` is the most deterministic setting available. The child process
gets no nested-session variables and has non-essential traffic, telemetry,
error reporting and auto-update turned off.

Image preparation for the hosted readers (`src/tiles.rs`). The CLI shrinks an
image to 2000 px on its long side before sending it (measured), and Claude's
high-resolution limit is 4784 visual tokens of 28 x 28 px; OpenAI's limit
(30,000 patches of 32 px) never binds below that. So each image is at most
2000 px on a side and 4784 patches, at most 300 dpi of the page and at most
3.5 MiB of PNG. A page that does not fit at full width is cut into horizontal
bands (as few as fit, at most 16): a cut goes in the middle of a blank gap of
at least 0.06 inch near the even split when there is one (a clean seam),
otherwise at the row with least ink, with 0.2 inch of overlap on each side (an
overlapped seam). The band readings are joined top to bottom; at an overlapped
seam the last 8 lines so far and the first 8 of the next band are matched in
order (lines at least 85% alike by character distance), and each repeated
line is kept once. A US letter page at 300 dpi becomes two bands of about
235 dpi. The run log records each page's preparation. Every PNG sent to a
hosted reader, and every upright copy, holds only the `IHDR`, `PLTE`/`tRNS`
(when present), `IDAT` and `IEND` chunks: the encoder's `eXIf` and colour
chunks (`sRGB`, `iCCP`, `gAMA`, `cHRM`, `pHYs`) are dropped, and readers take
the pixels as sRGB.

Storage, under `private/corpus/panel/` (git-ignored, folders `0700`, files
`0600`). Every file is written to a new temporary file with a random name,
created exclusively and owner-only, then renamed over the old one; a symbolic
link in its place is replaced, not followed, and the run log is not opened
through a link.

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
the reading after scand's reading cleaner (`scand::reader::sanitise`, which
also removes Markdown and HTML table markup), with the `<hw>` markers removed,
split on whitespace, case kept. It gives pairwise agreement (multiset overlap,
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
the text. The method is in the module docs of `src/consensus.rs` and
`src/reference.rs`; in short:

- Inputs: the latest usable reading of each reader. For a turned page, a
  reader's reading of the upright copy is used when its run record holds the
  copy's SHA-256 (a record written before fingerprints were kept: when it is
  not older than the copy) and it can be tokenised; otherwise its reading of
  the page as scanned. A reading recorded against another image is not used.
- Tokens: as in `report`, except that `<hw>` and `</hw>` become a handwriting
  mark on the tokens between them and a token holding `[?]` votes
  "unreadable"; tokens are compared in Unicode NFC; case, punctuation and
  digits are exact; and fill runs (scand's fill characters,
  `scand::correct::fill`: three or more dots, leaders, underscores, dashes,
  `=`, `~` or box-drawing characters, single spaces allowed between them;
  never bullets `•` `●` `∙`, which mask digits) are
  split out of the words within a line, so `Contents.........1` is the tokens
  `Contents`, `.........` and `1`, and `. . . .` is one token. Apple Vision's
  words are split the same way, each token keeping its word's box. A reading
  with no token (`<hw></hw>` alone, say) is not a voter.
- Backbone and passes: per page, the usable hosted reading with the highest
  mean pairwise agreement with the others. Every reading is placed on it; a
  second pass places every reading, the backbone's included, on the pass-one
  consensus; a word that pass one found contested between "a word" and
  "nothing" stays contested in pass two.
- Aligning: scand's word aligner, with an exact-equality fast path; a page too
  large for one table is cut at words found exactly once in both readings and
  aligned in segments (at most 2 × 10⁹ character pairs per page and reader). A
  page whose readers cannot be placed is reported as unaligned and gets no
  files; no vote is cast on a made-up pairing.
- Rows: Apple Vision lists a page block by block, and scand's layout step
  makes a table whose columns stand apart into one block per column, read
  down each column; PaddleOCR-VL reads one crop per such block. Blocks whose
  lines share rows (overlapping vertically by half the smaller height) form a
  band. A band's skew is the median slope between lines of two blocks that
  share a row with each other and with no other line of each other's block
  (at most 0.1); after correcting for it, each line must share a row with
  lines of one row only, lines side by side may overlap by at most a quarter
  of the narrower, and their heights may differ by at most twice; otherwise
  the band is rejected and stays as it is. Each junction (two lines side by
  side on one row) is decided on its own: it is joined only when the
  baselines agree (within half the smaller height) and readers of two or
  more distinct families among OvisOCR2, Claude and OpenAI have the words on
  either side next to each other on one line; unconfirmed junctions stay
  (`src/rows.rs`). Two columns of prose share rows too, but nobody reads
  across them, so they stay as blocks. PaddleOCR-VL's stored reading has no
  boxes: a line gets the box of the Vision line it matches best by content,
  only when that match is unique, scores at least 0.5 and beats the next by
  0.1; otherwise PaddleOCR-VL stays in block order. Leave-one-out runs
  recompute this evidence without the held-out reader, and with Vision held
  out PaddleOCR-VL is used as stored.
- Order: a reading is placed in its own order and with its lines re-ordered;
  the placement that matches more backbone words holding a letter wins, then
  the one that matches more words. A line moves only on evidence: an *exact
  line* (three or more tokens, no `[?]`, not rebuilt from rows, whose text
  occurs exactly once in the reading and exactly once in the backbone), which
  is then pinned to that backbone line in the alignment itself; a word of two
  or more letters found exactly once in the reading and once in the
  backbone; for Apple Vision, its line boxes (a line goes next to a placed
  line of the same row). Values never place a line. In pass two a backbone
  word that only the reader itself supports is not its evidence, so a
  reader's own promoted text never places its own lines. A line without
  evidence that sits out of the reader's own order, or outside the stretch
  between the placed lines around it (repeated labels, repeated values, a
  repeated line), is ambiguous, and so is a line rebuilt from rows without a
  letter anchor of its own. Ambiguous votes are left out of the families,
  the weighted tally and the share (unless every vote in the column is
  ambiguous), so they can neither win nor settle a column; where they differ
  from the winner the column is disputed. Crop location and `score` place
  readings the same way.
- Content and order: a vote from a line moved away from its reader's own
  order, or from a line rebuilt from rows, supports the line's content, not
  its place: such a token is flagged `order_uncertain` unless two or more
  character families read the winner in their own, unrebuilt order of lines.
  The reference's lines follow the backbone's order. A settled token claims
  its text and the words of its line; with `order_uncertain` it does not
  claim where that line falls among the others. Two rows of three or more
  tokens that readers give in opposite orders are both settled, flagged;
  shorter rows, and rows that match the backbone's only in part, are not
  paired by content. Each token records whether its winning support includes
  a vote from an exact line (`exact_support`) or from a rebuilt row
  (`rebuilt_support`).
- Joins: a merge or split of the same characters (`10,507` / `10, 507`) and a
  word hyphenated at the end of a line of the reading that has the hyphen only
  say which columns correspond. Each vote keeps its own text (`10, 507`;
  `infor-mation`), so a boundary difference is a disagreement; where the
  readers agree on the characters and differ only in token boundaries the
  token is `boundary`. A hyphen inside a line is no join.
- Omissions: a reader's "nothing" is a vote, except on whole lines inside a
  run of its "nothing" votes that readers of two or more other presence
  families have, at least two lines and six words in all: those lines (and
  only those) are its omission and are set aside.
- Weights: an unweighted run measures each reader's agreement with the other
  voters where those are unanimous (four or more, of two or more families),
  per token kind (digits, word, punctuation), as log-odds (prior 90 % worth ten
  observations, weight 0.05 to 6). Weights are cross-fitted: pages are split
  into five folds by document, and a page is judged with weights measured on
  the other four folds only.
- Families: Apple Vision, PaddleOCR-VL, OvisOCR2, Claude (three readers),
  OpenAI (three readers). For characters each is a family; for presence (is a
  word there at all) PaddleOCR-VL counts as Apple Vision, because it reads
  only the crops of Vision's layout blocks, and its "nothing" where Vision has
  nothing is not a vote. A family's weight in a column is capped at the other
  families' total, so no family alone reaches the thresholds below.
- Classes: `settled` (a text winner; two or more character families for it,
  none against; two or more presence families with a word, none with
  "nothing"; at least 2/3 of the capped weight; no `[?]`; no ambiguous vote;
  no contested presence carried from pass one); `probable` (two or more
  families for, at most one against, for characters and for presence; more
  than half the weight; at most one `[?]`); `count` (the winner and another
  text differ only in how often a character repeats, `scand::correct::count`,
  for digits or punctuation, or for a word when the other text has readers of
  two families); `boundary` (see Joins); `disputed` (every other text or
  `[?]` winner, and "nothing" winning against two or more readers' words);
  `single` ("nothing" winning against one reader's word); `filler` (every
  text read in the column is a fill run, alone or split out of a word: a
  form's blank `______`, a leader `........` or `. . . .`, a rule, an
  ellipsis; never a star or bullet mask like `***-**-1234` or `••••1234`,
  `#`, `x`/`X`, digits or letters). Filler stays in the text but is never truth, never a count
  difference, never reviewed or audited, and `score` ignores it. Two texts
  that differ only in a fill run's length never differ in count. A column is digits
  when any candidate holds a digit (full-width digits included); each token
  also records the kind of its winner. Settled and probable are the
  reference's truth; count, boundary and disputed go to the user; single ones
  are sampled for the user. Each token that is not settled records why
  (`why`, a bit set: count variant, fewer than two character families for,
  a family against, fewer than two presence families, a presence family
  with "nothing", share below 2/3, a `[?]`, an ambiguous vote, a carried
  presence conflict, a "nothing" winner).
- Rules: every rule above that keeps tokens from settling can be switched off
  in code to measure it; `consensus --explain` prints the blocking reasons per
  class and kind and reruns the whole cross-fitted consensus with each rule
  off, one at a time and cumulatively, writing nothing. The reference is
  always built with every rule on.

Outputs under `reference/` (owner-only), written to a staging folder and
swapped in whole (pages no longer built leave no files behind):
`<page_id>.txt` (the reference text, backbone line order),
`<page_id>.tokens.jsonl` (per token: text, winner, class, kind, the winner's
kind, `order_uncertain`, `exact_support`, `rebuilt_support`, the review
bucket fixed at build time (`bucket`, `null` for none) and the winner's
candidate key (`win_key`), the blocking reasons, presence flag,
the candidates with their readers, omitted, joined, ambiguous and missing
readers, handwriting marks, its location on the page (below), and an
occurrence signature: a hash of the page, the sorted candidates, the four
reference words before and after, and the precise box, with its ordinal and
count on the page), `summary.tsv` (per page: tokens per class, readers used,
backbone, orientation, image, handwriting label, and how many tokens are
located precisely and approximately), `handwriting.tsv` (per page panel
label `none`/`some`/`mostly`, handwritten tokens and their classes, the
manifest grade; a token is handwritten when two or more hosted readers, and
at least half of those voting, marked it), `generation.json` (the generation
id: a hash of the method version, the fold count and every page's readings,
image fingerprints and geometry) and `report.txt`: counts only, by token
kind, handwriting, dpi band, orientation and kind (in-text tokens counted
apart from review tokens whose winner is "nothing"); the no-majority totals of
the agreement report's alignment and of this engine with and without line
re-ordering (a difference of totals, not of positions); per reader empty
readings, re-ordering, ambiguous tokens and omissions; the reliability and
weights; each reader's agreement with the consensus of the other eight (the
whole procedure rerun without it, cross-fitted; agreement, not accuracy;
Vision and PaddleOCR-VL also "as placed", in the rows the consensus places
them in, which depend on the other readers' row evidence: a conditional
figure); the blocking reasons per class and the winner's kind; the
`order_uncertain` count; how many readings, bands (and rejected bands),
junctions and lines were rebuilt into rows;
handwriting against the manifest grade and the user's rulings in
`selection.json` (only `id`, `page`, `proposed` and `corrected` are read);
turned pages before and after their upright copies, on the same pages and
readers; the filler tokens; the location counts (below); the review workload
per review bucket and audit stratum. `report.txt` and `handwriting.tsv`
describe the consensus as built; `apply-rulings` updates the page files and
`summary.tsv` only.

Location: the reference's tokens are aligned with Apple Vision's words, as a
reading is placed, twice: with Vision's lines in its own order and in row
order (rows top to bottom, a row's lines left to right, so a table whose
cells Vision reads as separate lines aligns). An alignment pairs a token
with *some* word, and on a page of repeated text (form blanks, repeated
labels and values, lines alike but for one word) the word may be another
occurrence. A pairing is therefore only a candidate; it is `precise` only
when the token's neighbours confirm it: the tokens next to it on its
reference line are paired with the Vision words next to its word in row
order, in the same order, with the same text, on the same Vision line or a
line sharing its row (on each side that has a neighbour). A link across
Vision lines counts only when the token is confirmed on both sides and read
exactly; a text that occurs more than once on the page needs two confirming
neighbours on its own Vision line; a misread must be nearer the token's text
than any other text of its line; a run must not be able to slide along
repeated values; and the confirmed run must occur exactly once among
Vision's words and once in the reference. A word confirmed in one alignment
and not the other is kept; two different words cancel out. A token not
precise is `approx` when a precise token of its own reference line lies
before or after it: its region runs between the nearest precise words (to
the page edge on a side without one). Otherwise it is `unknown`. Each token
line stores `loc`, `box` (precise only), `region`, `crop` (the full width of
its row and two text lines above and below) and `repeated`. The report gives
the tokens Vision's words were aligned with, how many of those the alignment
alone would have boxed, and how many are precise (and of those, on a
repeated text), approximate and unknown.

### Review: `panel review`, `panel apply-rulings`

`review` writes `review/review.html` (or `--out FILE`), one self-contained,
owner-only page, and `frame.json` next to it: left as it is when it already
holds this draw's frame, else written, with a frame of another draw first
kept as `frame-<its review id>.json`. The page is drawn from the reference as
stored: its generation id (`reference/generation.json`) binds the frame and
the rulings, whatever consensus version this program has (`review` prints
both). The page holds two kinds of item. *Dispute
buckets* hold the tokens that need a ruling and single-reader tokens, by the
kind of the winning text, in this order: count differences (only where every
run the candidates differ in is of digits, letters or mask characters `*`
`#` `∗` `•` `●`; a count of full stops or hyphens goes to the bucket its kind
gives a disputed token, and a fill run is never a count); amounts whose
candidates differ in their digits; other amounts; dates; identifiers (four
or more digits); other numbers; words; presence (one text against "nothing"
or `[?]`); word boundaries; punctuation; single reader (shown last). Digits
are any Unicode decimal digits and full-width forms (`$１２.３４` is an
amount). *Audit strata* hold the truth tokens (settled or probable, in the
text), to measure how often the reference's truth is wrong: winning support
from an exact line; else from a rebuilt row; else `order_uncertain`; else
settled digits, settled words, probable digits, probable words. Every
token's bucket or stratum is fixed when `consensus` builds the reference, so
rulings never move a token between buckets.

Each bucket is a seeded random sample (`--seed`, default 1): up to
`--counts` (150) count differences, `--amounts` (200) amounts whose digits
differ, `--sample` (50) of every other dispute bucket, `--audit` (150) of
the settled audit strata and `--audit-other` (100) of the other strata: at
most 1,600 items. `--full` shows every dispute item (the audit stays a
sample). The *frame* (the reference's generation, the seed and, per bucket,
its population and the exact list of drawn items) is embedded in the page,
exported with the rulings and written to `frame.json`; the review id is its
hash. The first screen explains the audit first, then states, per bucket,
how many items exist and are shown, and what the sample can tell: the exact
one-sided 95 % lower bound on the winner-was-right rate if every shown
winner is right, and with one wrong.

Every item is located on its page (`src/review/locate.rs`) by the best
evidence it has, and says which, with a class number:

1. *exact*: a precise token, its own word box outlined in the crop stored
   with it; or *word found*: the one Vision word whose text is the token's
   (its Vision reading, else its text) between the token's nearest anchors
   (precise tokens: their Vision words are known), in the reference's order
   and in Vision's row order, outlined.
2. *on a located line*: an anchor on the token's reference line. When
   Vision's words on the anchor's row between it and the next anchor of the
   line (or the row's end) are exactly as many as the reference's tokens
   there, the token's word is the one at its place among them; otherwise a
   dashed outline marks the span where it should be by character offset,
   interpolated between the line's anchors on one row, else extrapolated
   from the nearer one. Only the anchors on the outline's row are outlined
   in blue.
3. *between located words*: no anchor on its line, and the nearest anchors
   before and after it in reading order (outlined in blue and named in the
   caption, "between ‹word› and ‹word›") bracket a place on the page: the
   later on a row below the earlier's; their Vision lines overlap side by
   side (one column), or, for a token that is not tabular by its own
   flags, the later's line starts further left (a row read across); at most
   one more row of Vision lines between them in their column than the
   reference has lines between them, and at most six (`MAX_ROWS`); at most a
   quarter of the page's height apart. The dashed *zone* is the rest of the
   earlier anchor's row, the Vision lines between the two rows, and the
   start of the later anchor's row.
4. *no reliable location*: anchors on the page, but none of the above holds
   (an anchor on one side only, the later above the earlier, both on one
   row although the text puts a line between them, in different columns,
   too far apart, no Vision lines, or the place found lies outside the
   image); or *cannot be located*: no anchor on the page. The whole page,
   nothing outlined; the caption says why and asks to search the page.

A located item (classes 1 to 3) always has its own outline (word, span or
zone) inside its crop: a place with nothing to draw in the image is class 4
("outside the image"). The class 3 rules are those that `locate-check`
measures reliable; a zone from one anchor alone, or between two anchors on
one row, held the true word too seldom to be shown.

The queue: first the items ruled "wrong place shown" before that are shown
at another place now (below), then the items asked again (below), then the
audit strata, then the dispute buckets, last the items with no location
(class 4); within each, the draw's order (bucket, then page in reading
order). The page sets aside the class 4 items that have no ruling: they are
left out of the queue (next, previous, the first open item) and of the open
and progress counts, and the overview says "set aside: N with no reliable
location" on a line of its own, with a box ("ask them too") that brings them
into the queue and the counts. The box is kept with the page's progress in
the browser, off by default. The page records no ruling for a set-aside item
(no "skip"): the export holds only what was ruled, so `estimate`,
`rulings-report` and `apply-rulings` see them as unanswered. A ruling on a
class 4 item stays as it is, counted and exported whether or not the box is
ticked.
Under the crop the item shows its reference line with the token marked and
at most one line above and below, each on its own line: where a reference
line joins pieces that are on different Vision lines, it is split there,
cells of one row separated by `│`, and a piece on another row becomes a line
of its own. A token whose line order is uncertain shows only its own cell
and says why.

Three kinds of item ask their own question:

- *Whole values* (`src/review/fragment.rs`): a token in a *fragment group*,
  a run of two to six adjacent tokens of one reference line that a reader
  read as one token (a join: its text at the lead, its joined "nothing" on
  the rest) or that two readers read with the same characters cut in other
  places (two or three tokens; the group is the tokens where the cuts
  differ). The item asks for the whole value, outlines it, and lists each
  reader's reading of the whole group (its tokens separated by a space). The
  answer still binds to the item's own token: the whole value is split back
  into the group's tokens (the reference's own cut when the characters are
  the same, whitespace aside; otherwise the cut nearest the reference's
  tokens by edit distance, ties giving the earlier tokens the more
  characters), and the item's piece is its answer: the winner when the
  characters are the reference's, a candidate with the piece's characters,
  "nothing" for an empty piece, else the piece typed; the unreadable marker
  `[?]` is never cut, and a piece that holds it makes the token unreadable.
  Whitespace is Unicode's White_Space on the page as in the Rust code, so a
  typed value and a listed reading give the same answer. The ruling also keeps
  the whole value (`whole`). `apply-rulings` applies the token's answer
  only; it does not change where the reference cuts the value.
- *Text present or absent* (presence items that are not whole values): "Is
  this text on the page at about this place?", with the text, the crop and
  the nearest located words before and after it outlined in blue and named.
  y present here (the text chosen), 1 to 9 present but reads as another
  reader's text, 0 type the reading, x not on the page here ("not there"),
  u unreadable, l wrong place shown.
- *Table items*: a token is tabular when its winning support includes a row
  rebuilt from geometry, its line order is uncertain, another token of its
  reference line has rebuilt-row support, or its Vision line is a cell of a
  grid row (two or more Vision lines of five words or fewer on average side
  by side in one row, with another such row within twelve line heights
  whose cells line up with two of its cells, left or right edges within 0.6
  of a line height). It asks only for the value at its place. Under the crop
  it shows the row as it lies on the page (`src/review/table.rs`: the
  Vision lines that share the cell's row, as `rows.rs` groups them, left to
  right, Vision's reading of each), the cell dashed in green on the crop
  and in the row, and the column's header (the topmost line of the column
  above the cell, each within three line heights of the next, when it holds
  a letter); with no row on the page's geometry it shows no context, never
  the reference's order. The audit question stays "The reference says the
  marked word is X. Is it?": it asks for the value, not the order, so the
  rebuilt-row and order-uncertain strata measure the same thing as before.

Crops are
greyscale JPEGs at about 150 dpi, a crop fitted to 1,500 × 900 px but never
below 100 dpi, and the page steps down to 125 and then 100 dpi if it would
be over 150 MB. `review` prints the items by location class, the prior
rulings attached, re-queued and asked again, the tabular items by signal,
the queue's groups, per bucket the items drawn, whole values, tabular, with
a row and a header, asked again, kept done, done and open, the resolution
used and the page's size.
Dispute items also show the winner's kind and the column's, whether the line
order is uncertain, and the candidates with their readers by family; a count
item also says in one line what differs, run by run (`2 vs 3 × `*``).

`locate-check` measures the location on every anchor (writes nothing): it
places each as if its box were unknown (the anchor alone left out, or every
anchor of its line), with and without looking for its Vision word, and
prints per class, for tabular anchors and the rest apart, how often the
crop holds the true box, how often the outline overlaps it or holds its
centre, and how often the class 3 zone holds its centre. It then shows
every token in a review bucket as the page shows it and counts, per class,
the items with their own outline in view and the *violations* (a place
claimed, classes 1 to 3, with no outline in view); it prints why the class 4
items have no location and how far apart the anchors of class 3 items are,
and exits with an error if there is any violation. It then checks the whole values on every page (groups
where every reader has the same characters have them in the reference's
parts too; a reading cut as the reference cuts it splits back to that
reader's own votes; every split keeps the reading's characters) and the
table rows: every row the consensus rebuilt from two or more Vision lines
(`rows.rs`, from the readings and geometry, read only) against the rows the
page builds from the same line boxes (all lines in one row, line pairs in
one row, grid rows).

The page loads nothing: its Content-Security-Policy allows only its own
script and style (by SHA-256), `data:` images, no `<base>` and no form
submission, and the embedded items escape every `<`, `>`, `&`, U+2028 and
U+2029, so no page text can become markup or script.

Open it with `open private/corpus/panel/review/review.html`. Dispute items:
1 to 9 choose a reading, 0 "none of these" (type the text, Enter), x not
there, u unreadable, s skip. Audit items (marked "audit") show the reference
token: c correct, w wrong (type the right text, Enter), x not there, u
unreadable, s skip. Whole values: 1 to 9 choose a reading of the whole
value, 0 type it (Enter); on an audit item c correct (the reference's whole
value), w type it. Text present or absent: the keys above. Everywhere: l
"wrong place shown" (the crop does not show
this token: a location fault, recorded in the export, never an answer); on
an item with no location (class 4), d dismisses it as such (recorded as
"wrong place shown"); arrows or j/k move (skipping set-aside items), n the next
open item, Esc the overview, which gives per bucket and per location class the
items done and open in the queue, and the set-aside line with its box.
Progress (rulings so far and the position) is kept in the browser's
`localStorage` under a key bound to the reference's generation id and the
review id, so a page built from another reference or frame starts afresh,
and every page of one review shares it; "Clear progress" deletes it (and
older review progress). Export offers `rulings.json` (with the frame and the
review id) as a download and shows it for copying; the browser saves it with
its usual permissions (often readable by other local users), so move it to
`private/corpus/panel/review/rulings.json`. Import reads one back.

`review --rulings FILE` embeds the rulings of a file of the same generation
and review id (the same seed and sample sizes; anything else is refused):
their items open as done and can be changed, rulings in this browser take
precedence, and "Clear progress" leaves the embedded ones. Each page has a
*scheme* (now 3), and a ruling made on it carries it. Scheme 2 brought the
current questions: every presence item, and every whole-value item in the
amount, date, identifier and other-number buckets, ruled under scheme 1 is
asked again (open, queued after the re-queued items); a ruling on a whole
value in another bucket stays done. Answering such an item again keeps the
earlier ruling in the export's `superseded` list, once. Scheme 3 brought the location rules
above. A "wrong place shown" ruling is open again (re-queued, queued
first) only when the item is located now (an outline drawn in its crop) at
another place than the page it was made on showed: the first page showed
the reference's stored location, the pages after it up to scheme 2 the
earlier location rules (a word, a span, or a band between anchors), and a
ruling of scheme 3 saw these rules. A scheme-1 ruling from a file was made
on the first page (the later pages write scheme 2 or 3), so the place must
differ from the reference's stored location. The item says which case holds:
located now at another place; still no reliable location; or the same place
as when it was marked. A new ruling replaces the
old one. The page applies these rules to every ruling it holds, embedded,
imported or made in the browser (Import does not keep whether a scheme-1
ruling was made in this browser after the first page, so an imported one
counts as from a file). The export holds
every ruling: those on the page (an embedded one not changed exactly as the
file has it), those of the file for no item of the page (or whose candidates
differ now) as they were, and the file's superseded list as it is plus those
superseded or imported since; with nothing changed it is the file's rulings.
An import keeps the file's superseded rulings too, and refuses a ruling whose
`scheme` or `whole` has the wrong type.

A ruling names the page, the token's occurrence signature and count, its
bucket, its candidates and the action (`panel-rulings/3`); a ruling made on
this page also carries `scheme` (absent means 1) and, for a whole value,
`whole`. A file may hold `superseded` rulings, checked like the others and
never applied.
`apply-rulings [--rulings FILE]` checks the whole file first (known keys and
types, sizes, a choice among the token's candidates, "nothing" only when
offered, no two different rulings for one token) and applies nothing if any
check fails. A ruling applies to the token with its signature and the same
candidates; after a rebuild (another generation id) only where the signature
was unique on its page then and now. Others are reported as stale. A ruled
token becomes `ruled` (with the chosen or typed text, or out of the text for
"nothing" and "not there") or `ruled_unreadable`, and keeps its candidates,
its bucket, its class and its text before; an audit answer "wrong", "not
there" or "unreadable" is a correction like any other. The changed page
files and `summary.tsv` are staged together and then renamed into place;
applying the same file again changes nothing. Rebuilding the reference drops
rulings; apply them again after `consensus`.

`estimate [--rulings FILE]` only reports. It refuses rulings of another
generation, a frame that does not hash to the review id, and populations
that differ from the reference's. Per bucket it prints the population and
the items drawn, answered, right (the ruling is the winner at build time),
wrong (other characters than the winner), unreadable (counted against the
winner), cut (the winner's characters, whitespace aside, cut into tokens in
other places: the token's own text, the whole group's, or a whole value with
the reference's characters cut otherwise; neither right nor wrong, counted
against the winner), skipped, wrong place shown (neither right, wrong nor
answered), re-answer (ruled under scheme 1 on an item asked again: not
answered), untouched (no ruling; this holds the items with no reliable
location that the review page sets aside, which it never rules on) and stale,
and the location faults and cut differences in all. A bucket is eligible when every drawn item is answered; otherwise its
bound counts every unanswered item as wrong. The bound is the exact
one-sided 95 % lower bound on the right tokens in the bucket from the
hypergeometric distribution (sampling without replacement from a finite
population: the finite-population Clopper–Pearson bound); a bucket shown in
full has its exact rate. For the audit strata it prints the error rate, its
one-sided 95 % upper bound and the wrong truth tokens it implies in the
whole stratum, and their sums (a sum of separate bounds, not a joint one).
`accept --bucket KEY [--rulings FILE]` changes the reference only for a
dispute bucket that is eligible with a lower bound of 98 % or more: its
tokens without a ruling get class `accepted_by_sample` (the winner kept;
`score` counts them as truth).

`rulings-report [--rulings FILE]` only reports, in counts and shares: over
the answered dispute items (a ruling applies as in `apply-rulings`), per
reader and per bucket, how often the reader's reading at the token is the
ruling (of the items where it has a reading there), how often the panel's
winner is, how often the ruling differs from it only in the cut, and how
often the ruling is no reader's reading; rulings to re-answer are left out
and counted. Per bucket it also gives the scheme-1 answers that are not the
winner (unreadable aside) and how many of those differ only in the cut.

### Scoring: `panel score`

`score --reading DIR` scores every `<page_id>.txt` in `DIR` (any reader's
folder, or a pipeline's text per page) against the reference. The order of
the reading's lines is decided once, on the whole reference (every token
with a text, whatever its role), as a panel reading is placed on a backbone
(lines re-ordered only on evidence). The reading, in that order, is then
placed first on the truth tokens alone and then, with its words left over,
on the other tokens, so a word cannot be taken from a truth token by a
neighbour that is not truth; merges, splits and line-end hyphens count as
correct, and are counted apart. A token whose text holds several words (a
split, or a ruling such as `one two`) counts once per word. Settled,
probable, ruled and `accepted_by_sample` tokens are truth (correct, wrong,
missed, per token kind); count, boundary and disputed tokens are reported
apart against the panel's real winner (for a "nothing" winner, no word
there matches it), another reader, neither, or missing; words on single or
ruled-absent tokens or between tokens are extra. The placement is
order-tolerant, not order-proof: `ord-lim` counts truth tokens wrong or
missed whose text the reading has among its words placed nowhere (an order
the placement could not follow), and the report gives the pages with any.
With `--geometry`, the files are `<page_id>.json` in Apple Vision's form;
each is rebuilt into geometric rows on the panel readers' evidence for that
page (as Vision is in `consensus`) and placed with its line boxes. Tables by
handwriting label, dpi band, orientation, kind and handwriting grade.

### Order-free scoring: `panel orderfree`

`score` places a reading on the reference in line order, so a table read by
rows by one reader and by columns by another costs the second its words.
`orderfree --reader NAME=DIR [--reader NAME=DIR ...] [--union NAME,NAME ...]
[--out FILE]` scores each reader's `<page_id>.txt` folder both ways with the
same reference tokens, roles, tokeniser and joins, and prints the two side by
side. Per page, as a multiset: a truth token is *present* if an unused
readable token of the reading has its text, or a join of the same characters
(a merge, a split, a line-end hyphen; two or three tokens next to each other,
across line breaks, as the aligner joins), each reading token used once;
recall is present over truth, per token kind (digit, word, punct) and summed
over pages. A readable reading token that matched no reference token (truth,
or review, absent, ruled-unreadable or filler, which take their words after
the truth tokens) is *unmatched*, counted by its own kind; a `[?]` token is
counted apart. Review tokens are not scored: the reading has the panel's
winner, another reader's text, or neither (a "nothing" winner is counted
apart); absent, ruled-unreadable and filler tokens are only counted.
The output has the readers side by side (ordered accuracy, recall,
unmatched tokens), per reader and kind the truth tokens right in order
(ordered correct), present but out of order (present minus correct) and
absent, the union ceilings for each `--union` (a truth token present in any of
the readers), and by page class (dpi band, handwriting grade and label,
orientation, kind) the ordered and order-free rates. A multiset match can pair
a reference token with an equal token from another place on the page, so
recall is an upper estimate of the right word at the right place.
`diag-orderfree --run DIR [--dpi N] [--out FILE]` gives the same tables for
the readings `diag` holds (Vision in layout order, the replayed pipeline, Ovis
and Paddle from the dump, the recorded runs), also by the state of the page's
Ovis reading; Vision does not run inside Claude Code's command sandbox.

### Missing words: `panel diag-missed`

`diag-missed --run DIR [--extra NAME ...] [--txt NAME ...] [--cands NAME] [--dpi N]
[--out FILE] [--per-page FILE]` counts, order-free with the ordered score beside it and split
into digit tokens and other tokens, which truth tokens Apple Vision lacks and
who else has them. It reads the same run folder as `diag-orderfree`; each
`--extra NAME` adds a run made with `scand process --expected` under
`DIR/missed/NAME/json/<dpi>.json` as a reading of its own (a
`--recover-missed` run with another cap, say); each `--txt NAME` adds a reading
from `DIR/missed/NAME/txt/<page_id>.txt` (lines of words, found by page id, so
a run made on other copies of the pages and in other groups can be scored); and `--cands NAME` names such a
run made with `--show-text` and no cap, whose `missed.words` hold every
candidate of the missed-words stage with its text and gate. The output has
every reading's totals; how many pages hold 50, 80 and 95 % of Vision's absent
tokens; by page class (recorded and effective dpi band, handwriting grade and
label, orientation, kind, state of the page's Ovis reading) Vision's recall,
its absent tokens, and how many of them Ovis has, Paddle has, and none of the
three has; each extra run's gain and unmatched added reading tokens (the false
addition proxy) over the default run by class; and, with `--cands`, sets of
candidates appended to the default run's reading, one word to a line (a gate's
rejections, the words the cap drops at its limit and at twice it, the words
the witness gate rejected that an equal Ovis or Paddle word on the page could
confirm), each with its gain and unmatched count, and how many absent tokens
no candidate holds. A set's order-free count is meaningful, its ordered one is
not (its words are not in page order). `--per-page FILE` writes one row of
counts per page without the page id. Nothing printed holds page text.
Vision does not run inside Claude Code's command sandbox.

### Diagnosis: `panel diag`

`diag --run DIR` explains, in counts only, why `scand process` with the two
local readers does not beat Apple Vision alone on a set of real pages, and
where what the readers hold is lost. `DIR` holds `dpi.tsv` (page id and
effective dpi per line), `jpg/<page_id>.jpg`, and under `diag/` the readings
that `scand process --dump-readings` wrote for each dpi group
(`diag/dump/<dpi>/`) and its `--expected` file (`diag/json/<dpi>.json`); the
recorded default run (`cfgA/json/<dpi>.json`) and `--recover-missed` run
(`cfgB/json/<dpi>.json`) are optional. Vision reads the pages again, upright,
as `scand process` does, and scand's own `prepare_page`, `correct_with_layout`
and `decide_word` replay each page's correction on the dumped readings; no
decision is made by `panel`, and the replay is checked against the recorded
words and scand's summary. Vision's words, each reader's reading and the
pipeline's text are placed on the reference as `score` places them, and the
output is one line per key (`key`, then counts of digit, word and punct
reference tokens): the disputed and the replaced words against the
reference, Vision's wrong and missed tokens with the readers that held the
reference's text and the rule that stopped the correction, upper bounds by
simulation, the form of Vision's errors, and the words `--recover-missed`
added. `--dpi N` runs one group, `--out FILE` writes the lines to a file
(created owner-only). Vision does not run inside Claude Code's command
sandbox.

Run `cargo test`, `cargo clippy --all-targets -- -D warnings` and
`cargo fmt --check` inside `tools/panel` to check the crate. The tests use
made-up text, fake CLI scripts, fake readers and blank page images only; no
test sends a request. `cargo test -- --ignored` also runs the review page's
script in headless Google Chrome (`PANEL_CHROME` names another binary): the
dispute and audit keys, "wrong place shown" and d, the items with no
reliable location set aside by default (out of the queue and the counts,
skipped by next and previous, no ruling made) and the box that brings them
back (stored with the progress; a state stored without it reads as off),
export with the frame,
clear progress, import, the estimate and the rulings applied, the page built
again with those rulings embedded (they open as done and export unchanged),
the page's counts-only check (`#selftest-counts`: done and open per bucket,
the queue's groups, and whether the export with nothing changed is the
rulings and superseded list embedded, field by field; it shows no ruling or
page text), an item asked again (an imported scheme-1 answer opens it; two
answers supersede it once; an import keeps both), the page's whole-value
split and answers against the Rust ones on made-up values (Unicode
whitespace and the unreadable marker included), and hostile page text that must stay text under the page's
Content-Security-Policy. The location tests build synthetic pages with every
word's box known (forms with repeated blanks and lines alike, tables of
repeated values, two columns), let Vision drop or misread words at random,
and check that no precise box is ever another occurrence's; the review's
location classes (each class 3 and class 4 rule, a place outside the
image), the outline check, when a "wrong place shown" is re-queued, context
splitting, prior rulings, queue order, whole
values, presence and table items, schemes and superseded rulings are tested
on made-up pages too.

## Development gate

All five must pass before a change is done:

```sh
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
```

The tests that need Apple Vision or ImageIO skip themselves inside the
Claude command sandbox and print `SKIPPED:` lines. A verification run is made
outside the sandbox with `REQUIRE_VISION=1`, which turns every such skip into
a failure, so a run that passes has run them all:

```sh
REQUIRE_VISION=1 cargo test
```

Every test that uses Vision starts with the Vision self-check of its own test
binary (`scand::vision::health::vision_for_test`). Each test binary name
(`vision_page-<hash>` and so on) compiles its own Vision model the first time
it runs, with its own chance of damage. If the model is damaged, the test binary removes its own model cache and runs
itself again with the same arguments (its output says so; at most 14 times);
if that does not help, its Vision tests fail with "Vision model cache
damaged for this test binary".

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

The daemon's idle unloading is measured by an ignored test that runs the
release `scand`, both engines and a scanner on loopback (DESIGN.md, "The job
worker"), with the engines loading from their default model folder, load-time
check included. A scratch home installed with `--home` provides the programs
and the models (put the pinned files, or APFS clones of them, in that home's
`.lmstudio/models` first; `cp -c` clones). The daemon runs as a copy under
another name, so that it has its own Vision model (under `HOME` overridden,
`doctor --repair` could not get a sound model for one named `scand`):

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
