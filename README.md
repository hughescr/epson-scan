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
    [--expected FILE.json] [--dump-readings DIR] PAGE.jpg...
```

Runs the whole OCR pipeline on scanner JPEGs and writes one searchable PDF
(macOS only: it uses Apple Vision). Per page, Vision reads the words, the
layout step orders them into blocks, each `--reader` transcribes the page or
its blocks blind (see scope below), and `correct` merges the readings into
Vision's words: a word is replaced only where two readers agree and the new text
is similar to Vision's (normalised edit distance of at most 0.5); a
disagreement, or an agreement on a dissimilar text, is a dispute and keeps
Vision's word (the dispute-resolution step is not built yet); a word with an
ASCII digit needs two agreeing readers. With no `--reader` the text layer is
Vision's own, in block order. A per-page summary goes to stderr: words,
replaced, disputed, held (by the digit rule, or as dissimilar), discarded
readings and why, the crops cut, and per reader the scope, calls made, calls
failed, readings the guardrail dropped, and wall time. Details are in the module
docs of `src/pipeline.rs`.

Readers (`SPEC`):

- `claude:<model>` (for example `claude:haiku`): one Claude Code CLI process per
  call, in the stripped-down setup from DESIGN.md. The program is `claude`, or
  `$SCAND_CLAUDE_BIN`.
- `lmstudio:<model>`: an OpenAI-compatible server at `http://127.0.0.1:1234/v1`.
- `openai:<base-url>#<model>`: the same at another plain-HTTP base URL.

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

Each call has a 120 s timeout. `--workers` (default 8) bounds reader calls in
flight, page and block calls together. `--dpi` (default 300) is the scan
resolution. `--expected` also writes the JSON for `tools/pdf-text-check.swift`;
`--dump-readings` writes each reader's raw text per page into a directory (a
block reading goes to `page-N-READER-block-K.txt`). The page image or a crop of
it goes to each configured reader and nowhere else.

## Development gate

All four must pass before a change is done:

```sh
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```
