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
(`DCTDecode`) and the OCR words become invisible text (render mode 3) in an
embedded glyphless font, so search and selection work in any language. Module
docs in `src/pdf.rs`; the font is documented in `src/pdf/font.rs`.

- `cargo run --example sample_pdf -- OUT.pdf PAGE.jpg WORDS.json ...` builds a
  PDF from a JPEG and word boxes (the JSON that `vision-words.swift` writes).
  It also writes `OUT.pdf.expected.json`.
- `swift tools/pdf-text-check.swift OUT.pdf OUT.pdf.expected.json` reads the
  PDF back with PDFKit (the engine behind Preview) and prints each word's
  extracted string and selection bounds against the expected box. Manual tool,
  not part of `cargo test`.

## Development gate

All four must pass before a change is done:

```sh
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```
