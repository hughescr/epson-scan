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

## Development gate

All four must pass before a change is done:

```sh
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```
