# scand

`scand` is a macOS background program that watches an Epson ES-C320W on the
LAN, scans whatever is loaded in the feeder over ESC/I-2, runs OCR, and writes
searchable PDFs to the Desktop. The design, measured scanner facts, and open
questions are in [DESIGN.md](DESIGN.md).

## Development gate

All four must pass before a change is done:

```sh
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```
