#!/bin/sh
# Build scand, its window, its menu bar helper, its name helper and both
# engine servers; provide the engines' pinned models (found on this Mac and
# referred to without copying, or downloaded once you agree); make Scand.app,
# put it in /Applications (in place of an older one, in one step) and open it
# once, which starts the scanner monitor. Updating is `git pull` and this
# again; running it twice is harmless. To uninstall, delete Scand from the
# Applications folder (or run `scand uninstall`).
# Arguments go to `scand install` (for example --dry-run, --yes,
# --no-download, --no-start, --sign IDENTITY, --no-sign, or --home DIR to
# install below another folder, without launchd); see README.md, "Install".
set -eu
# A CDPATH would make `cd` go elsewhere (and print where it went).
unset CDPATH
cd -- "$(dirname -- "$0")"
# Each build names its target folder, so that a CARGO_TARGET_DIR or a
# build.target-dir setting cannot send the programs elsewhere while older
# ones here get installed. The scand build also builds the Swift programs
# and copies the icon beside target/release/scand (build.rs).
cargo build --release --bin scand --target-dir target
(cd engine/paddle && cargo build --release --bin paddle-serve --target-dir target)
(cd engine/ovis && cargo build --release --bin ovis-serve --target-dir target)
exec target/release/scand install \
    --engine engine/paddle/target/release/paddle-serve \
    --engine engine/ovis/target/release/ovis-serve \
    "$@"
