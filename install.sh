#!/bin/sh
# Build scand, its name helper and both engine servers, then provide the
# engines' pinned models (found on this Mac and referred to without copying,
# or downloaded once you agree), install or update everything below
# ~/Library/Application Support/scand and (re)start the LaunchAgent.
# Updating is `git pull` and this again; running it twice is harmless.
# Arguments go to `scand install` (for example --dry-run, --yes,
# --no-download, --no-start, --sign IDENTITY, --no-sign); see README.md,
# "Install".
set -eu
cd "$(dirname "$0")"
cargo build --release --bin scand
(cd engine/paddle && cargo build --release --bin paddle-serve)
(cd engine/ovis && cargo build --release --bin ovis-serve)
exec target/release/scand install \
    --engine engine/paddle/target/release/paddle-serve \
    --engine engine/ovis/target/release/ovis-serve \
    "$@"
