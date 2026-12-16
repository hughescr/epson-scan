#!/bin/sh
# Regenerate Scand.icns, the icon of Scand.app and of its menu bar helper,
# from scand.svg (original artwork) beside this script. Run it by hand after
# changing the artwork and commit both files: the build only copies the
# .icns, so building scand never needs this script's tools.
#
# Needs rsvg-convert (Homebrew: brew install librsvg) and iconutil (part of
# macOS). Writes only Scand.icns beside this script (through a temporary
# folder that it removes).
set -eu
unset CDPATH
cd -- "$(dirname -- "$0")"
command -v rsvg-convert >/dev/null || {
    echo "make-icns.sh: rsvg-convert not found (brew install librsvg)" >&2
    exit 1
}
work=$(mktemp -d "${TMPDIR:-/tmp}/scand-icon.XXXXXX")
trap 'rm -rf "$work"' EXIT
set_dir="$work/Scand.iconset"
mkdir "$set_dir"
# The sizes iconutil expects: each point size at 1x and 2x.
for size in 16 32 128 256 512; do
    rsvg-convert -w "$size" -h "$size" scand.svg -o "$set_dir/icon_${size}x${size}.png"
    double=$((size * 2))
    rsvg-convert -w "$double" -h "$double" scand.svg -o "$set_dir/icon_${size}x${size}@2x.png"
done
iconutil -c icns -o "$work/Scand.icns" "$set_dir"
mv "$work/Scand.icns" Scand.icns
echo "wrote $(pwd)/Scand.icns"
