#!/bin/sh
# Renders SYNTHETIC block crops with the geometry of the test letter: the 12
# blocks `bench layout` groups from tests/fixtures/layout/letter.txt, each a
# white crop of the block's size with generic letter prose drawn into every
# line box (Times New Roman, size from the box height, 300 dpi scale).
# No private content: the layout file holds boxes only; the text is below.
# Usage: render_letter.sh BENCH_BINARY LAYOUT.txt OUTDIR
set -eu
BENCH=$1
LAYOUT=$2
OUT=$3
mkdir -p "$OUT"
FONT="/System/Library/Fonts/Supplemental/Times New Roman.ttf"
WORDS='Thank you for your recent letter regarding the account statement for the period ending
June 30. We have reviewed the records and confirmed that the payment of $1,284.50 was
received on July 2 and applied to the balance due. The remaining amount of $312.75 will
appear on your next statement. If you have questions about this notice, please call our
customer service department at (555) 014-2290 between 8:00 a.m. and 5:00 p.m., Monday
through Friday. Please keep this letter with your records for the tax year. Reference
number 0042-7781 should be included with any correspondence. We appreciate your prompt
attention to this matter and look forward to serving you in the future. Sincerely, the
Accounts Department, 1200 Market Street, Suite 400, Springfield, IL 62701.'
WORDS=$(printf '%s' "$WORDS" | tr '\n' ' ')
"$BENCH" layout "$LAYOUT" | awk -v out="$OUT" -v font="$FONT" -v words="$WORDS" '
  BEGIN { n = split(words, W, /[ \n]+/); wi = 1; b = -1 }
  function flush() {
    if (b >= 0) { cmd = cmd " \"" out "/block" sprintf("%02d", b) ".png\""; system(cmd); close(gt) }
  }
  $1 == "B" {
    flush(); b++
    gt = out "/block" sprintf("%02d", b) ".txt"
    printf "" > gt
    cmd = "magick -size " $4 "x" $5 " xc:white -fill black -font \"" font "\" -gravity NorthWest"
  }
  $1 == "L" {
    # No -density: ImageMagick draws at 72 dpi, so the pointsize is in pixels.
    px = $5 * 0.85; pt = px; maxc = int($4 / (px * 0.46)); if (maxc < 2) maxc = 2
    line = ""
    while (length(line) + length(W[wi]) + 1 <= maxc || line == "") {
      line = (line == "" ? W[wi] : line " " W[wi]); wi = wi % n + 1
    }
    print line >> gt
    gsub(/\$/, "\\$", line)
    cmd = cmd " -pointsize " sprintf("%.1f", pt) " -annotate +" $2 "+" int($3 + $5 * 0.05) " \"" line "\""
  }
  END { flush() }
'
for f in "$OUT"/block*.png; do
  magick "$f" -colorspace sRGB -type TrueColor -depth 8 -define png:color-type=2 "$f"
done
magick identify "$OUT"/block*.png | awk '{print $1, $3}'
