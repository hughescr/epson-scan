#!/bin/sh
# Renders the synthetic block crops used by the reference harness.
# Text sizes are at 300 dpi scale (a 12 pt line is ~50 px tall), like the
# block crops the layout step cuts from a 300 dpi scan. Synthetic only.
# Output: engine/paddle/ref/inputs/*.png (8-bit sRGB).
set -eu
cd "$(dirname "$0")"
mkdir -p inputs
F=/System/Library/Fonts/Supplemental
TIMES="$F/Times New Roman.ttf"
COUR="$F/Courier New.ttf"
ARIAL="$F/Arial.ttf"

common() {
  # $1 font, $2 pointsize, $3 out, stdin: text
  magick -density 300 -background white -fill black -font "$1" -pointsize "$2" \
    label:@- -bordercolor white -border 12x8 -colorspace sRGB -type TrueColor \
    -depth 8 -define png:color-type=2 "$3"
}

printf '%s' 'The quick brown fox jumps over the lazy dog, then files Form 1040 on time.' \
  | common "$TIMES" 12 inputs/line.png

printf '%s' 'Dear Ms. Smith,
Thank you for your letter of March 3, 2024. We have reviewed
your account and applied the payment of $1,284.50 to the balance
due. Please keep this notice for your records; no further action
is required unless the amounts shown below are incorrect.' \
  | common "$TIMES" 11 inputs/paragraph.png

printf '%s' 'Small print: rates are subject to change without notice. See reverse side for terms, conditions and privacy policy (rev. 07/2023).' \
  | common "$ARIAL" 7 inputs/small_print.png

printf '%s' 'SSN ***-**-5336   Schedule K-1 (Form 1065)   EIN 12-3456789   Acct #0042-7781' \
  | common "$COUR" 10 inputs/codes.png

printf '%s' 'Total:' \
  | common "$ARIAL" 10 inputs/word.png

printf '%s' '$12,345.67
$8,901.23
$450.00
$21,696.90' \
  | common "$COUR" 10 inputs/amounts.png

magick identify inputs/*.png
