#!/bin/sh
# Renders the synthetic 300 dpi full-page fixtures (2545x3328, colour JPEG q95)
# used by the OvisOCR2 reference harness. All text is invented; no real
# document content belongs in this directory.
# Usage: sh engine/ovis/ref/render_pages.sh
set -eu
OUT="$(cd "$(dirname "$0")" && pwd)/fixtures"
mkdir -p "$OUT"
SUP=/System/Library/Fonts/Supplemental
SERIF="$SUP/Georgia.ttf"
SERIF_B="$SUP/Georgia Bold.ttf"
SANS="$SUP/Arial.ttf"
SANS_B="$SUP/Arial Bold.ttf"
MONO="$SUP/Courier New.ttf"
# Slightly warm paper so the JPEG is a real colour image, like a scan.
PAPER='#fbf9f3'
INK='#1a1a1e'

# 1. Typed letter with a two-column head.
magick -size 2545x3328 "xc:$PAPER" -density 300 -fill "$INK" \
  -font "$SANS_B" -pointsize 16 -annotate +250+260 'Harbourview Mutual Insurance' \
  -font "$SANS" -pointsize 10 -annotate +250+330 '41 Quayside Road
Portsmouth, NH 03801
Telephone (603) 555-0142' \
  -font "$SANS" -pointsize 10 -annotate +1600+330 'Policy number: HV-208-77341
Claim reference: C-4471-B
Date: 14 March 2025' \
  -font "$SERIF" -pointsize 11 -annotate +250+700 'Ms. Eleanor Pryce
19 Linden Avenue
Concord, NH 03301' \
  -font "$SERIF_B" -pointsize 11 -annotate +250+1000 'Re: Renewal of your household contents policy' \
  -font "$SERIF" -pointsize 11 -annotate +250+1120 'Dear Ms. Pryce,

Thank you for your continued membership. Your household contents policy is due
for renewal on 1 May 2025. We have reviewed the cover you hold and the claims
history recorded against the policy, and we are pleased to offer renewal on the
terms set out in the enclosed schedule.

The annual premium for the coming year is $1,284.60, an increase of 3.2 percent
on last year. This reflects the higher cost of replacing electronic goods and
the revised flood risk rating for your postcode. Your excess remains $250 for
each claim, and accidental damage cover continues to apply to the whole home.

If your circumstances have changed, for example if you have bought items worth
more than $2,500 each, please tell us before the renewal date so that we can
list them on the schedule. You can reach our renewals team on weekdays between
8:30 a.m. and 6:00 p.m.

Yours sincerely,



Martin Okafor
Renewals Manager' \
  -quality 95 "$OUT/page_letter.jpg"

# 2. Dense page: two long justified-looking paragraphs blocks of small type.
DENSE='The committee met on the second Tuesday of the month to consider the annual
accounts, the maintenance schedule for the east wing, and the proposal to extend
the opening hours of the reading room. The treasurer reported that income from
subscriptions had risen by eleven percent, while the cost of heating had fallen
after the boiler replacement completed in October. Members asked whether the
reserve fund was adequate for the roof survey expected next spring; the
treasurer advised that a further transfer of $4,500 would be proposed at the
general meeting. The secretary read correspondence from the county archive
offering to digitise the parish registers held in the strong room, subject to a
condition survey and an agreed timetable for their return. After discussion it
was resolved to accept the offer, provided that no volume leaves the building
for more than six weeks and that a full inventory is signed on collection.'
magick -size 2545x3328 "xc:$PAPER" -density 300 -fill "$INK" \
  -font "$SERIF_B" -pointsize 14 -annotate +250+250 'Minutes of the Library Committee' \
  -font "$SERIF" -pointsize 9 -annotate +250+400 "$DENSE

$DENSE

$DENSE

$DENSE" \
  -quality 95 "$OUT/page_dense.jpg"

# 3. Form with codes: masked identifiers and short codes the model must copy exactly.
magick -size 2545x3328 "xc:$PAPER" -density 300 -fill "$INK" \
  -font "$SANS_B" -pointsize 14 -annotate +250+250 'Partner Statement - Schedule K-1 Summary' \
  -font "$SANS" -pointsize 10 -annotate +250+420 'Tax year 2024          Form 1065          Copy B for partner' \
  -stroke "$INK" -strokewidth 3 -fill none -draw 'rectangle 250,500 2295,1500' -stroke none -fill "$INK" \
  -font "$MONO" -pointsize 11 -annotate +300+600 "Partner identifying number:   ***-**-5336
Partnership EIN:              84-2917063
Partner name:                 J. R. Whitcombe
Box 1  Ordinary income:       12,408
Box 5  Interest income:          317
Box 9a Net long-term gain:     2,960
Box 19 Distributions:  A      15,000
Box 20 Other info:     Z      *
Account no.:                  ****-****-****-7781
Reference:                    K-1/2024/0093-B" \
  -font "$SANS" -pointsize 10 -annotate +250+1700 'Keep this statement with your records. Report the amounts above on your
individual return as shown in the partner instructions for Schedule K-1.
Questions about this statement: call 1-800-555-0199, extension 4.' \
  -quality 95 "$OUT/page_codes.jpg"

identify "$OUT"/page_*.jpg
