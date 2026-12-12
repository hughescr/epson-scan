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

# 4. Small print: 8 pt serif, long lines (terms-and-conditions style).
magick -size 2545x3328 "xc:$PAPER" -density 300 -fill "$INK" \
  -font "$SERIF_B" -pointsize 10 -annotate +250+250 'General Conditions of Carriage' \
  -font "$SERIF" -pointsize 8 -annotate +250+360 '1. These conditions apply to every consignment accepted by Fenwick & Lowe Freight Ltd from 1 June 2024. A consignment is accepted
when the carrier signs the collection note, and not before. The sender warrants that the goods are packed to withstand ordinary handling
and that the description, weight and value given on the note are accurate. The carrier may refuse any item that is dangerous, perishable
or worth more than $25,000 per package, or may accept it only on special terms agreed in writing.

2. Liability for loss or damage is limited to $18.40 per kilogram of the gross weight of the goods affected, unless the sender declared a
higher value and paid the supplement shown in the tariff (0.85 percent of the declared value, minimum $12.00). The carrier is not liable
for delay, for loss of market, or for any indirect loss, whether or not the carrier was told that such loss might arise.

3. Claims must be made in writing within 7 days of delivery for visible damage, within 14 days for concealed damage, and within 28 days
of the date of collection for non-delivery of a whole consignment. A claim does not entitle the sender to withhold payment of charges.
Interest at 1.5 percent per month is payable on any account more than 30 days overdue.

4. The carrier may sub-contract all or part of the carriage on these conditions. Every sub-contractor, servant and agent of the carrier
has the benefit of these conditions as if a party to them. Nothing in these conditions excludes liability that cannot be excluded by law.

5. These conditions are governed by the law of the State of Vermont. Notices to the carrier must be sent to the claims office at
220 Mill Street, Burlington, VT 05401, quoting the consignment number shown on the collection note (for example FL-0042-77193).' \
  -quality 95 "$OUT/page_small.jpg"

# 5. Form with a ruled table of numbers (monospaced figures, right aligned).
magick -size 2545x3328 "xc:$PAPER" -density 300 -fill "$INK" \
  -font "$SANS_B" -pointsize 14 -annotate +250+250 'Meridian Water Cooperative - Statement of Account' \
  -font "$SANS" -pointsize 10 -annotate +250+400 'Member: T. Okonkwo-Hale          Member no. 30-4417          Period: January to December 2024' \
  -stroke "$INK" -strokewidth 3 -fill none -draw 'rectangle 250,520 2295,1560' \
  -draw 'line 250,610 2295,610' -draw 'line 250,1450 2295,1450' \
  -draw 'line 700,520 700,1560' -draw 'line 1100,520 1100,1560' -draw 'line 1500,520 1500,1560' -draw 'line 1900,520 1900,1560' \
  -stroke none -fill "$INK" \
  -font "$SANS_B" -pointsize 10 -annotate +290+585 'Month' -annotate +740+585 'Meter read' -annotate +1140+585 'Usage (kL)' \
  -annotate +1540+585 'Rate ($/kL)' -annotate +1940+585 'Charge ($)' \
  -font "$MONO" -pointsize 10 -interline-spacing 4 -gravity NorthWest \
  -annotate +290+640 'January
February
March
April
May
June
July
August
September
October
November
December' \
  -gravity NorthEast \
  -annotate +1485+640 '10,482
10,495
10,507
10,521
10,538
10,557
10,579
10,600
10,618
10,633
10,645
10,658' \
  -annotate +1085+640 '14
13
12
14
17
19
22
21
18
15
12
13' \
  -annotate +685+640 '3.215
3.215
3.215
3.215
3.215
3.215
3.340
3.340
3.340
3.340
3.340
3.340' \
  -annotate +290+640 '45.01
41.80
38.58
45.01
54.66
61.09
73.48
70.14
60.12
50.10
40.08
43.42' \
  -annotate +1085+1490 '190' -annotate +290+1490 '623.49' \
  -gravity NorthWest -font "$SANS_B" -pointsize 10 -annotate +290+1490 'Total' \
  -gravity None -font "$SANS" -pointsize 10 -annotate +250+1720 'Payments received: $600.00 on 15 January 2025. Balance carried forward: $23.49.
Rates changed on 1 July 2024 by resolution 2024-07 of the board.' \
  -quality 95 "$OUT/page_table.jpg"

# 6. Identifiers: masked numbers, short codes, dates and amounts to copy exactly.
magick -size 2545x3328 "xc:$PAPER" -density 300 -fill "$INK" \
  -font "$SANS_B" -pointsize 14 -annotate +250+250 'Account Verification Summary' \
  -font "$MONO" -pointsize 11 -annotate +250+420 'Taxpayer SSN:          ***-**-5336
Spouse SSN:            ***-**-0418
Form reference:        Schedule K-1 (Form 1065), line 14
Card number:           ****-****-****-7781
Debit card:            **** **** **** 2290
Account number:        ************4410
Statement date:        03/31/2025
Payment due:           2025-04-15
Date of birth:         07/14/1962
Amount due:            $3,417.08
Minimum payment:       $85.00
Credit adjustment:     -$112.50
Interest rate:         19.99% APR
Confirmation code:     7Q4-X18-KM2' \
  -font "$SANS" -pointsize 10 -annotate +250+1420 'Partners receive their K-1 by March 15. Amounts over $10,000.00 are reported on line 6b.' \
  -quality 95 "$OUT/page_ids.jpg"

identify "$OUT"/page_*.jpg
