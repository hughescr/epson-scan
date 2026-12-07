#!/bin/zsh
# Renders the clean synthetic pages of the degradation set with ImageMagick.
# All text is invented. Each page gives, in OUTDIR:
#   NAME.png        300 dpi page (2545x3328), no blur, no noise, lossless
#   NAME.txt        ground truth: one line per text line in reading order,
#                   whitespace collapsed, blank lines dropped
#   NAME.boxes.tsv  one row per truth line, in the same order:
#                   line-index<TAB>x0<TAB>y0<TAB>x1<TAB>y1 (page pixels, ink box;
#                   a block's lines share its ink box in equal slices)
# Usage: render.zsh OUTDIR [PAGE ...]     (no PAGE: all pages, in parallel)
set -eu
zmodload zsh/mathfunc
OUT=$1; shift
mkdir -p $OUT
SUP=/System/Library/Fonts/Supplemental
ARIAL="$SUP/Arial.ttf"; ARIAL_B="$SUP/Arial Bold.ttf"
TIMES="$SUP/Times New Roman.ttf"; TIMES_B="$SUP/Times New Roman Bold.ttf"
GEORGIA="$SUP/Georgia.ttf"; GEORGIA_B="$SUP/Georgia Bold.ttf"
VERDANA="$SUP/Verdana.ttf"; VERDANA_B="$SUP/Verdana Bold.ttf"
COURIER="$SUP/Courier New.ttf"; TREBUCHET="$SUP/Trebuchet MS.ttf"; TAHOMA="$SUP/Tahoma.ttf"
PAPER='#fbfaf5'; INK='#141416'
W=2545; H=3328

ALL_PAGES=(invoice_small ledger_digits grey_text skew_pos skew_neg mixed_columns tiny_fields dense_table
  blank_footer margin_stamp fine_5pt paragraph_gaps
  page_letter page_dense page_codes page_small page_table page_ids receipt_narrow)

if (( $# == 0 )); then
  print -l $ALL_PAGES | xargs -P 6 -I{} zsh $0 $OUT {}
  exit 0
fi

args=(); truth=(); tboxes=(); pend=(); bg=()
reset_page() { args=(); truth=(); tboxes=(); pend=(); bg=(); }

# measure ARGS... : ink box "x0 y0 x1 y1" of ImageMagick draw ARGS alone on a blank page
measure() {
  local g
  g=$(magick -size ${W}x${H} xc:white -density 300 "$@" -format '%@' info:)
  [[ $g =~ '^([0-9]+)x([0-9]+)\+(-?[0-9]+)\+(-?[0-9]+)$' ]] || { print -u2 "bad box '$g'"; return 1; }
  print -- "${match[3]} ${match[4]} $(( match[3] + match[1] )) $(( match[4] + match[2] ))"
}
# add ARGS... : draw, remember the ink box as pending
add() { args+=("$@"); pend+=("$(measure "$@")"); }
# union of the pending boxes
union_pend() {
  local b x0=99999 y0=99999 x1=-1 y1=-1
  for b in $pend; do
    local v=(${=b})
    (( v[1] < x0 )) && x0=${v[1]}; (( v[2] < y0 )) && y0=${v[2]}
    (( v[3] > x1 )) && x1=${v[3]}; (( v[4] > y1 )) && y1=${v[4]}
  done
  print -- "$x0 $y0 $x1 $y1"
}
# d FONT PT COLOR X Y TEXT : draw, top-left anchored (box pending, no truth)
d() { add -gravity NorthWest -font "$1" -pointsize $2 -fill "$3" -annotate +$4+$5 "${6//\%/%%}"; }
# dr FONT PT COLOR XRIGHT Y TEXT : draw, each line right-aligned at page column XRIGHT (box pending, no truth)
dr() { add -gravity NorthEast -font "$1" -pointsize $2 -fill "$3" -annotate +$(( W - $4 ))+$5 "${6//\%/%%}"; }
# tr_ TEXT : one truth line made of the pending draws
tr_() {
  local u=$(union_pend)
  truth+=("${(j: :)${=1}}"); tboxes+=("$u"); pend=()
}
# t FONT PT COLOR X Y TEXT : draw a block, its lines (blank ones dropped) go to the truth
t() {
  pend=(); d "$@"
  local v=(${=$(union_pend)}) lines=("${(@f)6}") n k line
  n=${#lines}
  for (( k = 1; k <= n; k++ )); do
    line="${(j: :)${=lines[k]}}"
    [[ -z $line ]] && continue
    truth+=("$line")
    tboxes+=("${v[1]} $(( v[2] + (v[4] - v[2]) * (k - 1) / n )) ${v[3]} $(( v[2] + (v[4] - v[2]) * k / n ))")
  done
  pend=()
}
# raw ARGS... : decoration that carries no text (rules, boxes)
raw() { args+=("$@"); }

# finish NAME ROT : write NAME.png, NAME.txt, NAME.boxes.tsv; ROT turns the page (degrees) about its centre
finish() {
  local name=$1 rot=$2
  local geo=()
  if [[ $rot != 0 ]]; then geo=(-background "$PAPER" -rotate $rot -gravity center -extent ${W}x${H}); fi
  magick -size ${W}x${H} "xc:$PAPER" "${bg[@]}" -density 300 "${args[@]}" "${geo[@]}" \
    -units PixelsPerInch -density 300 -define png:compression-level=6 "PNG24:$OUT/$name.png"
  print -rl -- "${truth[@]}" > "$OUT/$name.txt"
  local ang=$(( rot * 3.14159265358979 / 180 )) i v
  local cx=$(( W / 2.0 )) cy=$(( H / 2.0 )) c s
  local -a xs ys
  local px py dx dy
  c=$(( cos(ang) )); s=$(( sin(ang) ))
  : > "$OUT/$name.boxes.tsv"
  for (( i = 1; i <= ${#truth}; i++ )); do
    v=(${=tboxes[i]})
    if [[ $rot != 0 ]]; then
      xs=(); ys=()
      for px in $v[1] $v[3]; do for py in $v[2] $v[4]; do
        dx=$(( px - cx )); dy=$(( py - cy ))
        xs+=( $(( int(cx + dx * c - dy * s) )) ); ys+=( $(( int(cy + dx * s + dy * c) )) )
      done; done
      v=(${${(on)xs}[1]} ${${(on)ys}[1]} ${${(On)xs}[1]} ${${(On)ys}[1]})
      v[1]=$(( v[1] - 2 )); v[2]=$(( v[2] - 2 )); v[3]=$(( v[3] + 2 )); v[4]=$(( v[4] + 2 ))
    fi
    print -- "$(( i - 1 ))\t${v[1]}\t${v[2]}\t${v[3]}\t${v[4]}" >> "$OUT/$name.boxes.tsv"
  done
}

# ================================================================ pages

page_invoice_small() { # invoice, 6-8 pt, currency column
  reset_page
  t "$ARIAL_B" 14 $INK 200 180 'Northgate Supply Company Ltd.'
  t "$ARIAL" 8 $INK 200 300 'Unit 7, 2210 Commerce Parkway
Halifax, NS B3K 5M9
Tel. 902-555-0187 Fax 902-555-0188'
  t "$ARIAL" 8 $INK 1550 300 'Invoice no. INV-2024-008817
Invoice date: 2024-11-29
Customer account: 4471-0093-2288
Terms: Net 30'
  d "$ARIAL_B" 8 $INK 200 620 'Item'; d "$ARIAL_B" 8 $INK 520 620 'Description'
  dr "$ARIAL_B" 8 $INK 1560 620 'Qty'; dr "$ARIAL_B" 8 $INK 1940 620 'Unit price'; dr "$ARIAL_B" 8 $INK 2340 620 'Amount'
  tr_ 'Item Description Qty Unit price Amount'
  local items=(
'NS-11804|Steel shelf bracket, 300 mm|12|1,249.00|14,988.00'
'NS-11807|Steel shelf bracket, 450 mm|8|1,387.50|11,100.00'
'PL-20031|Polymer anchor, pack of 100|25|38.75|968.75'
'PL-20036|Polymer anchor, pack of 500|4|176.20|704.80'
'FX-00915|Hex bolt M8 x 60, box of 250|6|94.99|569.94'
'FX-00918|Hex bolt M10 x 80, box of 250|3|128.40|385.20'
'CB-77120|Cable tray, 2.4 m galvanised|40|212.65|8,506.00'
'CB-77125|Cable tray cover, 2.4 m|40|87.10|3,484.00'
'WR-30402|Wire rope 6 mm, per metre|350|4.17|1,459.50'
'WR-30408|Wire rope 10 mm, per metre|120|9.83|1,179.60'
'SG-50007|Safety sign, reflective|15|23.06|345.90'
'DL-61290|Delivery and handling|1|7,890.00|7,890.00'
)
  local y=680 it parts
  for it in $items; do
    parts=(${(s:|:)it})
    d "$ARIAL" 7 $INK 200 $y "${parts[1]}"; d "$ARIAL" 7 $INK 520 $y "${parts[2]}"
    dr "$ARIAL" 7 $INK 1560 $y "${parts[3]}"; dr "$ARIAL" 7 $INK 1940 $y "${parts[4]}"; dr "$ARIAL" 7 $INK 2340 $y "${parts[5]}"
    tr_ "${parts[1]} ${parts[2]} ${parts[3]} ${parts[4]} ${parts[5]}"
    y=$((y + 44))
  done
  y=$((y + 40))
  d "$ARIAL" 8 $INK 1600 $y 'Subtotal'; dr "$ARIAL" 8 $INK 2340 $y '51,581.69'; tr_ 'Subtotal 51,581.69'; y=$((y + 50))
  d "$ARIAL" 8 $INK 1600 $y 'HST 13%'; dr "$ARIAL" 8 $INK 2340 $y '6,705.62'; tr_ 'HST 13% 6,705.62'; y=$((y + 50))
  d "$ARIAL_B" 8 $INK 1600 $y 'Total due'; dr "$ARIAL_B" 8 $INK 2340 $y '$58,287.31'; tr_ 'Total due $58,287.31'; y=$((y + 120))
  t "$TIMES" 6 $INK 200 $y 'Payment is due within 30 days of the invoice date. Interest of 1.5% per month (19.56% per annum) is charged on overdue balances from
the 31st day. Goods remain the property of Northgate Supply Company Ltd. until paid in full. Claims for shortage or damage must be made
in writing within 7 days of delivery, quoting the invoice number. A restocking fee of 15% applies to returns accepted after 14 days.
GST/HST registration no. 81273 4409 RT0001. Remit to: Bank 003, Transit 40212, Account 1187-662-09.'
  y=$((y + 220))
  t "$TIMES" 6 $INK 200 $y 'This invoice was prepared on 2024-11-29 at 14:07 by clerk 0318. Page 1 of 1. Form NS-INV-7 (rev. 06/2023).'
  finish invoice_small 0
}

page_ledger_digits() { # long digit strings, separators
  reset_page
  t "$ARIAL_B" 13 $INK 200 180 'Account Verification Summary'
  t "$ARIAL" 9 $INK 200 330 'Account number: 4532 0151 1283 0366
IBAN: GB29 NWBK 6016 1331 9268 19
Routing 021000021 Account 000123456789012
Reference 7730291846625501
Policy 88-4410-2793-06
Tracking 1Z 999 AA1 01 2345 6784
Serial SN 00A7-55C1-90FE-3B21
VIN 1HGCM82633A004352'
  t "$ARIAL" 9 $INK 1450 330 'Opened 2019-07-22
Reviewed 15/03/2024
Next review 03.15.25
Phone +1 (415) 555-0199 ext. 2207
Rate 4.125% fixed
Margin 0.0045
Limit 1,000,000
Fee 12.5%'
  t "$COURIER" 9 $INK 200 900 'DATE        DESCRIPTION                 AMOUNT       BALANCE
2024-01-03  ACH CREDIT PAYROLL 77810      3,412.08     18,902.55
2024-01-05  CHECK 10442                    -845.00     18,057.55
2024-01-09  POS 4471 GROCER 0093          -127.36     17,930.19
2024-01-12  WIRE OUT 2024011200381     -12,500.00      5,430.19
2024-01-15  INTEREST 0.0125               6.79      5,436.98
2024-01-18  ACH DEBIT UTIL 556021         -98.14      5,338.84
2024-01-22  ATM 00912 WITHDRAWAL          -300.00      5,038.84
2024-01-26  TRANSFER FROM 77104-2         2,000.00      7,038.84
2024-01-29  FEE ADJ (2,500.00)            2,500.00      9,538.84
2024-01-31  ACH CREDIT PAYROLL 77810      3,412.08     12,950.92'
  t "$ARIAL" 9 $INK 200 1520 'Year to date: deposits 1,234,567.89; withdrawals -1,198,004.12; net 36,563.77.
Average daily balance 9,876.54 over 31 days. Annual percentage yield earned 0.75%.
Card 5500 0000 0000 0004 expires 09/27. Customer ID 000045218 since 2006.'
  t "$TIMES" 10 $INK 200 1760 'Please verify that the reference numbers above match your records. If any digit differs,
call 1-800-555-0136 between 08:30 and 17:45, Monday to Friday, and quote case 2024-118-55091.
Statements are retained for 7 years under regulation 12 CFR 1005.13(b)(1).'
  t "$ARIAL" 8 $INK 200 2020 'Batch 004417 Seq 000918 Item 3 of 12 Run 2024.03.15.0447'
  finish ledger_digits 0
}

page_grey_text() { # light grey text
  reset_page
  t "$ARIAL_B" 13 $INK 200 180 'Riverside Community Health Centre'
  t "$GEORGIA" 10 '#8c8c8c' 200 340 'Dear patient, this letter confirms your appointment on Tuesday, 18 February 2025
at 10:45 with Dr. Amara Lindqvist in clinic room 3B. Please arrive 15 minutes early
and bring your health card (number 4417-209-388) and a list of current medicines.'
  t "$ARIAL" 9 '#a0a0a0' 200 560 'Visit fee: $45.00 (covered). Parking: $3.50 per hour, maximum $18.00 per day.
Lab requisition 7720-0915 expires on 31/05/2025. Fasting for 12 hours is required.'
  t "$TIMES" 11 '#7a7a7a' 200 720 'If you need to cancel, call 613-555-0148 at least 24 hours before the visit.
Missed appointments may be charged a fee of $75.00.'
  t "$VERDANA" 8 '#9a9a9a' 200 880 'Clinic hours: Monday to Friday 08:00 to 19:30, Saturday 09:00 to 13:00.
Pharmacy extension 2241. Fax 613-555-0149. Reference RCH/2025/00731.'
  t "$GEORGIA" 10 $INK 200 1050 'Sincerely,
Front Desk, Riverside Community Health Centre'
  t "$ARIAL" 7 '#999999' 200 1250 'This message is confidential. Record 000731-B. Printed 2025-02-03 16:22. Version 4.2.1.'
  t "$COURIER" 9 '#aaaaaa' 1500 1250 'PAID 12/04/2024 #00318'
  finish grey_text 0
}

page_skew_pos() { # page turned +1.5 degrees when rendered
  reset_page
  t "$TIMES_B" 14 $INK 220 200 'Lakeshore Property Management'
  t "$TIMES" 10 $INK 220 340 'Tenant: R. Castellanos-Webb       Unit 1204, 88 Harbour Lane
Lease ref. LPM-2023-1204-B       Statement date 30 September 2024'
  t "$TIMES" 10 $INK 220 520 'Your rent for October 2024 is $2,145.00, due on the 1st. The water charge of $63.27
and the parking charge of $110.00 are added below. A late fee of $50.00 applies after
the 5th day. Your security deposit of $2,145.00 is held in trust account 0071-559214.'
  d "$TIMES_B" 10 $INK 220 780 'Charge'; dr "$TIMES_B" 10 $INK 1500 780 'Amount'; dr "$TIMES_B" 10 $INK 2200 780 'Balance'
  tr_ 'Charge Amount Balance'
  local rows=('Rent October 2024|2,145.00|2,145.00' 'Water 01/08-31/08|63.27|2,208.27' 'Parking bay P-17|110.00|2,318.27' 'Credit, overpayment|-18.40|2,299.87' 'Insurance levy 0.35%|7.51|2,307.38')
  local y=850 r parts
  for r in $rows; do parts=(${(s:|:)r})
    d "$TIMES" 10 $INK 220 $y "${parts[1]}"; dr "$TIMES" 10 $INK 1500 $y "${parts[2]}"; dr "$TIMES" 10 $INK 2200 $y "${parts[3]}"
    tr_ "${parts[1]} ${parts[2]} ${parts[3]}"; y=$((y + 60)); done
  t "$TIMES" 10 $INK 220 1250 'Total due by 01/10/2024: $2,307.38'
  t "$TIMES" 9 $INK 220 1400 'Pay online at portal 4 with code 5530-1204-77, or by cheque payable to Lakeshore Property
Management, PO Box 4410, Station A, Kingston ON K7L 4X6. Questions: 613-555-0172, ext. 31.'
  finish skew_pos 1.5
}

page_skew_neg() { # page turned -1 degree when rendered, 7 pt table
  reset_page
  t "$VERDANA_B" 12 $INK 220 200 'Summit Credit Union - Fee Schedule'
  d "$TAHOMA" 7 $INK 220 360 'Service'; dr "$TAHOMA" 7 $INK 1500 360 'Fee'; dr "$TAHOMA" 7 $INK 2250 360 'Waived above'
  tr_ 'Service Fee Waived above'
  local rows=('Monthly maintenance|4.95|1,500.00' 'Paper statement|2.00|5,000.00' 'Outgoing wire, domestic|25.00|25,000.00' 'Outgoing wire, international|45.00|50,000.00' 'Stop payment|30.00|10,000.00' 'Overdraft item|34.00|n/a' 'Cashier cheque|8.50|2,500.00' 'Coin counting, per 1,000 coins|0.75|n/a' 'Safe deposit box, 3 x 5|65.00|20,000.00')
  local y=410 r parts
  for r in $rows; do parts=(${(s:|:)r})
    d "$TAHOMA" 7 $INK 220 $y "${parts[1]}"; dr "$TAHOMA" 7 $INK 1500 $y "${parts[2]}"; dr "$TAHOMA" 7 $INK 2250 $y "${parts[3]}"
    tr_ "${parts[1]} ${parts[2]} ${parts[3]}"; y=$((y + 42)); done
  t "$VERDANA" 7 $INK 220 900 'Fees are effective 01/01/2025 and replace the schedule dated 07/15/2022. Balances are measured as the average
daily balance in the statement cycle. Foreign transactions carry a 2.75% conversion charge with a minimum of $0.50.
The annual percentage rate on overdraft lines is 17.99% and on share-secured loans 6.24%. Membership no. 0004491-27.'
  t "$TAHOMA" 6 $INK 220 1100 'Federally insured by NCUA. Routing 211489763. Schedule code FS-25-03, page 2 of 4. Printed 11/18/2024 09:41.'
  finish skew_neg -1
}

page_mixed_columns() { # mixed fonts, two columns
  reset_page
  t "$VERDANA_B" 12 $INK 200 180 'Quarterly Report to Members, Q3 2024'
  t "$GEORGIA" 9 $INK 200 330 'Revenue for the quarter rose to $4.82 million,
up 6.3% from $4.53 million a year earlier.
Operating costs were $3,915,220, of which
staff costs were $2,104,880 (53.8%). The
reserve fund stands at $1,247,006.15 after
a transfer of $250,000 on 30 September.'
  t "$TREBUCHET" 9 $INK 1350 330 'Membership grew by 412 to 18,906 households.
Average monthly usage was 734 kWh, compared
with 761 kWh in Q3 2023. The tariff stays at
14.27 cents per kWh until 31 March 2025, with
a fixed charge of $11.50 per month and a
rural surcharge of 0.85 cents per kWh.'
  t "$TIMES_B" 10 $INK 200 700 'Board decisions'
  t "$TIMES" 10 $INK 200 770 'Resolution 2024-19 approved the purchase of transformer T-4410 for $186,450.
Resolution 2024-20 set the patronage refund at 2.1%, payable on 15 December 2024.'
  t "$COURIER" 9 $INK 200 920 'Meter class   Count    kWh (000)   Share
Residential   17,402   38,114.6    71.9%
Commercial     1,377   12,086.3    22.8%
Industrial       127    2,809.1     5.3%'
  t "$ARIAL" 8 $INK 200 1150 'Annual meeting: Saturday, 22 March 2025, 10:00, Hall B, 1020 Mill Road. Proxy forms due by 14 March.'
  finish mixed_columns 0
}

page_tiny_fields() { # tiny isolated fields
  reset_page
  t "$ARIAL_B" 12 $INK 200 180 'Form 27-B Claim'
  t "$ARIAL" 9 $INK 200 380 'Total:'
  t "$ARIAL" 9 $INK 900 380 '$12.00'
  t "$ARIAL" 9 $INK 1600 380 'Ref 0042'
  t "$TIMES" 10 $INK 200 600 'Qty 3'
  t "$TIMES" 10 $INK 900 600 'Date 07/08/24'
  t "$TIMES" 10 $INK 1600 600 'Box 14'
  t "$COURIER" 9 $INK 200 820 'SSN ***-**-4821'
  t "$COURIER" 9 $INK 1200 820 'No. 17'
  t "$VERDANA" 8 $INK 200 1040 'Paid $1,005.60'
  t "$VERDANA" 8 $INK 1200 1040 'Code K-1'
  t "$GEORGIA" 9 $INK 200 1260 'Rate 3.5%'
  t "$GEORGIA" 9 $INK 900 1260 'Due 2025-01-15'
  t "$GEORGIA" 9 $INK 1600 1260 '#00071'
  t "$ARIAL" 7 $INK 200 1480 'Line 4a'
  t "$ARIAL" 7 $INK 900 1480 '0.07'
  t "$ARIAL" 7 $INK 1600 1480 '-$3.20'
  t "$TIMES" 8 $INK 200 1700 'Signature on file'
  t "$TIMES" 8 $INK 1600 1700 'Page 1/2'
  finish tiny_fields 0
}

page_dense_table() { # dense 7 pt currency table
  reset_page
  t "$ARIAL_B" 11 $INK 200 180 'Portfolio Holdings at 31 December 2024'
  d "$ARIAL_B" 7 $INK 200 330 'Security'; dr "$ARIAL_B" 7 $INK 1250 330 'Units'; dr "$ARIAL_B" 7 $INK 1600 330 'Price'; dr "$ARIAL_B" 7 $INK 2000 330 'Value'; dr "$ARIAL_B" 7 $INK 2340 330 'Weight'
  tr_ 'Security Units Price Value Weight'
  local rows=(
'Northern Rail 4.25% 2031|12,000|98.415|11,809.80|3.12%'
'Harbour Energy ord.|3,450|17.06|58,857.00|15.55%'
'Westfield Water 2.875% 2029|25,000|94.720|23,680.00|6.26%'
'Atlas Index Fund class C|1,108.442|52.3381|58,014.68|15.33%'
'Pinecrest Foods ord.|780|41.99|32,752.20|8.65%'
'Treasury 1.125% 2027|40,000|93.088|37,235.20|9.84%'
'Blue Mesa Mining ord.|9,600|2.315|22,224.00|5.87%'
'Cobalt Health ADR|215|188.40|40,506.00|10.70%'
'Global Bond Fund class I|2,904.17|10.0412|29,161.35|7.70%'
'Cash, sterling|1|64,224.91|64,224.91|16.97%'
)
  local y=380 r parts
  for r in $rows; do parts=(${(s:|:)r})
    d "$ARIAL" 7 $INK 200 $y "${parts[1]}"; dr "$ARIAL" 7 $INK 1250 $y "${parts[2]}"; dr "$ARIAL" 7 $INK 1600 $y "${parts[3]}"; dr "$ARIAL" 7 $INK 2000 $y "${parts[4]}"; dr "$ARIAL" 7 $INK 2340 $y "${parts[5]}"
    tr_ "${parts[1]} ${parts[2]} ${parts[3]} ${parts[4]} ${parts[5]}"; y=$((y + 40)); done
  y=$((y + 30))
  d "$ARIAL_B" 7 $INK 200 $y 'Total'; dr "$ARIAL_B" 7 $INK 2000 $y '378,465.14'; dr "$ARIAL_B" 7 $INK 2340 $y '100.00%'; tr_ 'Total 378,465.14 100.00%'
  t "$TIMES" 7 $INK 200 $((y + 90)) 'Prices are closing mid-market prices. Bond prices are per 100 nominal and exclude accrued interest of 1,482.66.
Weights may not sum to 100.00% because of rounding. Custodian account 77-01945-3, portfolio code PH-2207.'
  finish dense_table 0
}

page_blank_footer() { # mostly blank page, 6 pt footer at the bottom
  reset_page
  t "$ARIAL_B" 12 $INK 200 180 'Notice of Change of Address'
  t "$ARIAL" 9 $INK 200 330 'Your mailing address for account 7719-0042-118 was changed on 2024-12-02.
If you did not request this change, call 1-800-555-0163 within 10 days.'
  t "$ARIAL" 6 $INK 200 3120 'Form AC-12 (rev. 04/2024). Notice no. 000918-44. Retain for 7 years. Customer ID 00451877.'
  t "$ARIAL" 6 $INK 2050 3200 'Page 1 of 1'
  finish blank_footer 0
}

page_margin_stamp() { # faint stamp and rotated margin note
  reset_page
  t "$TIMES_B" 13 $INK 300 200 'Statement of Claim Received'
  t "$TIMES" 10 $INK 300 360 'We acknowledge receipt of claim 2024-CL-07731 for $3,418.25 dated 29 November 2024.
The adjuster assigned is K. Abernathy-Moss, extension 4417. A decision is expected
within 21 business days. Please keep this notice with your policy documents.'
  t "$TIMES" 10 $INK 300 620 'Policy HM-118-40327 remains in force. Deductible applied: $500.00.'
  pend=(); add -gravity NorthWest -font "$ARIAL_B" -pointsize 16 -fill '#b8b8b8' -annotate 8x8+1600+900 'RECEIVED 12 DEC 2024'; tr_ 'RECEIVED 12 DEC 2024'
  pend=(); add -gravity NorthWest -font "$ARIAL" -pointsize 8 -fill '#555555' -annotate 270x270+120+1500 'Filed 2024-12-14 by J.M. box 0457'; tr_ 'Filed 2024-12-14 by J.M. box 0457'
  finish margin_stamp 0
}

page_fine_5pt() { # 5 and 5.5 pt fine print with digits
  reset_page
  t "$ARIAL_B" 12 $INK 200 180 'Schedule of Charges, Supplement 3'
  t "$ARIAL" 5.5 $INK 200 320 'Account 6011-0091-4472-3385 Statement 2024-10-31 Balance 4,318.07 Minimum due 87.00 Due 2024-11-25
Purchase APR 22.49% Cash APR 27.99% Penalty APR 29.99% Daily periodic rate 0.06161% Credit limit 12,500.00'
  t "$TIMES" 5 $INK 200 460 'Interest is charged from the transaction date on cash advances. A fee of 5% (minimum $10.00) applies to each cash
advance and balance transfer. Foreign transactions carry a fee of 3% of the converted amount. Late payment fee up to $41.00;
returned payment fee up to $30.00. Disputes must be sent to PO Box 30418, Salt Lake City UT 84130-0418 within 60 days.'
  t "$ARIAL" 5 $INK 200 640 'Reference 88071-2264-0093 | Batch 4471 | Cycle 31 | Printed 11/01/2024 05:12'
  finish fine_5pt 0
}

page_paragraph_gaps() { # paragraphs separated by tall gaps
  reset_page
  t "$GEORGIA" 13 $INK 250 200 'Annual Notice to Residents'
  t "$GEORGIA" 10 $INK 250 420 'The water main on Elm Street will be replaced between 3 March and 18 April 2025.
Supply may be interrupted for up to 4 hours on working days.'
  t "$GEORGIA" 10 $INK 250 900 'Residents of numbers 12 to 86 will receive a temporary connection.
Please do not drink from outdoor taps during the work.'
  t "$GEORGIA" 10 $INK 250 1060 'Questions may be sent to works@example.org or by phone to 555-0142.'
  t "$GEORGIA" 10 $INK 250 1700 'Yours faithfully,'
  t "$GEORGIA" 10 $INK 250 2100 'D. Okonkwo-Reyes
Director of Public Works'
  finish paragraph_gaps 0
}

page_page_letter() { # typed letter with a two-column head
  reset_page
  t "$ARIAL_B" 16 $INK 250 260 'Harbourview Mutual Insurance'
  t "$ARIAL" 10 $INK 250 330 '41 Quayside Road
Portsmouth, NH 03801
Telephone (603) 555-0142'
  t "$ARIAL" 10 $INK 1600 330 'Policy number: HV-208-77341
Claim reference: C-4471-B
Date: 14 March 2025'
  t "$GEORGIA" 11 $INK 250 700 'Ms. Eleanor Pryce
19 Linden Avenue
Concord, NH 03301'
  t "$GEORGIA_B" 11 $INK 250 1000 'Re: Renewal of your household contents policy'
  t "$GEORGIA" 11 $INK 250 1120 'Dear Ms. Pryce,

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
Renewals Manager'
  finish page_letter 0
}

page_page_dense() { # four long paragraphs of 9 pt type
  reset_page
  local DENSE='The committee met on the second Tuesday of the month to consider the annual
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
  t "$GEORGIA_B" 14 $INK 250 250 'Minutes of the Library Committee'
  t "$GEORGIA" 9 $INK 250 400 "$DENSE

$DENSE

$DENSE

$DENSE"
  finish page_dense 0
}

page_page_codes() { # form with masked identifiers and short codes
  reset_page
  t "$ARIAL_B" 14 $INK 250 250 'Partner Statement - Schedule K-1 Summary'
  t "$ARIAL" 10 $INK 250 420 'Tax year 2024          Form 1065          Copy B for partner'
  raw -stroke "$INK" -strokewidth 3 -fill none -draw 'rectangle 250,500 2295,1500' -stroke none
  t "$COURIER" 11 $INK 300 600 'Partner identifying number:   ***-**-5336
Partnership EIN:              84-2917063
Partner name:                 J. R. Whitcombe
Box 1  Ordinary income:       12,408
Box 5  Interest income:          317
Box 9a Net long-term gain:     2,960
Box 19 Distributions:  A      15,000
Box 20 Other info:     Z      *
Account no.:                  ****-****-****-7781
Reference:                    K-1/2024/0093-B'
  t "$ARIAL" 10 $INK 250 1700 'Keep this statement with your records. Report the amounts above on your
individual return as shown in the partner instructions for Schedule K-1.
Questions about this statement: call 1-800-555-0199, extension 4.'
  finish page_codes 0
}

page_page_small() { # 8 pt serif terms and conditions
  reset_page
  t "$GEORGIA_B" 10 $INK 250 250 'General Conditions of Carriage'
  t "$GEORGIA" 8 $INK 250 360 '1. These conditions apply to every consignment accepted by Fenwick & Lowe Freight Ltd from 1 June 2024. A consignment is accepted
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
220 Mill Street, Burlington, VT 05401, quoting the consignment number shown on the collection note (for example FL-0042-77193).'
  finish page_small 0
}

page_page_table() { # ruled table of numbers, monospaced figures
  reset_page
  t "$ARIAL_B" 14 $INK 250 250 'Meridian Water Cooperative - Statement of Account'
  t "$ARIAL" 10 $INK 250 400 'Member: T. Okonkwo-Hale          Member no. 30-4417          Period: January to December 2024'
  raw -stroke "$INK" -strokewidth 3 -fill none -draw 'rectangle 250,520 2295,1560' \
    -draw 'line 250,610 2295,610' -draw 'line 250,1450 2295,1450' \
    -draw 'line 700,520 700,1560' -draw 'line 1100,520 1100,1560' -draw 'line 1500,520 1500,1560' -draw 'line 1900,520 1900,1560' \
    -stroke none
  d "$ARIAL_B" 10 $INK 290 585 'Month'; d "$ARIAL_B" 10 $INK 740 585 'Meter read'; d "$ARIAL_B" 10 $INK 1140 585 'Usage (kL)'
  d "$ARIAL_B" 10 $INK 1540 585 'Rate ($/kL)'; d "$ARIAL_B" 10 $INK 1940 585 'Charge ($)'
  tr_ 'Month Meter read Usage (kL) Rate ($/kL) Charge ($)'
  local months=(January February March April May June July August September October November December)
  local reads=(10,482 10,495 10,507 10,521 10,538 10,557 10,579 10,600 10,618 10,633 10,645 10,658)
  local use=(14 13 12 14 17 19 22 21 18 15 12 13)
  local rate=(3.215 3.215 3.215 3.215 3.215 3.215 3.340 3.340 3.340 3.340 3.340 3.340)
  local chg=(45.01 41.80 38.58 45.01 54.66 61.09 73.48 70.14 60.12 50.10 40.08 43.42)
  local i y=640
  for (( i = 1; i <= 12; i++ )); do
    d "$COURIER" 10 $INK 290 $y "$months[i]"; dr "$COURIER" 10 $INK 1060 $y "$reads[i]"; dr "$COURIER" 10 $INK 1460 $y "$use[i]"
    dr "$COURIER" 10 $INK 1860 $y "$rate[i]"; dr "$COURIER" 10 $INK 2255 $y "$chg[i]"
    tr_ "$months[i] $reads[i] $use[i] $rate[i] $chg[i]"
    y=$((y + 51))
  done
  d "$ARIAL_B" 10 $INK 290 1490 'Total'; dr "$COURIER" 10 $INK 1460 1490 '190'; dr "$COURIER" 10 $INK 2255 1490 '623.49'
  tr_ 'Total 190 623.49'
  t "$ARIAL" 10 $INK 250 1720 'Payments received: $600.00 on 15 January 2025. Balance carried forward: $23.49.
Rates changed on 1 July 2024 by resolution 2024-07 of the board.'
  finish page_table 0
}

page_page_ids() { # masked numbers, short codes, dates and amounts
  reset_page
  t "$ARIAL_B" 14 $INK 250 250 'Account Verification Summary'
  t "$COURIER" 11 $INK 250 420 'Taxpayer SSN:          ***-**-5336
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
Confirmation code:     7Q4-X18-KM2'
  t "$ARIAL" 10 $INK 250 1420 'Partners receive their K-1 by March 15. Amounts over $10,000.00 are reported on line 6b.'
  finish page_ids 0
}

page_receipt_narrow() { # 80 mm till receipt scanned on a wider page: narrow column, 8 pt monospace
  reset_page
  # scanner background (light grey) around a paper strip x 800..1745, y 380..2100
  bg=(-fill '#e4e4e4' -draw 'rectangle 0,0 2544,3327' -fill '#fefdf9' -draw 'rectangle 800,380 1745,2100')
  local X=860 y=450 L
  t "$COURIER" 9 $INK $X $y '     CORNER MARKET FOODS
   2210 Commerce Parkway
   Halifax NS  902-555-0187'
  y=$((y + 200))
  t "$COURIER" 8 $INK $X $y '--------------------------------------
Store 0042  Reg 03  Cashier 0318
2024-11-29 14:07    Trans 008817
--------------------------------------'
  y=$((y + 230))
  local items=('MILK 2PCT 4L|1|6.49' 'WHOLE WHEAT BREAD|2|7.98' 'BANANAS 1.382 kg @ 1.74|1|2.40' 'EGGS LARGE DOZEN|1|4.29' 'COFFEE BEANS 900G|1|18.99' 'DISH SOAP 740ML|2|7.58' 'CHEDDAR OLD 400G|1|8.49' 'TOMATOES 0.912 kg @ 4.39|1|4.00')
  local it parts block=''
  for it in $items; do
    parts=(${(s:|:)it})
    block+=$(printf '%-24s %3s %9s' "${parts[1]}" "${parts[2]}" "${parts[3]}")$'\n'
  done
  t "$COURIER" 8 $INK $X $y "${block%$'\n'}"
  y=$((y + 8 * 42 + 70))
  t "$COURIER" 8 $INK $X $y "$(printf '%-24s %13s\n%-24s %13s\n%-24s %13s' 'SUBTOTAL' '60.22' 'HST 13%' '3.12' 'TOTAL' '63.34')"
  y=$((y + 3 * 42 + 70))
  t "$COURIER" 8 $INK $X $y 'VISA ************1234
AUTH 774120   REF 00042-0881-7
APPROVED   CHIP   AID A0000000031010'
  y=$((y + 3 * 42 + 70))
  t "$COURIER" 8 $INK $X $y 'Thank you for shopping with us.
Returns within 14 days with receipt.
GST/HST reg. 81273 4409 RT0001'
  finish receipt_narrow 0
}

for p in "$@"; do page_$p; done
