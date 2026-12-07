#!/bin/sh
# Renders the SYNTHETIC accuracy set for the vision-reduction evidence:
# block crops at 300 dpi scale from known ground-truth text (no real
# documents). Each crop is rendered line by line (ImageMagick label:, then
# appended), so the same text can also be cut into pieces of at most N lines.
#
# Output (OUTDIR):
#   full/NAME.{png,jpg} + full/NAME.txt          whole blocks
#   split4/NAME.pK.{png,jpg} + split4/NAME.txt   pieces of <= 4 lines
#   split8/NAME.pK.{png,jpg} + split8/NAME.txt   pieces of <= 8 lines
# Rotation (degrees) and JPEG quality (0 = PNG) apply to blocks and pieces.
# Usage: render_accuracy.sh OUTDIR
set -eu
OUT=$1
F=/System/Library/Fonts/Supplemental
SERIF="$F/Times New Roman.ttf"
SERIF2="$F/Georgia.ttf"
SANS="$F/Arial.ttf"
SANS2="$F/Verdana.ttf"
MONO="$F/Courier New.ttf"
MONO2="$F/Andale Mono.ttf"
[ -f "$SANS2" ] || SANS2="$SANS"
mkdir -p "$OUT/full" "$OUT/split4" "$OUT/split8" "$OUT/tmp"

# assemble OUTFILE ROT Q LINEFILES...: stack line images, pad, rotate, encode.
assemble() {
  o=$1; rot=$2; q=$3; shift 3
  magick -background white "$@" -gravity West -append -bordercolor white -border 16x12 \
    -rotate "$rot" -colorspace sRGB -type TrueColor -depth 8 "$OUT/tmp/a.png"
  if [ "$q" -gt 0 ]; then
    magick "$OUT/tmp/a.png" -quality "$q" "$o.jpg"
  else
    magick "$OUT/tmp/a.png" -define png:color-type=2 "$o.png"
  fi
}

# crop NAME FONT PT ROT Q, ground-truth lines on stdin.
crop() {
  name=$1; font=$2; pt=$3; rot=$4; q=$5
  rm -f "$OUT"/tmp/l*.png
  i=0
  : > "$OUT/full/$name.txt"
  while IFS= read -r line; do
    printf '%s\n' "$line" >> "$OUT/full/$name.txt"
    # label: treats a leading '@' as a file and '\' specially; the texts avoid both.
    magick -density 300 -background white -fill black -font "$font" -pointsize "$pt" \
      label:"$line" -bordercolor white -border 0x6 "$OUT/tmp/l$(printf %03d $i).png"
    i=$((i + 1))
  done
  set -- "$OUT"/tmp/l*.png
  assemble "$OUT/full/$name" "$rot" "$q" "$@"
  for n in 4 8; do
    cp "$OUT/full/$name.txt" "$OUT/split$n/$name.txt"
    k=0
    while [ $# -gt 0 ]; do
      piece=""
      c=0
      while [ $# -gt 0 ] && [ $c -lt $n ]; do piece="$piece $1"; shift; c=$((c + 1)); done
      # shellcheck disable=SC2086
      assemble "$OUT/split$n/$name.p$k" "$rot" "$q" $piece
      k=$((k + 1))
    done
    set -- "$OUT"/tmp/l*.png
  done
}

# ---- Body paragraphs: 8, 10, 12 pt x serif, sans, monospace.
crop para_serif_8 "$SERIF" 8 0 0 <<'EOF'
The Company reserves the right to amend these terms at any time by giving
written notice to the account holder at the most recent address on file.
Any amendment takes effect thirty days after the notice is mailed, unless
the account holder closes the account before that date. Interest accrues
daily on the outstanding balance at the annual rate shown on the front of
this statement, and is charged to the account on the last business day of
each billing cycle. Payments received after 5:00 p.m. are credited on the
next business day.
EOF
crop para_serif_10 "$SERIF" 10 0 0 <<'EOF'
Thank you for your letter of March 3, 2024. We have reviewed your
account and applied the payment of $1,284.50 to the balance due.
The remaining balance of $312.75 will appear on your next statement.
Please keep this notice for your records; no further action is
required unless the amounts shown below are incorrect.
EOF
crop para_serif_12 "$SERIF2" 12 0 0 <<'EOF'
Dear Mr. Alvarez,
We are pleased to confirm that your application for
the home improvement loan has been approved in the
amount of $25,000.00 at a fixed rate of 6.25 percent.
The first payment of $486.22 is due on May 1, 2024.
EOF
crop para_sans_8 "$SANS" 8 0 0 <<'EOF'
Important tax information: this form is furnished to the Internal Revenue
Service. If you are required to file a return, a negligence penalty or other
sanction may be imposed on you if this income is taxable and the IRS
determines that it has not been reported. Keep this copy for your records.
Box 1 shows ordinary dividends; box 2a shows total capital gain distributions;
box 4 shows backup withholding. Report the amount in box 4 on your return
as tax withheld. Corrected forms are issued only when an amount changes.
Contact the payer if you believe the information shown here is incorrect.
Account holders outside the United States should consult a tax adviser.
EOF
crop para_sans_10 "$SANS2" 10 1.5 0 <<'EOF'
Your monthly service charge has been waived because your
average daily balance exceeded $1,500.00 during this cycle.
To continue to qualify, maintain the minimum balance or
set up a recurring direct deposit of at least $500.00.
Questions? Call us at 1-800-555-0142, 24 hours a day.
EOF
crop para_sans_12 "$SANS" 12 0 50 <<'EOF'
Please return the enclosed form by June 15
so that we can update your beneficiary records.
Forms received after that date will be processed
in the next quarterly cycle.
EOF
crop para_mono_8 "$MONO" 8 0 0 <<'EOF'
DATE       DESCRIPTION                        AMOUNT     BALANCE
01/03/24   OPENING BALANCE                                 2,104.18
01/05/24   CHECK 1042                        -150.00      1,954.18
01/09/24   DIRECT DEPOSIT PAYROLL           2,318.44      4,272.62
01/12/24   ATM WITHDRAWAL 0042 MAIN ST       -200.00      4,072.62
01/18/24   ONLINE TRANSFER TO SAVINGS        -500.00      3,572.62
01/22/24   DEBIT CARD PURCHASE GROCERY        -87.31      3,485.31
01/31/24   INTEREST PAID                        0.42      3,485.73
EOF
crop para_mono_10 "$MONO2" 10 -1 50 <<'EOF'
Policy number   HX-2207-5531-0
Insured         Jordan P. Whitfield
Effective       07/01/2024 to 07/01/2025
Premium due     $1,146.00 annually
Agent code      K-1 / 0O-77
EOF
crop para_mono_12 "$MONO" 12 0 0 <<'EOF'
ORDER CONFIRMATION
Item 4471-B  Qty 2  $19.99
Item 0O18-C  Qty 1  $104.50
Shipping           $7.95
TOTAL            $152.43
EOF
# Tall blocks (9-14 lines) where splitting into 4- or 8-line pieces matters.
crop tall_serif_10 "$SERIF" 10 0 0 <<'EOF'
The annual meeting of shareholders will be held on Thursday,
April 25, 2024, at 10:00 a.m. local time at the Company's
headquarters, 1200 Market Street, Springfield, Illinois.
At the meeting, shareholders will be asked to elect nine
directors, to ratify the appointment of the independent
registered public accounting firm for 2024, to approve,
on an advisory basis, the compensation of the named
executive officers, and to transact any other business
that may properly come before the meeting. Shareholders
of record at the close of business on February 28, 2024
are entitled to vote. Your vote is important; please
vote by telephone, online, or by returning the proxy card.
EOF
crop tall_sans_8 "$SANS" 8 1.5 50 <<'EOF'
Privacy notice. We collect nonpublic personal information about you from
applications and other forms, such as your name, address, Social Security
number, assets and income; from your transactions with us, such as account
balances, payment history and account activity; and from consumer reporting
agencies, such as your credit history. We do not disclose any nonpublic
personal information about our customers or former customers to anyone,
except as permitted by law. We restrict access to nonpublic personal
information to employees who need it to provide products or services to
you. We maintain physical, electronic and procedural safeguards that
comply with federal standards to guard your nonpublic personal information.
If you have questions about this notice, write to the Privacy Office,
P.O. Box 7710, Springfield, IL 62791-7710, or call 1-800-555-0199.
Effective date: January 1, 2024. Form PN-2024-01 (rev. 11/2023).
EOF
crop tall_mono_10 "$MONO" 10 0 0 <<'EOF'
INVOICE INV-2024-00117      PO# 0O1I-77
Bill to: Harbor Supply Co.
         44 Wharf Road, Unit 3
         Portland, ME 04101
Qty  Item       Description          Amount
10   HX-114     Bracket, steel        111.00
 4   HX-200     Hinge, brass           47.96
 1   SV-7       Service call           85.00
     Subtotal                         243.96
     Tax 5.5%                          13.42
     Total due                       $257.38
Terms: net 30. Late fee 1.5% per month.
EOF
crop tall_serif_12 "$SERIF2" 12 0 0 <<'EOF'
Notice of change in terms
Beginning with your statement
dated September 1, 2024, the
minimum payment will be the
greater of $35.00 or 2 percent
of the new balance, plus any
past due amount. All other
terms of your agreement
remain the same.
EOF
# ---- Single lines.
crop line_serif_12 "$SERIF" 12 0 0 <<'EOF'
The quick brown fox jumps over the lazy dog, then files Form 1040 on time.
EOF
crop line_sans_8 "$SANS" 8 0 0 <<'EOF'
Small print: rates are subject to change without notice. See reverse side for terms (rev. 07/2023).
EOF
crop line_georgia_10 "$SERIF2" 10 1.5 0 <<'EOF'
Received with thanks from Margaret O'Connell the sum of two hundred dollars.
EOF
crop line_mono_8 "$MONO" 8 0 50 <<'EOF'
REF 7Q-1107-OI0  BATCH 0001184  SEQ 00042  TRACE 071000013
EOF
crop line_verdana_12 "$SANS2" 12 0 0 <<'EOF'
Total amount due: $4,018.66
EOF
# ---- Address blocks.
crop addr_serif_10 "$SERIF" 10 0 0 <<'EOF'
Ms. Eleanor V. Hartley
2217 Oak Ridge Drive, Apt. 4B
Columbus, OH 43215-1104
EOF
crop addr_sans_12 "$SANS" 12 -1 0 <<'EOF'
Accounts Payable Department
Northfield Medical Group, LLC
P.O. Box 30117
Lansing, MI 48909
EOF
crop addr_mono_10 "$MONO" 10 0 50 <<'EOF'
JAMES R OKONKWO
1450 W 31ST ST UNIT 1102
CHICAGO IL 60608-4019
EOF
crop addr_georgia_8 "$SERIF2" 8 0 0 <<'EOF'
Return Service Requested
First Federal Savings Bank
100 Commerce Plaza, Suite 1200
Hartford, CT 06103
EOF
# ---- Codes, numbers and look-alike characters.
crop code_ssn_mono "$MONO" 10 0 0 <<'EOF'
SSN ***-**-5336
EOF
crop code_ssn_serif "$SERIF" 10 0 0 <<'EOF'
Recipient's TIN: ***-**-5336    Schedule K-1 (Form 1065)
EOF
crop code_ssn_sans_rot "$SANS" 10 1.5 50 <<'EOF'
Taxpayer ID ***-**-5336   Partner's share of income, K-1 line 14
EOF
crop code_card_sans "$SANS" 10 0 0 <<'EOF'
Card number **** **** **** 4821   Exp 09/27
EOF
crop code_acct16_mono "$MONO" 10 0 0 <<'EOF'
Account 4417 1234 5678 9113    Routing 071000013
EOF
crop code_dates_serif "$SERIF" 10 0 0 <<'EOF'
Statement date 03/14/2024   Due 04/08/2024   Period 2024-02-01 to 2024-02-29
EOF
crop code_amounts_mono "$MONO" 10 0 0 <<'EOF'
$1,284.50   $12,000.00   ($312.75)   $0.99   -$45.10
EOF
crop code_phone_sans "$SANS" 8 0 0 <<'EOF'
Phone (555) 014-2290   Fax 555.014.2291   Toll free 1-800-555-0142
EOF
crop code_lookalike_sans "$SANS" 10 0 0 <<'EOF'
ID Il1-O0O-lI1   Ref 10O1-IlO0   Code lllI1
EOF
crop code_lookalike_mono "$MONO" 10 1.5 0 <<'EOF'
Serial 0O0O-1lI1-O0l0   Lot I10O-7
EOF
crop code_masked_serif "$SERIF2" 10 0 50 <<'EOF'
Card ending in ****4821, account ***-***-0072, member since 2011
EOF
crop code_k1_mono "$MONO" 12 0 0 <<'EOF'
K-1   Box 14  Code A   $18,422
EOF
rm -rf "$OUT/tmp"
ls "$OUT/full" | grep -c txt
