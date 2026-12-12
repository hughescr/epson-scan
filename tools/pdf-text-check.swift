// Check a PDF's text layer with Apple's own engine (PDFKit), the one Preview uses.
//
// Usage: swift tools/pdf-text-check.swift [--quiet] FILE.pdf [EXPECTED.json]
//
// For each page prints the size in points and PDFKit's extracted string. With
// EXPECTED.json (written next to the PDF by `examples/sample_pdf.rs`) it runs
// three checks and prints a summary of each:
//
// 1. Words. Finds every expected word in the page string, in order, and prints
//    the string PDFKit selects for it, the selection bounds, and the largest
//    edge difference from the expected box.
// 2. Line selection (the owner's gesture in Preview). For every line, drags
//    from a point inside the first character of the first word to a point
//    inside the last character of the last word with
//    `PDFPage.selection(from:to:)`. The selected string must equal the line's
//    words in order, single-spaced, and nothing else (leading and trailing
//    whitespace and newlines are trimmed before comparing). For every pair of
//    lines in the same vertical band but different columns, a selection inside
//    one must contain no word that only the other line has.
// 3. Row spans. For lines that share a printed row without a column gap (for
//    example "PHILADELPHIA PA" and "0 19255", which Vision reports as two
//    lines), a drag from the first word of the left line to the last word of
//    the right line must select both lines' words in order, single-spaced.
//
// EXPECTED.json: { "pages": [ { "width_pt", "height_pt", "dpi",
//   "lines": [ { "words": [ { "text", "x", "y", "w", "h" } ] } ] } ] }
// Word boxes are image pixels, origin top-left; points = pixels * 72 / dpi.
//
// Options: --quiet leaves out the per-word lines (summaries and failures are
// still printed).
//
// Exit status: 0 if every word and every selection matched exactly, 1 if not,
// 2 on a usage or load error.
import Foundation
import PDFKit

func fail(_ message: String, code: Int32 = 2) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(code)
}

var args = Array(CommandLine.arguments.dropFirst())
let quiet = args.contains("--quiet")
args.removeAll { $0 == "--quiet" }
guard args.count == 1 || args.count == 2 else {
    fail("usage: swift pdf-text-check.swift [--quiet] FILE.pdf [EXPECTED.json]")
}
guard let document = PDFDocument(url: URL(fileURLWithPath: args[0])) else {
    fail("cannot open \(args[0]) as a PDF")
}

var expectedPages: [[String: Any]] = []
if args.count == 2 {
    guard let data = FileManager.default.contents(atPath: args[1]),
          let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let pages = json["pages"] as? [[String: Any]] else {
        fail("cannot read expected words from \(args[1])")
    }
    expectedPages = pages
    if pages.count != document.pageCount {
        fail("expected \(pages.count) pages, PDFKit sees \(document.pageCount)", code: 1)
    }
}

func number(_ value: Any?) -> Double { (value as? NSNumber)?.doubleValue ?? 0 }

struct ExpectedWord {
    let text: String
    let rect: CGRect  // page points, origin bottom-left
}

struct ExpectedLine {
    let index: Int
    let words: [ExpectedWord]
    var text: String { words.map { $0.text }.joined(separator: " ") }
    var rect: CGRect { words.dropFirst().reduce(words[0].rect) { $0.union($1.rect) } }
    // `PDFPage.selection(from:to:)` takes the characters whose boxes lie
    // between the two points, and a character whose left edge is more than
    // about a fifth of its width to the left of the start point is left out
    // (measured: a drag that starts a quarter of the way into "Dear" selects
    // "ear"). So the gesture starts 5% of a character width inside the left
    // edge of the first word and ends 5% inside the right edge of the last.
    // A line whose words run right to left (the first word is right of the
    // last) is dragged from the right edge of its first word to the left edge
    // of its last.
    static let inset = 0.05
    var rightToLeft: Bool { words.count > 1 && words[0].rect.minX > words[words.count - 1].rect.minX }
    /// A point inside the first character of the first word, near the edge
    /// where the line starts.
    var startPoint: CGPoint {
        let r = words[0].rect
        let n = Double(max(words[0].text.count, 1))
        let inset = ExpectedLine.inset * r.width / n
        return CGPoint(x: rightToLeft ? r.maxX - inset : r.minX + inset, y: r.midY)
    }
    /// A point inside the last character of the last word, near the edge
    /// where the line ends.
    var endPoint: CGPoint {
        let r = words[words.count - 1].rect
        let n = Double(max(words[words.count - 1].text.count, 1))
        let inset = ExpectedLine.inset * r.width / n
        return CGPoint(x: rightToLeft ? r.minX + inset : r.maxX - inset, y: r.midY)
    }
}

func expectedLines(_ page: [String: Any]) -> [ExpectedLine] {
    let scale = 72.0 / number(page["dpi"])
    let pageHeight = number(page["height_pt"])
    var lines: [ExpectedLine] = []
    for (index, line) in (page["lines"] as? [[String: Any]] ?? []).enumerated() {
        let words = (line["words"] as? [[String: Any]] ?? []).map { word in
            ExpectedWord(
                text: word["text"] as? String ?? "",
                rect: CGRect(
                    x: number(word["x"]) * scale,
                    y: pageHeight - (number(word["y"]) + number(word["h"])) * scale,
                    width: number(word["w"]) * scale,
                    height: number(word["h"]) * scale))
        }
        if !words.isEmpty { lines.append(ExpectedLine(index: index, words: words)) }
    }
    return lines
}

func trimmed(_ s: String) -> String { s.trimmingCharacters(in: .whitespacesAndNewlines) }

func selected(_ page: PDFPage, from: CGPoint, to: CGPoint) -> String {
    trimmed(page.selection(from: from, to: to)?.string ?? "")
}

var mismatches = 0
var notFound = 0
var maxError = 0.0
var wordsChecked = 0
var errors: [Double] = []
var centreErrors: [Double] = []
var centreOutside = 0
var stretchedCount = 0

var linesChecked = 0
var linesFailed = 0
var lineFailures: [String] = []
var pairsChecked = 0
var pairsFailed = 0
var pairFailures: [String] = []
var rowsChecked = 0
var rowsFailed = 0
var rowFailures: [String] = []

print("\(args[0]): \(document.pageCount) page(s)")
for index in 0..<document.pageCount {
    guard let page = document.page(at: index) else { fail("no page \(index + 1)") }
    let box = page.bounds(for: .mediaBox)
    let string = page.string ?? ""
    print("page \(index + 1): \(box.width) x \(box.height) pt, \(string.utf16.count) UTF-16 units")
    if args.count == 1 {
        print("  string: \(string.debugDescription)")
        continue
    }
    let expected = expectedPages[index]
    let lines = expectedLines(expected)
    let ns = string as NSString
    for word in lines.flatMap({ $0.words }) {
        let text = word.text
        let want = word.rect
        // PDFKit reorders text into its own reading order, so find every
        // occurrence of the word in the page string and take the one whose
        // selection lies closest to the expected box.
        var best: (selection: PDFSelection, bounds: CGRect, error: Double)? = nil
        var from = 0
        while from < ns.length {
            let found = ns.range(of: text, options: [], range: NSRange(location: from, length: ns.length - from))
            if found.location == NSNotFound { break }
            from = found.location + max(found.length, 1)
            guard let selection = page.selection(for: found) else { continue }
            let bounds = selection.bounds(for: page)
            let error = max(
                abs(bounds.minX - want.minX), abs(bounds.maxX - want.maxX),
                abs(bounds.minY - want.minY), abs(bounds.maxY - want.maxY))
            if best == nil || error < best!.error { best = (selection, bounds, error) }
        }
        guard let (selection, got, error) = best else {
            print("  NOT FOUND \(text.debugDescription)")
            notFound += 1
            continue
        }
        wordsChecked += 1
        let selectedText = selection.string ?? ""
        let centre = hypot(got.midX - want.midX, got.midY - want.midY)
        // PDFKit stretches a selection that ends (or starts) next to one of
        // its own line breaks over the neighbouring text on that line. That
        // is a quirk of selection(for:), not of the text layer, so such a
        // word is counted as "stretched" and left out of the position
        // statistics.
        let stretched = selectedText != text
            && (selectedText.hasPrefix(text + "\n") || selectedText.hasSuffix("\n" + text))
        let same = selectedText == text
        if stretched {
            stretchedCount += 1
        } else {
            if !same { mismatches += 1 }
            maxError = max(maxError, error)
            errors.append(error)
            centreErrors.append(centre)
            if !got.contains(CGPoint(x: want.midX, y: want.midY)) { centreOutside += 1 }
        }
        if !quiet || !same {
            print(String(format: "  %@ %@ bounds (%.2f, %.2f, %.2f, %.2f) want (%.2f, %.2f, %.2f, %.2f) edge err %.3f centre err %.3f",
                         same ? "ok  " : (stretched ? "STRETCHED" : "DIFF"), text.debugDescription,
                         got.minX, got.minY, got.maxX, got.maxY,
                         want.minX, want.minY, want.maxX, want.maxY, error, centre))
        }
        if !same { print("      PDFKit selected \(selectedText.debugDescription)") }
    }

    // Line selection: the owner's drag from the first word to the last.
    for line in lines {
        linesChecked += 1
        let got = selected(page, from: line.startPoint, to: line.endPoint)
        if got != line.text {
            linesFailed += 1
            lineFailures.append("page \(index + 1) line \(line.index): want \(line.text.debugDescription), PDFKit returned \(got.debugDescription)")
        }
    }

    // Same vertical band: the boxes overlap vertically by at least a third of
    // the shorter line. Different columns: a horizontal gap of at least three
    // line heights. Closer than that, the two are one printed row.
    for (i, a) in lines.enumerated() {
        for b in lines[(i + 1)...] {
            let ra = a.rect, rb = b.rect
            let overlap = min(ra.maxY, rb.maxY) - max(ra.minY, rb.minY)
            guard overlap >= min(ra.height, rb.height) / 3 else { continue }
            let (left, right) = ra.minX <= rb.minX ? (a, b) : (b, a)
            let gap = right.rect.minX - left.rect.maxX
            let columnGap = 3 * max(ra.height, rb.height)
            if gap >= columnGap {
                pairsChecked += 1
                for (inside, other) in [(a, b), (b, a)] {
                    let own = Set(inside.words.map { $0.text })
                    let foreign = Set(other.words.map { $0.text }).subtracting(own)
                    let got = selected(page, from: inside.startPoint, to: inside.endPoint)
                    let leaked = got.split(whereSeparator: { $0.isWhitespace }).map(String.init).filter { foreign.contains($0) }
                    if !leaked.isEmpty {
                        pairsFailed += 1
                        pairFailures.append("page \(index + 1) line \(inside.index) beside line \(other.index): selection \(got.debugDescription) contains \(leaked)")
                    }
                }
            } else if gap >= 0 {
                rowsChecked += 1
                let want = left.text + " " + right.text
                let got = selected(page, from: left.startPoint, to: right.endPoint)
                if got != want {
                    rowsFailed += 1
                    rowFailures.append("page \(index + 1) lines \(left.index)+\(right.index): want \(want.debugDescription), PDFKit returned \(got.debugDescription)")
                }
            }
        }
    }
}
if args.count == 2 {
    func median(_ values: [Double]) -> Double {
        values.isEmpty ? 0 : values.sorted()[values.count / 2]
    }
    print(String(format: "summary: %d words located, %d not found, %d strings differ, %d stretched by PDFKit across a line break (excluded from the position statistics)",
                 wordsChecked, notFound, mismatches, stretchedCount))
    print(String(format: "  edge error (largest of the 4 edge differences): median %.3f pt, max %.3f pt", median(errors), maxError))
    print(String(format: "  centre error: median %.3f pt, max %.3f pt; expected centre outside the selection: %d",
                 median(centreErrors), centreErrors.max() ?? 0, centreOutside))
    print("line selection: \(linesChecked - linesFailed) pass, \(linesFailed) fail of \(linesChecked) lines")
    lineFailures.forEach { print("  FAIL \($0)") }
    print("column separation: \(pairsChecked) column pairs checked, \(pairsFailed) selection(s) leaked words from the other column")
    pairFailures.forEach { print("  FAIL \($0)") }
    print("row spans: \(rowsChecked - rowsFailed) pass, \(rowsFailed) fail of \(rowsChecked) same-row line pairs")
    rowFailures.forEach { print("  FAIL \($0)") }
    let ok = mismatches == 0 && notFound == 0 && linesFailed == 0 && pairsFailed == 0 && rowsFailed == 0
    exit(ok ? 0 : 1)
}
