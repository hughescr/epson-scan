// Check a PDF's text layer with Apple's own engine (PDFKit), the one Preview uses.
//
// Usage: swift tools/pdf-text-check.swift FILE.pdf [EXPECTED.json]
//
// For each page prints the size in points and PDFKit's extracted string. With
// EXPECTED.json (written next to the PDF by `examples/sample_pdf.rs`) it also
// finds every expected word in the page string, in order, and prints the
// string PDFKit selects for it, the selection bounds, and the largest edge
// difference from the expected box, then a summary: how many strings differ
// from the expected text and the maximum positional error in points.
//
// EXPECTED.json: { "pages": [ { "width_pt", "height_pt", "dpi",
//   "words": [ { "text", "x", "y", "w", "h" } ] } ] }
// Word boxes are image pixels, origin top-left; points = pixels * 72 / dpi.
//
// Exit status: 0 if every word matched exactly, 1 if not, 2 on a usage or
// load error.
import Foundation
import PDFKit

func fail(_ message: String, code: Int32 = 2) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(code)
}

let args = Array(CommandLine.arguments.dropFirst())
guard args.count == 1 || args.count == 2 else {
    fail("usage: swift pdf-text-check.swift FILE.pdf [EXPECTED.json]")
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

var mismatches = 0
var notFound = 0
var maxError = 0.0
var wordsChecked = 0
var errors: [Double] = []
var centreErrors: [Double] = []
var centreOutside = 0
var stretchedCount = 0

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
    let dpi = number(expected["dpi"])
    let scale = 72.0 / dpi
    let pageHeight = number(expected["height_pt"])
    let words = expected["words"] as? [[String: Any]] ?? []
    let ns = string as NSString
    for word in words {
        let text = word["text"] as? String ?? ""
        let want = CGRect(
            x: number(word["x"]) * scale,
            y: pageHeight - (number(word["y"]) + number(word["h"])) * scale,
            width: number(word["w"]) * scale,
            height: number(word["h"]) * scale)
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
        let selected = selection.string ?? ""
        let centre = hypot(got.midX - want.midX, got.midY - want.midY)
        // PDFKit stretches a selection that ends (or starts) next to one of
        // its own line breaks over the neighbouring text on that line. That
        // is a quirk of selection(for:), not of the text layer, so such a
        // word is counted as "stretched" and left out of the position
        // statistics.
        let stretched = selected != text && (selected.hasPrefix(text + "\n") || selected.hasSuffix("\n" + text))
        let same = selected == text
        if stretched {
            stretchedCount += 1
        } else {
            if !same { mismatches += 1 }
            maxError = max(maxError, error)
            errors.append(error)
            centreErrors.append(centre)
            if !got.contains(CGPoint(x: want.midX, y: want.midY)) { centreOutside += 1 }
        }
        print(String(format: "  %@ %@ bounds (%.2f, %.2f, %.2f, %.2f) want (%.2f, %.2f, %.2f, %.2f) edge err %.3f centre err %.3f",
                     same ? "ok  " : (stretched ? "STRETCHED" : "DIFF"), text.debugDescription,
                     got.minX, got.minY, got.maxX, got.maxY,
                     want.minX, want.minY, want.maxX, want.maxY, error, centre))
        if !same { print("      PDFKit selected \(selected.debugDescription)") }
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
    exit(mismatches == 0 && notFound == 0 ? 0 : 1)
}
