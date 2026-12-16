// scand-progress: the menu bar progress display of scand (GitHub issue #2).
//
// A short-lived accessory AppKit program, one per job: scand's job worker
// starts it when a job (or a document resumed at start-up) first has
// something to show, writes the job's progress to its standard input, and
// closes that input when the job ends. It shows ONE status item in the menu
// bar, whose shape names the stage (Scanning, Reading, Saving) and whose
// ordinary menu gives the stage, the count and the elapsed time, and removes
// it when the work ends. See src/progress/display.rs for the other side.
//
// Input: one JSON object per line, as src/progress/wire.rs defines it
// (version 1), for example
//   {"v":1,"gen":4,"seq":6,"kind":"live","stage":"reading",
//    "step":"recognising_text","pages":3,"elapsed_ms":38012,"step_ms":1200}
//   {"v":1,"gen":4,"seq":8,"kind":"live","stage":"saving",
//    "step":"building_pdf","pages":3,"elapsed_ms":46230,"result":"saved"}
// Typed fields only: no document name, path, title or text ever comes in.
// The words shown are this program's.
//
// Rules (issue #2, "Six rules for the helper"):
//   * The input is read off the main thread; pending updates are coalesced
//     (only the latest is applied), also while the menu is open.
//   * A line that is malformed, of another version or longer than 512 bytes
//     ends the display: the item is removed and the program exits (status 3).
//     A line of an older sequence or generation is dropped; nothing after the
//     result is shown.
//   * The end of input without a result removes the item at once, even with
//     the menu open. A received result with the menu open stays in place
//     until the menu closes or five seconds pass; with the menu closed the
//     item goes at once. SIGTERM (the next job) removes it at once too.
//   * No program name on or under the icon: the tooltip and the menu name
//     the stage only. The VoiceOver label is "scand progress".
//   * The symbol bounces continuously, with no delay, while work is
//     outstanding: macOS 15 and later, not with Reduce Motion. Otherwise it
//     is still.
//
// Flags (each without a display, for the tests):
//   --parse-only   print what each line on standard input would show, then
//                  exit (status 1 if the display would have ended on a bad
//                  line)
//   --self-test    check the parser, the texts and the rules
//
// Runs on macOS 14 and later; compiles with the macOS 15 SDK or later.

import AppKit
import Foundation

// MARK: - The input (pure)

enum Stage: String {
    // The words of src/progress/wire.rs, spelled out: they are the format.
    case scanning = "scanning"
    case reading = "reading"
    case saving = "saving"

    var title: String {
        switch self {
        case .scanning: return "Scanning"
        case .reading: return "Reading"
        case .saving: return "Saving"
        }
    }

    /// The symbol names to try, in order.
    var symbols: [String] {
        switch self {
        case .scanning: return ["scanner"]
        case .reading: return ["text.page.badge.magnifyingglass", "doc.text.magnifyingglass"]
        case .saving: return ["tray.and.arrow.down"]
        }
    }

    /// The text letter shown when no symbol resolves.
    var letter: String {
        switch self {
        case .scanning: return "S"
        case .reading: return "R"
        case .saving: return "P"
        }
    }
}

enum Step: String {
    case feeding = "feeding"
    case preparingPages = "preparing_pages"
    case countingSheets = "counting_sheets"
    case checkingBlanks = "checking_blanks"
    case recognisingText = "recognising_text"
    case choosingFilename = "choosing_filename"
    case buildingPdf = "building_pdf"

    var stage: Stage {
        switch self {
        case .feeding: return .scanning
        case .preparingPages, .countingSheets, .checkingBlanks, .recognisingText: return .reading
        case .choosingFilename, .buildingPdf: return .saving
        }
    }

    /// The menu's last row.
    var detail: String {
        switch self {
        case .feeding: return "Scanner Stop ends feeding; scanned pages may still become a PDF."
        case .preparingPages: return "Preparing pages"
        case .countingSheets: return "Counting sheets"
        case .checkingBlanks: return "Checking for blank pages"
        case .recognisingText: return "Recognising text"
        case .choosingFilename: return "Choosing a filename"
        case .buildingPdf: return "Building PDF"
        }
    }
}

enum Kind: String {
    case live = "live"
    case recovery = "recovery"
}

/// Why a job needs the owner's attention: the fixed facts of scand's
/// failure-only notices (src/notify.rs, `Attention::text`).
enum Attention: String, CaseIterable {
    case couldNotStart = "could_not_start"
    case incompletePdf = "incomplete_pdf"
    case allBlank = "all_blank"
    case keptNoPdf = "kept_no_pdf"
    case noPagesScanned = "no_pages_scanned"
    case didNotFinish = "did_not_finish"
    case interrupted = "interrupted"
    case paused = "paused"
    case quarantined = "quarantined"
    case serviceFailed = "service_failed"
    case visionDamaged = "vision_damaged"

    var text: String {
        switch self {
        case .couldNotStart: return "Could not start scan. Check the scanner and scand status."
        case .incompletePdf: return "Incomplete PDF saved. Check for missing pages."
        case .allBlank: return "No PDF saved. All pages were classified as blank."
        case .keptNoPdf: return "Pages kept; no PDF saved."
        case .noPagesScanned: return "No pages scanned."
        case .didNotFinish: return "Scan did not finish. Check scand status."
        case .interrupted: return "Scan interrupted. Check for a PDF before rescanning."
        case .paused: return "Processing paused until restart."
        case .quarantined: return "A scan was set aside after repeated failures. Check scand status."
        case .serviceFailed: return "The scanning service could not start. Check scand status."
        case .visionDamaged:
            return "Scans are refused: Apple Vision's text model is damaged. Run scand doctor --repair."
        }
    }
}

enum Outcome: Equatable {
    case saved
    case feederEmpty
    case paused
    case attention(Attention)

    var needsAttention: Bool {
        if case .attention = self { return true }
        return false
    }
}

enum Count: Equatable {
    case none
    case sheets(Int)
    case pages(Int)
}

struct Snapshot: Equatable {
    var generation: Int
    var sequence: Int
    var kind: Kind
    var step: Step
    var count: Count
    var elapsedMs: Int
    var stepMs: Int
    var outcome: Outcome?

    var stage: Stage { step.stage }
}

enum ParseFailure: Error, Equatable {
    case tooLong
    case notJSON
    case badVersion
    case unknownKey(String)
    case badField(String)
    case stageMismatch
}

/// The longest line, its newline excluded (src/progress/wire.rs, MAX_LINE).
let maxLineBytes = 511
/// The largest number a line carries (2^53 - 1).
let maxNumber = 9_007_199_254_740_991
let knownKeys: Set<String> = [
    "v", "gen", "seq", "kind", "stage", "step", "sheets", "pages", "elapsed_ms", "step_ms",
    "result", "attention",
]

func parseSnapshot(_ data: Data) -> Result<Snapshot, ParseFailure> {
    if data.count > maxLineBytes { return .failure(.tooLong) }
    guard let any = try? JSONSerialization.jsonObject(with: data),
          let object = any as? [String: Any] else { return .failure(.notJSON) }
    for key in object.keys where !knownKeys.contains(key) {
        return .failure(.unknownKey(String(key.prefix(32))))
    }
    /// A whole number from 0 to maxNumber (JSON true and false are refused).
    func number(_ key: String) -> Int? {
        guard let value = object[key] as? NSNumber,
              CFGetTypeID(value) != CFBooleanGetTypeID(),
              !CFNumberIsFloatType(value as CFNumber) else { return nil }
        let int = value.int64Value
        guard int >= 0, int <= Int64(maxNumber), NSNumber(value: int) == value else { return nil }
        return Int(int)
    }
    func word(_ key: String) -> String? { object[key] as? String }
    guard number("v") == 1 else { return .failure(.badVersion) }
    guard let generation = number("gen") else { return .failure(.badField("gen")) }
    guard let sequence = number("seq") else { return .failure(.badField("seq")) }
    guard let kindWord = word("kind"), let kind = Kind(rawValue: kindWord) else {
        return .failure(.badField("kind"))
    }
    guard let stageWord = word("stage"), let stage = Stage(rawValue: stageWord) else {
        return .failure(.badField("stage"))
    }
    guard let stepWord = word("step"), let step = Step(rawValue: stepWord) else {
        return .failure(.badField("step"))
    }
    guard step.stage == stage else { return .failure(.stageMismatch) }
    var count = Count.none
    switch (object["sheets"], object["pages"]) {
    case (nil, nil): break
    case (.some, nil):
        guard let n = number("sheets"), n > 0 else { return .failure(.badField("sheets")) }
        count = .sheets(n)
    case (nil, .some):
        guard let n = number("pages"), n > 0 else { return .failure(.badField("pages")) }
        count = .pages(n)
    case (.some, .some): return .failure(.badField("pages"))
    }
    guard let elapsedMs = number("elapsed_ms") else { return .failure(.badField("elapsed_ms")) }
    var stepMs = 0
    if object["step_ms"] != nil {
        guard let value = number("step_ms") else { return .failure(.badField("step_ms")) }
        stepMs = value
    }
    var outcome: Outcome?
    if object["result"] != nil {
        switch word("result") {
        case "saved": outcome = .saved
        case "feeder_empty": outcome = .feederEmpty
        case "paused": outcome = .paused
        case "attention":
            guard let name = word("attention"), let what = Attention(rawValue: name) else {
                return .failure(.badField("attention"))
            }
            outcome = .attention(what)
        default: return .failure(.badField("result"))
        }
    }
    if object["attention"] != nil, !(outcome?.needsAttention ?? false) {
        return .failure(.badField("attention"))
    }
    return .success(Snapshot(generation: generation, sequence: sequence, kind: kind, step: step,
                             count: count, elapsedMs: elapsedMs, stepMs: stepMs, outcome: outcome))
}

/// What one line does to the display.
enum FeedAction: Equatable {
    /// Show it.
    case show(Snapshot)
    /// Drop it (an older sequence or generation, or anything after the
    /// result).
    case drop
    /// End the display: the line is malformed.
    case end(ParseFailure)
}

/// The rules over the lines of one helper: one generation, rising
/// sequences, nothing after the result.
struct Feed {
    var generation: Int?
    var lastSequence = -1
    var finalSeen = false

    mutating func accept(_ line: Data) -> FeedAction {
        let snapshot: Snapshot
        switch parseSnapshot(line) {
        case .failure(let why): return .end(why)
        case .success(let parsed): snapshot = parsed
        }
        if finalSeen { return .drop }
        if let generation {
            if snapshot.generation < generation { return .drop }
            // One helper shows one generation.
            if snapshot.generation > generation { return .end(.badField("gen")) }
        }
        generation = snapshot.generation
        if snapshot.sequence <= lastSequence { return .drop }
        lastSequence = snapshot.sequence
        if snapshot.outcome != nil { finalSeen = true }
        return .show(snapshot)
    }
}

// MARK: - What to show (pure; no AppKit objects)

func plural(_ n: Int, _ one: String, _ many: String) -> String {
    n == 1 ? "1 \(one)" : "\(n) \(many)"
}

/// m:ss, or h:mm:ss from an hour. Formatted from 64-bit integers by string
/// interpolation, not `%d` (which takes 32 bits): the largest elapsed time
/// the wire allows (2^53 - 1 ms, some 2.5 billion hours) prints as it is.
func clock(_ seconds: Int) -> String {
    let total = max(0, seconds)
    func two(_ n: Int) -> String { n < 10 ? "0\(n)" : "\(n)" }
    if total >= 3600 {
        return "\(total / 3600):\(two(total / 60 % 60)):\(two(total % 60))"
    }
    return "\(total / 60):\(two(total % 60))"
}

func formatElapsed(_ seconds: Int) -> String { "Elapsed \(clock(seconds))" }

/// The step's own time from which a Reading or Saving detail says "Still".
let stillAfterSeconds = 60

func resultText(_ outcome: Outcome, count: Count) -> String {
    switch outcome {
    case .saved:
        if case .pages(let n) = count { return "Saved \u{00B7} \(plural(n, "page", "pages"))" }
        return "Saved"
    case .feederEmpty: return "Feeder empty"
    case .paused: return Attention.paused.text
    case .attention(let what): return what.text
    }
}

struct Display: Equatable {
    var rows: [String]
    var tooltip: String
    var accessibilityValue: String
    var symbolNames: [String]
    var letter: String
    var motion: Bool
}

let accessibilityLabelText = "scand progress"
let statusItemAutosaveName = "ScandJobProgress"
let symbolPointSize = 18.0

/// The first row: the stage, and for a resumed document after Scanning
/// "(resumed scan)".
func titleRow(_ s: Snapshot) -> String {
    s.kind == .recovery && s.stage != .scanning ? "\(s.stage.title) (resumed scan)" : s.stage.title
}

/// The count row: sheets, then pages; "No complete sheet yet" while
/// scanning without one; none otherwise.
func countRow(_ s: Snapshot) -> String? {
    switch s.count {
    case .sheets(let n): return plural(n, "sheet scanned", "sheets scanned")
    case .pages(let n): return plural(n, "page", "pages")
    case .none: return s.stage == .scanning ? "No complete sheet yet" : nil
    }
}

/// The last row: the step, or after a minute in one Reading or Saving step
/// "Still <step> · m:ss in this step".
func detailRow(_ s: Snapshot, inStep: Int) -> String {
    let detail = s.step.detail
    guard s.stage != .scanning, inStep >= stillAfterSeconds else { return detail }
    let lowered = detail.prefix(1).lowercased() + detail.dropFirst()
    return "Still \(lowered) \u{00B7} \(clock(inStep)) in this step"
}

/// What the item and its menu show for `s`, `elapsed` and `inStep` seconds
/// in. `bounce`: the system can bounce the symbol and Reduce Motion is off.
func makeDisplay(_ s: Snapshot, elapsed: Int, inStep: Int, bounce: Bool) -> Display {
    if let outcome = s.outcome {
        let text = resultText(outcome, count: s.count)
        return Display(
            rows: [text, formatElapsed(elapsed)],
            tooltip: text,
            accessibilityValue: text,
            symbolNames: outcome.needsAttention ? ["exclamationmark.triangle"] : s.stage.symbols,
            letter: outcome.needsAttention ? "!" : s.stage.letter,
            motion: false)
    }
    let title = titleRow(s)
    var rows = [title]
    let count = countRow(s)
    if let count { rows.append(count) }
    rows.append(formatElapsed(elapsed))
    rows.append(detailRow(s, inStep: inStep))
    let value = s.count == .none ? title : "\(title), \(count ?? "")"
    return Display(
        rows: rows,
        tooltip: title,
        accessibilityValue: value,
        symbolNames: s.stage.symbols,
        letter: s.stage.letter,
        motion: bounce)
}

// MARK: - When to go (pure)

struct Lifecycle {
    enum Action: Equatable { case none, exitNow, startGrace }

    var menuOpen = false
    var finalSeen = false

    /// A result came. With the menu open it stays in place for up to five
    /// seconds; with it closed the item goes at once.
    mutating func finalApplied() -> Action {
        finalSeen = true
        return menuOpen ? .startGrace : .exitNow
    }

    /// The input ended. Only a received result with the menu open outlives
    /// it (its grace is already running); anything else goes at once.
    mutating func endOfInput() -> Action {
        finalSeen && menuOpen ? .none : .exitNow
    }

    mutating func menuOpened() { menuOpen = true }

    mutating func menuClosed() -> Action {
        menuOpen = false
        return finalSeen ? .exitNow : .none
    }
}

/// Exit status when a bad line ended the display.
let exitBadInput: Int32 = 3

// MARK: - The input, read off the main thread

final class Inbox: @unchecked Sendable {
    private let lock = NSLock()
    private var pending: Snapshot?
    private var ended = false
    private var failure: ParseFailure?
    private var scheduled = false

    /// The caller must wake the main thread when this returns true.
    private func schedule() -> Bool {
        if scheduled { return false }
        scheduled = true
        return true
    }

    func put(_ snapshot: Snapshot) -> Bool {
        lock.lock(); defer { lock.unlock() }
        pending = snapshot
        return schedule()
    }

    func markEnd() -> Bool {
        lock.lock(); defer { lock.unlock() }
        ended = true
        return schedule()
    }

    func markFailed(_ why: ParseFailure) -> Bool {
        lock.lock(); defer { lock.unlock() }
        failure = why
        return schedule()
    }

    func take() -> (Snapshot?, Bool, ParseFailure?) {
        lock.lock(); defer { lock.unlock() }
        let result = (pending, ended, failure)
        pending = nil
        scheduled = false
        return result
    }
}

/// Read standard input to its end, line by line, into `inbox`. A bad line
/// stops the reading: the display ends.
func readStandardInput(inbox: Inbox, wake: @escaping @Sendable () -> Void) {
    var feed = Feed()
    var line = [UInt8]()
    var chunk = [UInt8](repeating: 0, count: 4096)
    while true {
        let n = read(0, &chunk, chunk.count)
        if n < 0 {
            if errno == EINTR { continue }
            break
        }
        if n == 0 { break }
        for byte in chunk[0..<n] {
            if byte != 10 {
                line.append(byte)
                if line.count > maxLineBytes {
                    if inbox.markFailed(.tooLong) { wake() }
                    return
                }
                continue
            }
            switch feed.accept(Data(line)) {
            case .show(let snapshot):
                if inbox.put(snapshot) { wake() }
            case .drop:
                break
            case .end(let why):
                if inbox.markFailed(why) { wake() }
                return
            }
            line.removeAll(keepingCapacity: true)
        }
    }
    if inbox.markEnd() { wake() }
}

func monotonicNanos() -> UInt64 {
    clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
}

// MARK: - AppKit (main thread only)

/// Draws the symbol inside the status button. It never takes a click, a hover
/// or an accessibility element: the standard button keeps all of those.
final class PassThroughImageView: NSImageView {
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

/// The first name that resolves, as a template image at 18 points.
func firstSymbol(_ names: [String]) -> (String, NSImage)? {
    let configuration = NSImage.SymbolConfiguration(pointSize: CGFloat(symbolPointSize),
                                                    weight: .regular, scale: .medium)
    for name in names {
        if let base = NSImage(systemSymbolName: name, accessibilityDescription: nil) {
            let image = base.withSymbolConfiguration(configuration) ?? base
            image.isTemplate = true
            return (name, image)
        }
    }
    return nil
}

/// Whether this system has the continuous bounce (macOS 15).
func systemBounces() -> Bool {
    if #available(macOS 15.0, *) { return true }
    return false
}

@MainActor
final class Controller: NSObject, NSApplicationDelegate, NSMenuDelegate {
    static let graceSeconds = 5.0

    let inbox = Inbox()
    let menu = NSMenu()
    var item: NSStatusItem?
    var imageView: PassThroughImageView?
    var current: Snapshot?
    /// When `current` came, on the monotonic clock.
    var receivedAt: UInt64 = 0
    var lifecycle = Lifecycle()
    var elapsedTimer: Timer?
    var graceTimer: Timer?
    var shownSymbols = ""
    var effectOn = false
    var reduceMotion = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
    var terminationSource: DispatchSourceSignal?

    override init() {
        super.init()
        menu.autoenablesItems = false
        menu.delegate = self
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        // The next job's helper replaces this one: SIGTERM removes the item.
        signal(SIGTERM, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        source.setEventHandler { [weak self] in
            MainActor.assumeIsolated { self?.quit(0) }
        }
        source.resume()
        terminationSource = source
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.accessibilityDisplayOptionsDidChangeNotification,
            object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.reduceMotionMayHaveChanged() }
        }
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.updateRows() }
        }
        let inbox = self.inbox
        let wake: @Sendable () -> Void = { [weak self] in
            DispatchQueue.main.async {
                MainActor.assumeIsolated { self?.drain() }
            }
        }
        Thread.detachNewThread {
            readStandardInput(inbox: inbox, wake: wake)
        }
    }

    // Input

    func drain() {
        let (snapshot, ended, failure) = inbox.take()
        if failure != nil {
            quit(exitBadInput)
            return
        }
        if let snapshot { apply(snapshot) }
        if ended { act(lifecycle.endOfInput()) }
    }

    func apply(_ snapshot: Snapshot) {
        if lifecycle.finalSeen { return }
        if snapshot.outcome != nil, !lifecycle.menuOpen {
            // Nobody is reading the menu: no result is shown.
            quit(0)
            return
        }
        current = snapshot
        receivedAt = monotonicNanos()
        render()
        if snapshot.outcome != nil {
            act(lifecycle.finalApplied())
        }
    }

    func act(_ action: Lifecycle.Action) {
        switch action {
        case .none:
            break
        case .exitNow:
            quit(0)
        case .startGrace:
            let timer = Timer(timeInterval: Controller.graceSeconds, repeats: false) { [weak self] _ in
                MainActor.assumeIsolated { self?.quit(0) }
            }
            RunLoop.main.add(timer, forMode: .common)
            graceTimer = timer
        }
    }

    func quit(_ status: Int32) {
        if let item { NSStatusBar.system.removeStatusItem(item) }
        exit(status)
    }

    // Rendering

    /// Seconds since the snapshot came.
    func sinceReceived() -> Int {
        Int((monotonicNanos() - receivedAt) / 1_000_000)
    }

    func display(_ s: Snapshot) -> Display {
        let since = lifecycle.finalSeen ? 0 : sinceReceived()
        return makeDisplay(s, elapsed: (s.elapsedMs + since) / 1000, inStep: (s.stepMs + since) / 1000,
                           bounce: systemBounces() && !reduceMotion)
    }

    func render() {
        guard let s = current else { return }
        let item = ensureItem()
        let d = display(s)
        if let button = item.button {
            button.toolTip = d.tooltip
            button.setAccessibilityLabel(accessibilityLabelText)
            button.setAccessibilityValue(d.accessibilityValue)
        }
        show(symbols: d.symbolNames, letter: d.letter)
        setRows(d.rows)
        setMotion(d.motion)
    }

    func updateRows() {
        guard let s = current else { return }
        setRows(display(s).rows)
    }

    func ensureItem() -> NSStatusItem {
        if let item { return item }
        let created = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        created.autosaveName = statusItemAutosaveName
        created.menu = menu
        item = created
        if let button = created.button {
            let view = PassThroughImageView()
            view.translatesAutoresizingMaskIntoConstraints = false
            view.imageScaling = .scaleNone
            view.imageAlignment = .alignCenter
            view.contentTintColor = .labelColor
            view.setAccessibilityElement(false)
            button.addSubview(view)
            NSLayoutConstraint.activate([
                view.leadingAnchor.constraint(equalTo: button.leadingAnchor),
                view.trailingAnchor.constraint(equalTo: button.trailingAnchor),
                view.topAnchor.constraint(equalTo: button.topAnchor),
                view.bottomAnchor.constraint(equalTo: button.bottomAnchor),
            ])
            imageView = view
        }
        return created
    }

    func show(symbols: [String], letter: String) {
        let key = symbols.joined(separator: "|")
        if key == shownSymbols { return }
        shownSymbols = key
        stopEffect()
        guard let button = item?.button else { return }
        if let (_, image) = firstSymbol(symbols) {
            button.title = ""
            button.image = nil
            imageView?.image = image
        } else {
            imageView?.image = nil
            button.title = letter
        }
    }

    func setRows(_ rows: [String]) {
        if menu.items.count == rows.count {
            for (index, text) in rows.enumerated() where menu.items[index].title != text {
                menu.items[index].title = text
            }
            return
        }
        menu.removeAllItems()
        for text in rows {
            let row = NSMenuItem(title: text, action: nil, keyEquivalent: "")
            row.isEnabled = false
            menu.addItem(row)
        }
    }

    // Motion

    func setMotion(_ on: Bool) {
        guard let imageView, imageView.image != nil else {
            effectOn = false
            return
        }
        if on, !effectOn {
            if #available(macOS 15.0, *) {
                imageView.addSymbolEffect(.bounce, options: .repeat(.continuous), animated: true)
                effectOn = true
            }
        } else if !on, effectOn {
            stopEffect()
        }
    }

    func stopEffect() {
        guard effectOn else { return }
        imageView?.removeAllSymbolEffects(options: .default, animated: false)
        effectOn = false
    }

    func reduceMotionMayHaveChanged() {
        let now = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        if now == reduceMotion { return }
        reduceMotion = now
        render()
    }

    // NSMenuDelegate

    func menuWillOpen(_ menu: NSMenu) {
        lifecycle.menuOpened()
        updateRows()
        let timer = Timer(timeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.updateRows() }
        }
        RunLoop.main.add(timer, forMode: .common)
        elapsedTimer = timer
    }

    func menuDidClose(_ menu: NSMenu) {
        elapsedTimer?.invalidate()
        elapsedTimer = nil
        act(lifecycle.menuClosed())
    }
}

// MARK: - Without a display

func describe(_ s: Snapshot) -> String {
    let d = makeDisplay(s, elapsed: s.elapsedMs / 1000, inStep: s.stepMs / 1000, bounce: true)
    let symbol = firstSymbol(d.symbolNames).map { "\($0.0) at \(Int(symbolPointSize)) pt" }
        ?? "(none resolves; letter \(d.letter))"
    var out = "gen \(s.generation) seq \(s.sequence) \(s.kind.rawValue) \(s.step.rawValue)"
        + (s.outcome.map { " result \($0)" } ?? "") + "\n"
    out += d.rows.enumerated().map { "    row \($0.offset + 1): \($0.element)" }.joined(separator: "\n") + "\n"
    out += "    tooltip: \(d.tooltip)\n"
    out += "    accessibility: label \"\(accessibilityLabelText)\", value \"\(d.accessibilityValue)\"\n"
    out += "    symbol: \(symbol)\n"
    out += "    motion: \(d.motion ? "bounce, continuous (macOS 15 and later, not with Reduce Motion)" : "none")\n"
    return out
}

func parseOnly() -> Int32 {
    var feed = Feed()
    while let text = readLine(strippingNewline: true) {
        switch feed.accept(Data(text.utf8)) {
        case .end(let why):
            print("display ends: bad line (\(why))")
            return 1
        case .drop:
            print("dropped: an older sequence or generation, or after the result")
        case .show(let snapshot):
            print(describe(snapshot), terminator: "")
        }
    }
    print(feed.finalSeen
        ? "end of input after the result: menu closed, the item goes at once; menu open, it stays up to five seconds, until the menu closes"
        : "end of input with no result: the item goes at once")
    return 0
}

func selfTest() -> Int32 {
    var failures = 0
    func check(_ name: String, _ ok: Bool) {
        print("\(ok ? "PASS" : "FAIL") \(name)")
        if !ok { failures += 1 }
    }
    func snap(_ json: String) -> Snapshot? {
        if case .success(let value) = parseSnapshot(Data(json.utf8)) { return value }
        return nil
    }
    func fails(_ json: String, _ why: ParseFailure) -> Bool {
        if case .failure(let got) = parseSnapshot(Data(json.utf8)) { return got == why }
        return false
    }
    func rows(_ json: String, inStep: Int? = nil) -> [String] {
        guard let s = snap(json) else { return ["(not parsed)"] }
        return makeDisplay(s, elapsed: s.elapsedMs / 1000, inStep: inStep ?? s.stepMs / 1000,
                           bounce: true).rows
    }
    let head = #"{"v":1,"gen":1,"seq":1,"kind":"live","#

    // Parsing
    let feeding = snap(head + #""stage":"scanning","step":"feeding","elapsed_ms":0,"step_ms":0}"#)
    check("parse a first scanning line", feeding != nil)
    if let feeding {
        let d = makeDisplay(feeding, elapsed: 0, inStep: 0, bounce: true)
        check("scanning, no sheet: rows", d.rows == ["Scanning", "No complete sheet yet", "Elapsed 0:00",
                                                       "Scanner Stop ends feeding; scanned pages may still become a PDF."])
        check("scanning: tooltip is the stage only", d.tooltip == "Scanning")
        check("scanning, no sheet: accessibility value is the stage only", d.accessibilityValue == "Scanning")
        check("scanning: symbol scanner", d.symbolNames == ["scanner"])
        check("bounce while work is outstanding", d.motion)
        check("no bounce without the system's bounce or with Reduce Motion",
              !makeDisplay(feeding, elapsed: 0, inStep: 0, bounce: false).motion)
        check("no program name in the tooltip or rows",
              !d.tooltip.lowercased().contains("scand") && !d.rows.joined().lowercased().contains("scand"))
    }
    check("one sheet", rows(head + #""stage":"scanning","step":"feeding","sheets":1,"elapsed_ms":3900}"#)[1]
          == "1 sheet scanned")
    check("three sheets", rows(head + #""stage":"scanning","step":"feeding","sheets":3,"elapsed_ms":25000}"#)[1]
          == "3 sheets scanned")
    check("preparing pages keeps the sheet count",
          rows(head + #""stage":"reading","step":"preparing_pages","sheets":3,"elapsed_ms":26000}"#)
          == ["Reading", "3 sheets scanned", "Elapsed 0:26", "Preparing pages"])
    check("reading without a count has no count row",
          rows(head + #""stage":"reading","step":"preparing_pages","elapsed_ms":1000}"#)
          == ["Reading", "Elapsed 0:01", "Preparing pages"])
    check("checking blanks",
          rows(head + #""stage":"reading","step":"checking_blanks","sheets":3,"elapsed_ms":30000}"#).last
          == "Checking for blank pages")
    let reading = head + #""stage":"reading","step":"recognising_text","pages":3,"elapsed_ms":38000,"step_ms":5000}"#
    check("recognising text with pages", rows(reading) == ["Reading", "3 pages", "Elapsed 0:38", "Recognising text"])
    check("one page", rows(head + #""stage":"reading","step":"recognising_text","pages":1,"elapsed_ms":1}"#)[1]
          == "1 page")
    if let s = snap(reading) {
        let d = makeDisplay(s, elapsed: 38, inStep: 5, bounce: true)
        check("reading accessibility value", d.accessibilityValue == "Reading, 3 pages")
        check("reading symbols in order", d.symbolNames == ["text.page.badge.magnifyingglass", "doc.text.magnifyingglass"])
    } else { check("parse a reading line", false) }
    check("59 s in one step: no Still line", rows(reading, inStep: 59).last == "Recognising text")
    check("a minute in one Reading step: the Still line",
          rows(reading, inStep: 60).last == "Still recognising text \u{00B7} 1:00 in this step")
    check("a Saving step says Still too",
          rows(head + #""stage":"saving","step":"building_pdf","pages":3,"elapsed_ms":1,"step_ms":75000}"#).last
          == "Still building PDF \u{00B7} 1:15 in this step")
    check("Scanning never says Still",
          rows(head + #""stage":"scanning","step":"feeding","elapsed_ms":1,"step_ms":600000}"#).last?
            .hasPrefix("Scanner Stop") ?? false)
    check("choosing a filename is Saving",
          rows(head + #""stage":"saving","step":"choosing_filename","pages":2,"elapsed_ms":40000}"#)
          == ["Saving", "2 pages", "Elapsed 0:40", "Choosing a filename"])
    if let s = snap(head + #""stage":"saving","step":"building_pdf","elapsed_ms":1}"#) {
        check("saving symbol", makeDisplay(s, elapsed: 0, inStep: 0, bounce: true).symbolNames == ["tray.and.arrow.down"])
    } else { check("parse a saving line", false) }
    let resumed = #"{"v":1,"gen":2,"seq":1,"kind":"recovery","stage":"reading","step":"counting_sheets","sheets":2,"elapsed_ms":0}"#
    check("a resumed scan's first row", rows(resumed) == ["Reading (resumed scan)", "2 sheets scanned", "Elapsed 0:00", "Counting sheets"])
    check("a resumed scan's Saving row",
          rows(#"{"v":1,"gen":2,"seq":5,"kind":"recovery","stage":"saving","step":"building_pdf","pages":2,"elapsed_ms":0}"#)[0]
          == "Saving (resumed scan)")
    check("elapsed formats minutes and hours",
          formatElapsed(75) == "Elapsed 1:15" && formatElapsed(600) == "Elapsed 10:00" && formatElapsed(3725) == "Elapsed 1:02:05")
    check("elapsed past 2^31 hours stays whole and positive",
          formatElapsed(maxNumber / 1000) == "Elapsed 2501999792:59:00"
          && formatElapsed(3600 * 2_147_483_648) == "Elapsed 2147483648:00:00")
    check("the largest elapsed the wire allows renders",
          rows(head + #""stage":"reading","step":"recognising_text","pages":3,"elapsed_ms":9007199254740991,"step_ms":9007199254740991}"#)
          == ["Reading", "3 pages", "Elapsed 2501999792:59:00",
              "Still recognising text \u{00B7} 2501999792:59:00 in this step"])

    // Results
    let saved = head + #""stage":"saving","step":"building_pdf","pages":9,"elapsed_ms":48000,"result":"saved"}"#
    if let s = snap(saved) {
        let d = makeDisplay(s, elapsed: 48, inStep: 0, bounce: true)
        check("saved rows", d.rows == ["Saved \u{00B7} 9 pages", "Elapsed 0:48"])
        check("a result stops the bounce", !d.motion)
        check("a saved result keeps the stage symbol", d.symbolNames == ["tray.and.arrow.down"])
    } else { check("parse a saved line", false) }
    check("saved without pages",
          rows(head + #""stage":"saving","step":"building_pdf","elapsed_ms":1000,"result":"saved"}"#)[0] == "Saved")
    check("feeder empty",
          rows(head + #""stage":"scanning","step":"feeding","elapsed_ms":1000,"result":"feeder_empty"}"#)[0]
          == "Feeder empty")
    check("paused",
          rows(head + #""stage":"reading","step":"recognising_text","elapsed_ms":1000,"result":"paused"}"#)[0]
          == "Processing paused until restart.")
    for what in Attention.allCases {
        let line = head + #""stage":"reading","step":"checking_blanks","elapsed_ms":1000,"result":"attention","attention":""#
            + what.rawValue + #""}"#
        if let s = snap(line) {
            let d = makeDisplay(s, elapsed: 1, inStep: 0, bounce: true)
            check("attention \(what.rawValue): its fixed fact and the warning symbol",
                  d.rows[0] == what.text && d.symbolNames == ["exclamationmark.triangle"] && !d.motion)
        } else { check("parse attention \(what.rawValue)", false) }
    }

    // Refused lines
    check("refuse non-JSON", fails("hello", .notJSON))
    check("refuse another version", fails(#"{"v":2,"gen":1,"seq":1,"kind":"live","stage":"reading","step":"preparing_pages","elapsed_ms":1}"#, .badVersion))
    check("refuse an unknown key", fails(head + #""stage":"reading","step":"preparing_pages","elapsed_ms":1,"name":"x"}"#, .unknownKey("name")))
    check("refuse an unknown stage", fails(head + #""stage":"idle","step":"preparing_pages","elapsed_ms":1}"#, .badField("stage")))
    check("refuse an unknown step", fails(head + #""stage":"reading","step":"guessing","elapsed_ms":1}"#, .badField("step")))
    check("refuse a stage that is not its step's", fails(head + #""stage":"saving","step":"feeding","elapsed_ms":1}"#, .stageMismatch))
    check("refuse an unknown kind", fails(#"{"v":1,"gen":1,"seq":1,"kind":"later","stage":"reading","step":"preparing_pages","elapsed_ms":1}"#, .badField("kind")))
    check("refuse a zero count", fails(head + #""stage":"reading","step":"preparing_pages","pages":0,"elapsed_ms":1}"#, .badField("pages")))
    check("refuse a negative count", fails(head + #""stage":"reading","step":"preparing_pages","sheets":-1,"elapsed_ms":1}"#, .badField("sheets")))
    check("refuse two counts", fails(head + #""stage":"reading","step":"preparing_pages","sheets":1,"pages":1,"elapsed_ms":1}"#, .badField("pages")))
    check("refuse a fractional number", fails(head + #""stage":"reading","step":"preparing_pages","elapsed_ms":1.5}"#, .badField("elapsed_ms")))
    check("refuse a number past 2^53", fails(head + #""stage":"reading","step":"preparing_pages","elapsed_ms":9007199254740992}"#, .badField("elapsed_ms")))
    check("refuse true as a number", fails(head + #""stage":"reading","step":"preparing_pages","elapsed_ms":true}"#, .badField("elapsed_ms")))
    check("refuse a missing elapsed", fails(head + #""stage":"reading","step":"preparing_pages"}"#, .badField("elapsed_ms")))
    check("refuse an unknown result", fails(head + #""stage":"reading","step":"preparing_pages","elapsed_ms":1,"result":"boom"}"#, .badField("result")))
    check("refuse an attention without its result", fails(head + #""stage":"reading","step":"preparing_pages","elapsed_ms":1,"attention":"all_blank"}"#, .badField("attention")))
    check("refuse an unknown attention", fails(head + #""stage":"reading","step":"preparing_pages","elapsed_ms":1,"result":"attention","attention":"meh"}"#, .badField("attention")))
    check("refuse a line past 511 bytes", fails(String(repeating: " ", count: maxLineBytes + 1), .tooLong))
    let base = head + #""stage":"reading","step":"preparing_pages","elapsed_ms":1"#
    let padded = base + String(repeating: " ", count: maxLineBytes - base.utf8.count - 1) + "}"
    check("a line of 511 bytes is read", padded.utf8.count == maxLineBytes && snap(padded) != nil)

    // The rules over lines
    var feed = Feed()
    let line = { (gen: Int, seq: Int, extra: String) in
        Data((#"{"v":1,"gen":\#(gen),"seq":\#(seq),"kind":"live","stage":"reading","step":"preparing_pages","elapsed_ms":1"#
              + extra + "}").utf8)
    }
    check("feed: the first line shows", { if case .show = feed.accept(line(3, 1, "")) { return true }; return false }())
    check("feed: an older sequence is dropped", feed.accept(line(3, 1, "")) == .drop)
    check("feed: an older generation is dropped", feed.accept(line(2, 9, "")) == .drop)
    check("feed: a newer generation ends the display", feed.accept(line(4, 1, "")) == .end(.badField("gen")))
    check("feed: a newer sequence shows", { if case .show = feed.accept(line(3, 2, "")) { return true }; return false }())
    check("feed: the result shows", { if case .show = feed.accept(line(3, 3, #","result":"saved""#)) { return true }; return false }())
    check("feed: nothing after the result", feed.accept(line(3, 4, "")) == .drop)
    check("feed: a bad line ends the display", feed.accept(Data("{".utf8)) == .end(.notJSON))

    var l = Lifecycle()
    check("menu closed, result: go now", l.finalApplied() == .exitNow)
    l = Lifecycle(); l.menuOpened()
    check("menu open, result: five seconds of grace", l.finalApplied() == .startGrace)
    check("menu open, result, then end of input: stay", l.endOfInput() == .none)
    check("menu open, result, then the menu closes: go now", l.menuClosed() == .exitNow)
    l = Lifecycle(); l.menuOpened()
    check("menu open, input ends without a result: go now", l.endOfInput() == .exitNow)
    l = Lifecycle()
    check("menu closed, input ends: go now", l.endOfInput() == .exitNow)
    l = Lifecycle(); l.menuOpened()
    check("the menu closes without a result: stay", l.menuClosed() == .none)

    check("VoiceOver label names scand", accessibilityLabelText == "scand progress")
    check("autosave name", statusItemAutosaveName == "ScandJobProgress")
    check("symbols at 18 pt", symbolPointSize == 18)

    print(failures == 0 ? "all checks passed" : "\(failures) check(s) failed")
    return failures == 0 ? 0 : 1
}

// MARK: - Entry

let usageText = "usage: scand-progress [--parse-only | --self-test]; scand's job worker starts it "
    + "and writes the job's progress to its standard input"

switch Array(CommandLine.arguments.dropFirst()) {
case []:
    break
case ["--self-test"]:
    exit(selfTest())
case ["--parse-only"]:
    exit(parseOnly())
case ["--help"]:
    print(usageText)
    exit(0)
default:
    fputs("scand-progress: \(usageText)\n", stderr)
    exit(2)
}

MainActor.assumeIsolated {
    let application = NSApplication.shared
    application.setActivationPolicy(.accessory)
    let controller = Controller()
    application.delegate = controller
    application.run()
}
