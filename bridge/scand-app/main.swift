// scand-app: the main program of Scand.app (GitHub issue #2, build step 4).
//
// A normal application (a Dock icon while it is open) with ONE static window:
// how scanning works, the paper path, how to uninstall, that the app may be
// quit while the scanner monitor keeps running, the version, and one status
// line. No settings.
//
// When it launches, and again each time it is reopened while it runs (a
// Dock click, a second open), it registers the scanner monitor, the login
// job whose property list is inside this bundle (Contents/Library/
// LaunchAgents/com.rungie.scand.plist, BundleProgram Contents/MacOS/scand),
// with SMAppService ("register with repair"). If the job is registered but
// positively known not to run (launchd prints it without a process, or says
// it has no such job: a record that still reads "enabled" after its bundle
// was deleted, replaced or stopped), and no scan is in progress (the job
// worker's lease in the default spool folder is free), it unregisters and
// registers again: the repair proven in spikes/smappservice-trial. A
// launchctl query that fails or cannot be read is "unknown": nothing is
// repaired. Whether the job runs is read from launchd (`launchctl print
// gui/<uid>/<label>`, read-only). Closing the window quits the app; the job
// keeps running. The app activates only as macOS activates any app (a
// double-click does; `open -g` leaves it in the background).
//
// Flags (each without a window; scand's installer and service use the last
// three, the tests the first). Each of the last three ends within 15 s,
// with status 3 and "error=timeout" if it would not (a watchdog):
//   --self-test           check the status mapping and the texts
//   --register-service    register with repair, print "result=<word>"
//                         (registered, repaired, unchanged, requiresApproval)
//                         and exit 0; "error=<why>" and status 1 if
//                         ServiceManagement refused
//   --service-status      print the registration's status word and exit
//   --unregister-service  unregister the login job and exit (status 1 if
//                         ServiceManagement refused); scand's service runs
//                         it from the Trash when the app was put there
//
// Runs on macOS 14 and later.

import AppKit
import Foundation
import ServiceManagement

// MARK: - Constants (scand's src/agent.rs holds the same values)

/// The login job's label and its property list's name inside the bundle.
let jobLabel = "com.rungie.scand"
let jobPlistName = "com.rungie.scand.plist"
/// How often the open window reads the status again.
let refreshSeconds = 2.0
/// How long a hidden verb may run before its watchdog ends it.
let verbSeconds = 15.0
/// launchctl print's exit status for a job it does not have.
let launchctlNoSuchService: Int32 = 113

// MARK: - The status (pure)

/// What ServiceManagement says of the registration.
enum Registration: String {
    case enabled
    case requiresApproval
    case notRegistered
    case notFound
}

/// What launchd says of the job.
enum JobState: Equatable {
    /// It runs (a process).
    case running
    /// Loaded, positively without a process.
    case notRunning
    /// launchd positively has no such job.
    case notLoaded
    /// The query failed or could not be read: nothing is known.
    case unknown

    /// Whether the job is positively known not to run.
    var knownStopped: Bool { self == .notRunning || self == .notLoaded }
}

/// What the launch does about the registration.
enum Action: Equatable {
    /// Nothing: registered and running, waiting for the user's approval, or
    /// not known well enough to touch.
    case none
    /// Register it.
    case register
    /// Unregister, then register: registered, but launchd positively runs
    /// nothing, and no scan is in progress.
    case repair
}

/// The one status line the window shows.
enum Shown: Equatable {
    case running
    case notRunning
    case needsApproval

    var text: String {
        switch self {
        case .running: return "The scanner monitor is running."
        case .notRunning: return "The scanner monitor is not running."
        case .needsApproval:
            return "The scanner monitor needs your approval: turn on Scand in System Settings, "
                + "General, Login Items & Extensions."
        }
    }

    /// Whether the window offers the button that opens Login Items settings.
    var offersSettings: Bool { self == .needsApproval }
}

/// The repair rule: unregister and register again only when the job is
/// registered and positively known not to run, and no scan is in progress.
func action(for registration: Registration, job: JobState, scanning: Bool) -> Action {
    switch registration {
    case .enabled: return job.knownStopped && !scanning ? .repair : .none
    case .requiresApproval: return .none
    case .notRegistered, .notFound: return .register
    }
}

func shown(for registration: Registration, running: Bool) -> Shown {
    if registration == .requiresApproval { return .needsApproval }
    return running ? .running : .notRunning
}

/// A top-level line `<key> = <value>` of `launchctl print` output (one tab
/// in): its value.
func topLevel(_ key: String, inPrint text: String) -> Substring? {
    for raw in text.split(separator: "\n", omittingEmptySubsequences: true) {
        guard raw.hasPrefix("\t"), !raw.hasPrefix("\t\t") else { continue }
        let line = raw.dropFirst()
        if line.hasPrefix(key + " = ") { return line.dropFirst(key.count + 3) }
    }
    return nil
}

/// The pid in `launchctl print` output: a top-level `pid = N` line.
func runningPid(inPrint text: String) -> Int? {
    topLevel("pid", inPrint: text).flatMap { Int($0) }
}

/// What `launchctl print` said (its exit status, standard output and
/// error), as the job's state: positive answers only.
func jobState(status: Int32, output: String, error: String) -> JobState {
    if status == 0 {
        if runningPid(inPrint: output) != nil { return .running }
        // Printed, with a state, and no process: positively not running.
        return topLevel("state", inPrint: output) != nil ? .notRunning : .unknown
    }
    if status == launchctlNoSuchService || error.contains("Could not find service") {
        return .notLoaded
    }
    return .unknown
}

// MARK: - The texts of the window

let titleText = "Scand"
let howText = "Load paper into the scanner and Scand does the rest: it scans every sheet, both "
    + "sides, reads the text, and saves a searchable PDF in your scans folder (the Desktop, "
    + "unless scand's configuration names another). While it works, an icon in the menu bar "
    + "shows what it is doing."
let paperText = "Stand the sheets in the rear tray. They loop through the bottom of the scanner "
    + "and come back up in front."
let quitText = "You can quit this app. The scanner monitor keeps running."
let uninstallText = "To uninstall, delete Scand from the Applications folder."
let settingsButtonText = "Open Login Items Settings"

func versionText(_ bundle: Bundle) -> String {
    let version = bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String
    return "Version \(version ?? "unknown")"
}

// MARK: - ServiceManagement and launchd

func service() -> SMAppService {
    SMAppService.agent(plistName: jobPlistName)
}

func registration(_ service: SMAppService) -> Registration {
    switch service.status {
    case .enabled: return .enabled
    case .requiresApproval: return .requiresApproval
    case .notRegistered: return .notRegistered
    case .notFound: return .notFound
    @unknown default: return .notFound
    }
}

/// What launchd has of the job now (read-only).
func currentJobState() -> JobState {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/bin/launchctl")
    process.arguments = ["print", "gui/\(getuid())/\(jobLabel)"]
    let out = Pipe()
    let err = Pipe()
    process.standardOutput = out
    process.standardError = err
    do { try process.run() } catch { return .unknown }
    let data = out.fileHandleForReading.readDataToEndOfFile()
    let errData = err.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    guard process.terminationReason == .exit else { return .unknown }
    return jobState(status: process.terminationStatus,
                    output: String(decoding: data, as: UTF8.self),
                    error: String(decoding: errData, as: UTF8.self))
}

/// Whether launchd runs the job now (the window's status line).
func jobRunning() -> Bool { currentJobState() == .running }

/// Whether a scan is in progress, as far as it can be known cheaply: a job
/// worker holds its lease in the default spool folder (a shared, non-blocking
/// `flock` that is let go at once). A spool folder named elsewhere in the
/// configuration is not looked at; the repair rule's "positively not
/// running" covers it (no service runs, so no scan is being fed).
func scanInProgress() -> Bool {
    let path = NSHomeDirectory() + "/Library/Application Support/scand/spool/.worker.lock"
    let fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
    if fd < 0 { return false }
    defer { close(fd) }
    if flock(fd, LOCK_SH | LOCK_NB) == 0 {
        flock(fd, LOCK_UN)
        return false
    }
    return errno == EWOULDBLOCK
}

/// What one registration step did.
enum Registered: String {
    case registered
    case repaired
    case unchanged
    case requiresApproval
}

/// The registration step ("register with repair"): what it did, or the
/// error text of a refusal.
func ensureRegistered() -> Result<Registered, NSError> {
    let job = service()
    do {
        switch action(for: registration(job), job: currentJobState(), scanning: scanInProgress()) {
        case .none:
            return .success(registration(job) == .requiresApproval ? .requiresApproval : .unchanged)
        case .register:
            try job.register()
            return .success(registration(job) == .requiresApproval ? .requiresApproval : .registered)
        case .repair:
            try? job.unregister()
            try job.register()
            return .success(registration(job) == .requiresApproval ? .requiresApproval : .repaired)
        }
    } catch {
        return .failure(error as NSError)
    }
}

/// End this process with status 3 after `seconds`, whatever it is doing
/// (the hidden verbs: a ServiceManagement call that never returns must not
/// hang the installer or the service).
var watchdog: DispatchSourceTimer?
func startWatchdog(seconds: Double) {
    let timer = DispatchSource.makeTimerSource(queue: .global())
    timer.schedule(deadline: .now() + seconds)
    timer.setEventHandler {
        print("error=timeout")
        fflush(stdout)
        exit(3)
    }
    timer.resume()
    watchdog = timer
}

// MARK: - The self-test

func selfTest() -> Int32 {
    var failures = 0
    func check(_ name: String, _ ok: Bool) {
        if !ok {
            failures += 1
            print("FAIL: \(name)")
        }
    }
    let all: [Registration] = [.enabled, .requiresApproval, .notRegistered, .notFound]
    let jobs: [JobState] = [.running, .notRunning, .notLoaded, .unknown]
    // The repair rule: only registered and positively not running, with no
    // scan in progress.
    check("enabled and running: nothing", action(for: .enabled, job: .running, scanning: false) == .none)
    check("enabled, loaded without a process: repair",
          action(for: .enabled, job: .notRunning, scanning: false) == .repair)
    check("enabled, not loaded: repair", action(for: .enabled, job: .notLoaded, scanning: false) == .repair)
    check("enabled, unknown: nothing", action(for: .enabled, job: .unknown, scanning: false) == .none)
    for job in jobs {
        check("a scan in progress: no repair (\(job))", action(for: .enabled, job: job, scanning: true) == .none)
        for scanning in [true, false] {
            check("approval pending: nothing (\(job))",
                  action(for: .requiresApproval, job: job, scanning: scanning) == .none)
            check("not registered: register (\(job))",
                  action(for: .notRegistered, job: job, scanning: scanning) == .register)
            check("not found: register (\(job))",
                  action(for: .notFound, job: job, scanning: scanning) == .register)
        }
    }
    // launchd's answer, positive only.
    let printed = "gui/501/com.rungie.scand = {\n\tstate = running\n\tpid = 4242\n}\n"
    let stopped = "gui/501/com.rungie.scand = {\n\tstate = not running\n}\n"
    check("running", jobState(status: 0, output: printed, error: "") == .running)
    check("loaded, no process", jobState(status: 0, output: stopped, error: "") == .notRunning)
    check("printed but unreadable", jobState(status: 0, output: "garbage", error: "") == .unknown)
    check("no such job", jobState(status: 113, output: "", error: "") == .notLoaded)
    check("no such job (text)",
          jobState(status: 3, output: "", error: "Could not find service \"x\" in domain") == .notLoaded)
    check("launchctl failed", jobState(status: 5, output: "", error: "Input/output error") == .unknown)
    check("not permitted", jobState(status: 1, output: "", error: "Operation not permitted") == .unknown)
    check("result words", Registered(rawValue: "requiresApproval") == .requiresApproval
          && Registered.repaired.rawValue == "repaired")
    // The status line.
    check("enabled and running", shown(for: .enabled, running: true) == .running)
    check("enabled, not running", shown(for: .enabled, running: false) == .notRunning)
    check("not registered", shown(for: .notRegistered, running: false) == .notRunning)
    check("not found", shown(for: .notFound, running: false) == .notRunning)
    check("approval pending, not running", shown(for: .requiresApproval, running: false) == .needsApproval)
    check("approval pending, running", shown(for: .requiresApproval, running: true) == .needsApproval)
    for registration in all {
        for running in [true, false] {
            let line = shown(for: registration, running: running)
            check("button only for approval (\(registration), \(running))",
                  line.offersSettings == (registration == .requiresApproval))
            check("a status text (\(registration))", line.text.hasPrefix("The scanner monitor "))
        }
    }
    check("status words are ServiceManagement's", Registration(rawValue: "requiresApproval") == .requiresApproval)
    // launchd's answer.
    check("pid read", runningPid(inPrint: "gui/501/com.rungie.scand = {\n\tstate = running\n\tpid = 4242\n") == 4242)
    check("no pid", runningPid(inPrint: "gui/501/com.rungie.scand = {\n\tstate = not running\n") == nil)
    check("nested pid ignored", runningPid(inPrint: "x = {\n\t\tpid = 7\n") == nil)
    // The texts the owner asked for.
    check("paper path", paperText.contains("rear tray") && paperText.contains("come back up in front"))
    check("uninstall", uninstallText == "To uninstall, delete Scand from the Applications folder.")
    check("quit", quitText == "You can quit this app. The scanner monitor keeps running.")
    check("how", howText.contains("both sides") && howText.contains("searchable PDF")
          && howText.contains("menu bar"))
    check("label and plist agree", jobPlistName == jobLabel + ".plist")
    print(failures == 0 ? "all checks passed" : "\(failures) check(s) failed")
    return failures == 0 ? 0 : 1
}

// MARK: - The window

final class Controller: NSObject, NSApplicationDelegate {
    var window: NSWindow?
    let status = NSTextField(wrappingLabelWithString: "")
    let settingsButton = NSButton(title: settingsButtonText, target: nil, action: nil)
    var timer: Timer?
    var registerError: String?

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildMenu()
        buildWindow()
        status.stringValue = "Checking the scanner monitor…"
        settingsButton.isHidden = true
        // No activation here: macOS activates the app when the owner opens
        // it (a double-click), and leaves it in the background with
        // `open -g`.
        register()
    }

    /// Register with repair, off the main thread, then show the status.
    func register() {
        DispatchQueue.global(qos: .userInitiated).async {
            let result = ensureRegistered()
            DispatchQueue.main.async { [self] in
                switch result {
                case .success: registerError = nil
                case .failure(let error): registerError = error.localizedDescription
                }
                refresh()
                if timer == nil {
                    timer = Timer.scheduledTimer(withTimeInterval: refreshSeconds, repeats: true) { [weak self] _ in
                        self?.refresh()
                    }
                }
            }
        }
    }

    /// Reopened while it runs (a Dock click, a second open): register with
    /// repair again, and show the window.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        register()
        if !flag { window?.makeKeyAndOrderFront(nil) }
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    /// Read the registration and launchd again, off the main thread.
    func refresh() {
        DispatchQueue.global(qos: .utility).async {
            let line = shown(for: registration(service()), running: jobRunning())
            DispatchQueue.main.async { [self] in
                var text = line.text
                if line == .notRunning, let error = registerError {
                    text += " (\(error))"
                }
                status.stringValue = text
                settingsButton.isHidden = !line.offersSettings
            }
        }
    }

    @objc func openSettings(_ sender: Any?) {
        SMAppService.openSystemSettingsLoginItems()
    }

    func buildMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem()
        main.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Hide Scand", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "Quit Scand", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        let windowItem = NSMenuItem()
        main.addItem(windowItem)
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        windowMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.miniaturize(_:)), keyEquivalent: "m")
        windowItem.submenu = windowMenu
        NSApp.mainMenu = main
        NSApp.windowsMenu = windowMenu
    }

    func label(_ text: String, font: NSFont = .systemFont(ofSize: NSFont.systemFontSize)) -> NSTextField {
        let field = NSTextField(wrappingLabelWithString: text)
        field.font = font
        field.isSelectable = false
        field.preferredMaxLayoutWidth = 420
        return field
    }

    func buildWindow() {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 480, height: 360),
                              styleMask: [.titled, .closable, .miniaturizable],
                              backing: .buffered, defer: false)
        window.title = titleText
        window.isReleasedWhenClosed = false

        let icon = NSImageView(image: NSApp.applicationIconImage ?? NSImage())
        icon.imageScaling = .scaleProportionallyUpOrDown
        icon.setContentHuggingPriority(.required, for: .horizontal)
        NSLayoutConstraint.activate([icon.widthAnchor.constraint(equalToConstant: 64),
                                     icon.heightAnchor.constraint(equalToConstant: 64)])
        let title = label(titleText, font: .boldSystemFont(ofSize: 20))
        let version = label(versionText(Bundle.main), font: .systemFont(ofSize: NSFont.smallSystemFontSize))
        version.textColor = .secondaryLabelColor
        let heading = NSStackView(views: [title, version])
        heading.orientation = .vertical
        heading.alignment = .leading
        heading.spacing = 2
        let top = NSStackView(views: [icon, heading])
        top.orientation = .horizontal
        top.alignment = .centerY
        top.spacing = 14

        status.font = .boldSystemFont(ofSize: NSFont.systemFontSize)
        status.isSelectable = false
        status.preferredMaxLayoutWidth = 420
        settingsButton.target = self
        settingsButton.action = #selector(openSettings(_:))
        settingsButton.bezelStyle = .rounded

        let uninstall = label(uninstallText)
        let stack = NSStackView(views: [top, label(howText), label(paperText), label(quitText),
                                        uninstall, status, settingsButton])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 12
        stack.edgeInsets = NSEdgeInsets(top: 22, left: 26, bottom: 22, right: 26)
        stack.setCustomSpacing(18, after: top)
        stack.setCustomSpacing(18, after: uninstall)
        stack.translatesAutoresizingMaskIntoConstraints = false

        let content = NSView()
        content.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            stack.topAnchor.constraint(equalTo: content.topAnchor),
            stack.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            stack.widthAnchor.constraint(equalToConstant: 480),
        ])
        window.contentView = content
        window.center()
        window.makeKeyAndOrderFront(nil)
        self.window = window
    }
}

// MARK: - Entry

let usageText = "usage: scand-app [--self-test | --register-service | --service-status | "
    + "--unregister-service]; without a flag it opens Scand's window and registers the scanner monitor"

let arguments = Array(CommandLine.arguments.dropFirst())
if ["--register-service", "--service-status", "--unregister-service"].contains(arguments.first ?? "") {
    startWatchdog(seconds: verbSeconds)
}
switch arguments {
case ["--self-test"]:
    exit(selfTest())
case ["--register-service"]:
    switch ensureRegistered() {
    case .success(let done):
        print("result=\(done.rawValue)")
        exit(0)
    case .failure(let error):
        print("error=\(error.localizedDescription)")
        exit(1)
    }
case ["--service-status"]:
    print(registration(service()).rawValue)
    exit(0)
case ["--unregister-service"]:
    do {
        try service().unregister()
        print("unregistered")
        exit(0)
    } catch {
        print("unregister refused: \((error as NSError).localizedDescription)")
        exit(1)
    }
case ["--help"]:
    print(usageText)
    exit(0)
default:
    // Finder passes nothing (older systems a -psn_ argument): the window.
    break
}

MainActor.assumeIsolated {
    let application = NSApplication.shared
    application.setActivationPolicy(.regular)
    let controller = Controller()
    application.delegate = controller
    application.run()
}
