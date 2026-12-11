// scand-apple-name: the bridge from scand to Apple's on-device language model
// (the Foundation Models framework, `SystemLanguageModel`).
//
// A helper program, not a library: scand starts it once per request, from the
// directory of its own executable, writes one JSON object to its stdin and
// reads one JSON line from its stdout (see src/namegen/apple.rs for the other
// side). It contains no network code and opens no file: it passes the text to
// the on-device Foundation Models service of this Mac.
//
//   scand-apple-name check
//       stdout: {"status":"available","context":N}
//            or {"status":"unavailable","reason":"..."} (deviceNotEligible,
//               appleIntelligenceNotEnabled, modelNotReady, serviceUnreachable,
//               unknown)
//
//   scand-apple-name name      (stdin: {"instructions","head","text","tail","budget":N})
//       The prompt is head + text + tail. If it and the instructions come to
//       more than `budget` tokens (the model's own count), or more than the
//       context window less room for the answer, only `text` (the page's
//       text) is shortened, and only from its end, so the top of the page
//       stays. Without `budget`, the window is the only bound. `title` is
//       the model's plain text answer (greedy, at most 96 tokens), as the
//       instructions ask for it (for naming, a title line and a source
//       line); scand reads, cleans and checks it. `kept` is the length in
//       UTF-8 bytes of the text the model was given, a prefix of `text`:
//       all of it unless `cut`.
//       stdout: {"title":"...","context":N,"tokens":N,"cut":false,"kept":N}
//            or {"error":"<kind>"} with kind one of unavailable, context,
//               refused, language, rate_limited, timeout, failed.
//
// Failures name a kind only, never document text. The exit status is 0 for
// every answer above and 2 for a malformed request.
//
// Needs the macOS 27 SDK to compile (`LanguageModelError`); runs on macOS
// 26.4 and later.

import Foundation
import FoundationModels

/// Room kept for the answer and for what the framework adds to the prompt
/// that token counting does not see (a title is a few tokens).
let reserveTokens = 256

func emit(_ object: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
        return
    }
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data("\n".utf8))
}

func reasonName(_ reason: SystemLanguageModel.Availability.UnavailableReason) -> String {
    switch reason {
    case .deviceNotEligible: return "deviceNotEligible"
    case .appleIntelligenceNotEnabled: return "appleIntelligenceNotEnabled"
    case .modelNotReady: return "modelNotReady"
    @unknown default: return "unknown"
    }
}

/// `nil` when the model can be used, else the answer to print.
func unavailability(_ model: SystemLanguageModel) -> [String: Any]? {
    switch model.availability {
    case .available:
        // Available, but a process the model service does not answer (a
        // sandbox, a session without a user) sees a window of 0 tokens and
        // every request fails.
        if model.contextSize <= 0 {
            return ["status": "unavailable", "reason": "serviceUnreachable"]
        }
        return nil
    case .unavailable(let reason):
        return ["status": "unavailable", "reason": reasonName(reason)]
    @unknown default:
        return ["status": "unavailable", "reason": "unknown"]
    }
}

/// The kind of a failed request. Never the error's description: it can
/// quote the prompt.
func kind(of error: Error) -> String {
    if #available(macOS 27.0, *), let e = error as? LanguageModelError {
        switch e {
        case .contextSizeExceeded: return "context"
        case .guardrailViolation, .refusal: return "refused"
        case .unsupportedLanguageOrLocale: return "language"
        case .rateLimited: return "rate_limited"
        case .timeout: return "timeout"
        default: return "failed"
        }
    }
    if let e = error as? LanguageModelSession.GenerationError {
        switch e {
        case .exceededContextWindowSize: return "context"
        case .guardrailViolation, .refusal: return "refused"
        case .unsupportedLanguageOrLocale: return "language"
        case .rateLimited: return "rate_limited"
        case .assetsUnavailable: return "unavailable"
        default: return "failed"
        }
    }
    return "failed"
}

/// `text` cut to `keep` characters at a word boundary (the top is kept),
/// without the white space before the cut: always a prefix of `text`, so
/// that its length in UTF-8 bytes says what scand's text the model saw.
func shortened(_ text: String, keep: Int) -> String {
    if text.count <= keep { return text }
    let head = text.prefix(keep)
    guard let space = head.lastIndex(where: { $0.isWhitespace }) else { return "" }
    var kept = head[..<space]
    while let last = kept.last, last.isWhitespace { kept = kept.dropLast() }
    return String(kept)
}

func name(_ request: [String: Any]) async -> Int32 {
    guard let instructions = request["instructions"] as? String,
        let head = request["head"] as? String,
        var text = request["text"] as? String,
        let tail = request["tail"] as? String
    else {
        emit(["error": "failed"])
        return 2
    }
    let budget = request["budget"] as? Int ?? Int.max
    // The default guardrails and a plain String answer. Measured on 12
    // made-up sensitive first pages (pharmacy receipts, medical and clinic
    // bills, explanations of benefits, a discharge summary, a court order, a
    // police report) with the shipped instructions, two passes each: guided
    // generation (a schema with one `title` string) refused 4 of 24 requests
    // under the default guardrails and the same 4 under
    // `permissiveContentTransformations`; a plain String answer refused none
    // under either, and its titles were as clean. Measured again for a title
    // and a source on 174 made-up first pages: a `@Generable` structure of
    // the two was refused 8 times (4 of the 12 sensitive pages, a cemetery
    // form) and took 15% longer; two plain text lines were refused never.
    // So the answer is a String, and the guardrails stay the default
    // (DESIGN.md, "Model-written names").
    let model = SystemLanguageModel.default
    if let down = unavailability(model) {
        emit(["error": "unavailable", "reason": down["reason"] ?? "unknown"])
        return 0
    }
    do {
        let context = model.contextSize
        // The window less room for the answer: the hard limit.
        let limit = context - reserveTokens
        let fixed = try await model.tokenCount(for: Instructions(instructions))
        var tokens = try await model.tokenCount(for: Prompt(head + text + tail)) + fixed
        var cut = false
        // Measured, not guessed: shorten the text by a tenth more than the
        // excess each round, from its end, until it fits the budget.
        let target = min(budget, limit)
        var rounds = 0
        while tokens > target && rounds < 8 {
            let over = Double(tokens - target)
            let share = max(0.1, 1.0 - (over / Double(max(tokens, 1))) * 1.1)
            let keep = Int(Double(text.count) * min(share, 0.9))
            text = shortened(text, keep: keep)
            cut = true
            if text.isEmpty { break }
            tokens = try await model.tokenCount(for: Prompt(head + text + tail)) + fixed
            rounds += 1
        }
        if text.isEmpty || tokens > limit {
            emit(["error": "context"])
            return 0
        }
        let session = LanguageModelSession(model: model, instructions: Instructions(instructions))
        let options = GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 96)
        let response = try await session.respond(
            to: Prompt(head + text + tail), options: options)
        emit([
            "title": response.content, "context": context, "tokens": tokens, "cut": cut,
            "kept": text.utf8.count,
        ])
    } catch {
        emit(["error": kind(of: error)])
    }
    return 0
}

func run() async -> Int32 {
    guard CommandLine.arguments.count == 2 else {
        emit(["error": "failed"])
        return 2
    }
    switch CommandLine.arguments[1] {
    case "check":
        let model = SystemLanguageModel.default
        emit(unavailability(model) ?? ["status": "available", "context": model.contextSize])
        return 0
    case "name":
        let input = FileHandle.standardInput.readDataToEndOfFile()
        guard let request = (try? JSONSerialization.jsonObject(with: input)) as? [String: Any] else {
            emit(["error": "failed"])
            return 2
        }
        return await name(request)
    default:
        emit(["error": "failed"])
        return 2
    }
}

exit(await run())
