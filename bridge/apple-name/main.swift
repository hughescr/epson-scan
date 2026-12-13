// scand-apple-name: the bridge from scand to Apple's language model on this Mac
// (the Foundation Models framework, `SystemLanguageModel`).
//
// A helper program, not a library: scand starts it once per request, from the
// directory of its own executable, writes one JSON object to its stdin and
// reads one JSON line from its stdout (see src/namegen/apple.rs for the other
// side). It contains no network code and opens no file but the page picture a
// request names: it passes the text (and that picture) to the Foundation
// Models service of this Mac.
//
//   scand-apple-name check
//       stdout: {"status":"available","context":N,"image":B}
//               (B: whether a request with a picture would carry it, macOS 27
//               and a model with the vision capability)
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
//       With "image":"<path>" (and "image_max":N, pixels) the request also
//       carries the picture of a JPEG or PNG file: read with ImageIO, scaled
//       so that its longer side is at most image_max as its orientation tag
//       shows it, and attached after the prompt text (Attachment, macOS
//       27), as Apple's examples order them; the tail says that the picture
//       follows. Its tokens count with the text's, and the answer says
//       "image":true, which scand requires before it counts the answer as
//       one with the picture. Without "image" the request is the text-only
//       one above.
//       stdout: {"title":"...","context":N,"tokens":N,"cut":false,"kept":N}
//            or {"error":"<kind>"} with kind one of unavailable, context,
//               refused, language, rate_limited, timeout, failed, and for a
//               request with a picture image_unsupported (a macOS older than
//               27, no vision capability, or the framework refused the
//               attachment) or image_unreadable.
//
// Failures name a kind only, never document text. The exit status is 0 for
// every answer above and 2 for a malformed request.
//
// Needs the macOS 27 SDK to compile (`LanguageModelError`); runs on macOS
// 26.4 and later.

import CoreGraphics
import Foundation
import FoundationModels
import ImageIO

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

/// Whether a request with a picture would carry it: macOS 27 and a model with
/// the vision capability.
func takesPictures(_ model: SystemLanguageModel) -> Bool {
    if #available(macOS 27.0, *) {
        return model.capabilities.contains(.vision)
    }
    return false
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
        // Only a request with a picture asks for a capability or content
        // that a model may lack.
        case .unsupportedCapability, .unsupportedTranscriptContent: return "image_unsupported"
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

/// The picture at `path`, scaled so that its longer side is at most `most`
/// pixels, turned as its orientation tag says; `nil` if it cannot be read.
func loadImage(_ path: String, most: Int) -> CGImage? {
    let url = URL(fileURLWithPath: path) as CFURL
    guard let source = CGImageSourceCreateWithURL(url, nil) else { return nil }
    let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceThumbnailMaxPixelSize: max(most, 1),
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceShouldCacheImmediately: true,
    ]
    return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
}

/// The prompt: `body` alone, or followed by the picture. Measured on 53
/// made-up first pages with the same instructions: the picture after the
/// text gave the right source for 49, before it for 47, and no title in
/// capitals against two.
func prompt(_ body: String, image: CGImage?) -> Prompt {
    if let image, #available(macOS 27.0, *) {
        return Prompt {
            body
            Attachment(image)
        }
    }
    return Prompt(body)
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
    // The page's picture, when the request names one. The framework scales
    // a picture to its own input size (measured: the same 147 tokens from
    // about 700 pixels up to a full 2550 by 3300 scan), so the scale here
    // only bounds the decode.
    var image: CGImage? = nil
    if let path = request["image"] as? String {
        let most = request["image_max"] as? Int ?? 1024
        if #available(macOS 27.0, *), model.capabilities.contains(.vision) {
            guard let loaded = loadImage(path, most: most) else {
                emit(["error": "image_unreadable"])
                return 0
            }
            image = loaded
        } else {
            emit(["error": "image_unsupported"])
            return 0
        }
    }
    do {
        let context = model.contextSize
        // The window less room for the answer: the hard limit.
        let limit = context - reserveTokens
        let fixed = try await model.tokenCount(for: Instructions(instructions))
        var tokens = try await model.tokenCount(for: prompt(head + text + tail, image: image)) + fixed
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
            tokens = try await model.tokenCount(for: prompt(head + text + tail, image: image)) + fixed
            rounds += 1
        }
        if text.isEmpty || tokens > limit {
            emit(["error": "context"])
            return 0
        }
        let session = LanguageModelSession(model: model, instructions: Instructions(instructions))
        let options = GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 96)
        let response = try await session.respond(
            to: prompt(head + text + tail, image: image), options: options)
        var answer: [String: Any] = [
            "title": response.content, "context": context, "tokens": tokens, "cut": cut,
            "kept": text.utf8.count,
        ]
        // The acknowledgement scand requires before it counts an answer as
        // one with the picture: a helper built before pictures never says it.
        if image != nil {
            answer["image"] = true
        }
        emit(answer)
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
        emit(
            unavailability(model) ?? [
                "status": "available", "context": model.contextSize, "image": takesPictures(model),
            ])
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
