//! The one request every hosted reader gets, and the markers it asks for.
//!
//! The six hosted readers (three Claude models, three OpenAI models through the
//! local proxy) get the same system prompt and the same instruction with each
//! image, whole page or band. Nothing else goes in a request: no file name, no
//! document kind, no reading of another reader.

/// The system prompt (the CLI's `--system-prompt`); the same as scand's
/// readers use.
pub const SYSTEM: &str = "You transcribe scanned text exactly.";

/// The instruction, sent as the text part of the user message after the image.
pub const PROMPT: &str = "Transcribe every visible character in this image exactly as it appears, in reading order, as plain text.

- Keep the line breaks of the image: one output line for each printed or written line.
- Copy everything as it is, including misspellings, wrong arithmetic, odd spacing and unusual punctuation. Do not correct, complete, summarise, translate, explain or describe anything.
- Write [?] in place of any word that is present but cannot be read.
- Transcribe handwriting as written, and put <hw> before and </hw> after each handwritten passage.
- For tables and forms, write each row as one line, cells left to right separated by spaces.
- If the image has no text, reply with nothing.

Reply with the transcription only: no introduction, notes, headings, Markdown or code fences.";

/// The marker for a word that is there but cannot be read.
pub const UNREADABLE: &str = "[?]";

/// The marker that opens a handwritten passage.
pub const HW_OPEN: &str = "<hw>";

/// The marker that closes a handwritten passage.
pub const HW_CLOSE: &str = "</hw>";
