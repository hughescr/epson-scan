# Working rules for this project

`scand` scans duplex sheets from a network sheet-fed scanner, removes show-through, drops blank sides, reads the pages with Apple Vision and two local engines, and writes small searchable PDFs. README.md says how to use it; DESIGN.md says how it is built.

## Requirements that never change silently

- Show-through (print from the other face seen through the paper) is removed from the page pixels before the blank check, before every reader, and in the PDF's visible picture. It is never optional and never replaced by a counting rule.
- Fold creases are a separate cause of dark pixels and keep their own handling.
- Dropping a side that has content is the unacceptable failure. Keeping a blank side is the safe one. Never lose ink, stamps (also coloured), ticks, ruled lines, signatures or normal-pressure pencil. Faint pencil at the limit of detection and a lone dark dot may be lost.
- Pages in non-Latin scripts are low priority; leave them out of reading-accuracy judgements.
- If a requirement seems impossible or wrong, say so and ask. Do not substitute a different one.

## Before briefing any builder

1. Re-read the GitHub issue for the work, including its comments. Design decisions and measured results live there.
2. Look in `private/` for earlier work on the same problem (measuring programs, approved pictures, result tables). An approved result is the reference: production code must reproduce it, and a brief must name it.
3. State in the brief what was approved and where it is. A brief written from memory or from a summary alone is not acceptable.

## Records

- Designs, proposals, measurements and rejected approaches go into GitHub issues and their comments, never into files or branches.
- README.md and DESIGN.md describe what is built now. No history, no paths not taken, no "previously".
- The repository is public. Tracked files, commit messages and issues never contain local paths, personal names, serial numbers, document names or text recognised from scans. Results are reported as numbers only.

## Private data

- `private/` is git-ignored and holds real scans, measurement programs and their outputs. Nothing in it is committed, uploaded or described.
- Keep: `private/scans/` (the test sets), the approved show-through reference and its sample pictures. Experiment outputs may be deleted once their numbers are in an issue.

## How to work

- The main session directs; agents build, measure and review. Hand whole phases to a director agent that may delegate further. Reports to the main session are one page, with detail in a file under `private/` or in an issue.
- One independent review by another model family for any change that can lose marks or drop sides.
- After a change, run only the tests that cover it. Run the full suite once before a merge or release.
- Edit tracked files with the editing tools only: no in-place shell rewrites and no `cargo fmt` rewriting (`cargo fmt --check`, then fix by hand).
- Python is a last resort. Hot loops are row-wise and batch-first.
- Decide low-level mechanisms yourself; ask the owner only about product behaviour.

## Git and releases

- Git flow: `develop` is the default branch, `main` holds releases, tags are `x.y.z` without a `v`.
- Feature branches carry a short series of commits, one per real feature, each containing only final code.
- Push, tag and release only when the owner asks for that action.
- Installing over the running app in `/Applications` needs the owner's approval each time.

## Environment notes

- Identifiers and service labels use the prefix `com.rungie.`.
- The real Apple Vision reader, `gh`, `launchctl` and anything under `~/Library` do not work inside the command sandbox.
- Page decoding is forced to the software JPEG decoder so that pixel decisions are the same in every process; do not remove that setting.
