//! A prepared page's words as the text layer holds them, kept so that the
//! dispute tiebreaker can read them in context and correct them afterwards.
//!
//! The words of a page are numbered in layout order (all words of the first
//! block's lines, then of the second's, and so on), the order [`correct`]
//! and the pipeline's summaries use. A [`TextLayer`] keeps Vision's page and
//! its layout, and the current text of every word (`None` once a word is
//! removed); it can say where a word sits ([`TextLayer::locate`]), print the
//! page's blocks with numbered gaps in place of chosen words
//! ([`TextLayer::block_texts`]), take edits ([`TextLayer::apply`]) and
//! rebuild the PDF lines ([`TextLayer::lines`]). Positions always stay
//! Vision's: an edit changes a word's text or leaves it out, never moves it.
//!
//! [`correct`]: crate::correct

use std::collections::HashMap;

use super::corner_fit;
use super::rows::{LineGroup, merge_rows};
use crate::layout::Layout;
use crate::pdf;
use crate::vision;

/// Where a word of the page sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordPos {
    /// The Vision line (an index into [`vision::Page::lines`]).
    pub line: usize,
    /// The word's index within that line.
    pub index: usize,
    /// The layout block that holds the line.
    pub block: usize,
}

/// A change to one word of the text layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WordEdit {
    /// Use this text for the word.
    Replace {
        /// The word's number in layout order.
        word: usize,
        /// The new text.
        text: String,
    },
    /// Leave the word out of the text layer.
    Remove {
        /// The word's number in layout order.
        word: usize,
    },
}

/// The words of one page with their current text. See the module docs.
#[derive(Debug, Clone, PartialEq)]
pub struct TextLayer {
    vision: vision::Page,
    layout: Layout,
    positions: Vec<WordPos>,
    texts: Vec<Option<String>>,
}

impl TextLayer {
    /// The text layer of `vision` as grouped by `layout`, with `texts[n]` the
    /// text of word `n` in layout order (one per word; extra entries are
    /// ignored and missing ones are empty words).
    #[must_use]
    pub fn new(vision: vision::Page, layout: Layout, texts: Vec<String>) -> Self {
        // The block of each position in the layout order.
        let mut block_at = vec![0; layout.order.len()];
        for (block, b) in layout.blocks.iter().enumerate() {
            for slot in block_at.get_mut(b.range.clone()).into_iter().flatten() {
                *slot = block;
            }
        }
        let mut positions = Vec::new();
        for (&line, &block) in layout.order.iter().zip(&block_at) {
            let words = vision.lines.get(line).map_or(0, |l| l.words.len());
            positions.extend((0..words).map(|index| WordPos { line, index, block }));
        }
        let mut texts: Vec<Option<String>> = texts.into_iter().map(Some).collect();
        texts.resize(positions.len(), Some(String::new()));
        texts.truncate(positions.len());
        Self {
            vision,
            layout,
            positions,
            texts,
        }
    }

    /// Vision's page.
    #[must_use]
    pub fn vision(&self) -> &vision::Page {
        &self.vision
    }

    /// The number of words.
    #[must_use]
    pub fn len(&self) -> usize {
        self.texts.len()
    }

    /// Whether the page has no words.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.texts.is_empty()
    }

    /// The number of words that were removed.
    #[must_use]
    pub fn removed(&self) -> usize {
        self.texts.iter().filter(|t| t.is_none()).count()
    }

    /// The number of layout blocks.
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.layout.blocks.len()
    }

    /// Where word `word` sits; `None` if there is no such word.
    #[must_use]
    pub fn locate(&self, word: usize) -> Option<WordPos> {
        self.positions.get(word).copied()
    }

    /// The current text of `word`; `None` if it is removed or does not exist.
    #[must_use]
    pub fn text(&self, word: usize) -> Option<&str> {
        self.texts.get(word)?.as_deref()
    }

    /// The text of each layout block, in block order: the block's lines one
    /// per line of text, each line's words separated by a space. A word
    /// whose number is a key of `gaps` is printed as `[[n]]` for its value
    /// `n` instead of its text; a removed word is left out.
    #[must_use]
    pub fn block_texts(&self, gaps: &HashMap<usize, usize>) -> Vec<String> {
        // Per block, per line, the words that are printed.
        let mut blocks: Vec<Vec<(usize, Vec<String>)>> = vec![Vec::new(); self.layout.blocks.len()];
        for (word, pos) in self.positions.iter().enumerate() {
            let printed = match gaps.get(&word) {
                Some(number) => Some(format!("[[{number}]]")),
                None => self.texts[word].clone(),
            };
            let Some(block) = blocks.get_mut(pos.block) else {
                continue;
            };
            if block.last().is_none_or(|(line, _)| *line != pos.line) {
                block.push((pos.line, Vec::new()));
            }
            if let (Some(printed), Some((_, words))) = (printed, block.last_mut()) {
                words.push(printed);
            }
        }
        blocks
            .into_iter()
            .map(|lines| {
                lines
                    .into_iter()
                    .filter(|(_, words)| !words.is_empty())
                    .map(|(_, words)| words.join(" "))
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .collect()
    }

    /// Apply the edits (an edit of a word that does not exist is ignored; the
    /// last edit of a word wins) and return how many words changed.
    pub fn apply(&mut self, edits: &[WordEdit]) -> usize {
        let mut original: HashMap<usize, Option<String>> = HashMap::new();
        for edit in edits {
            let (word, new) = match edit {
                WordEdit::Replace { word, text } => (*word, Some(text.clone())),
                WordEdit::Remove { word } => (*word, None),
            };
            if let Some(slot) = self.texts.get_mut(word) {
                original.entry(word).or_insert_with(|| slot.clone());
                *slot = new;
            }
        }
        original
            .iter()
            .filter(|(word, before)| self.texts[**word] != **before)
            .count()
    }

    /// The PDF lines of the page, block by block, from the current texts.
    #[must_use]
    pub fn lines(&self) -> Vec<pdf::Line> {
        // The texts of each Vision line, indexed like `vision.lines`.
        let mut texts: Vec<Vec<Option<String>>> = self
            .vision
            .lines
            .iter()
            .map(|l| vec![None; l.words.len()])
            .collect();
        for (pos, text) in self.positions.iter().zip(&self.texts) {
            if let Some(slot) = texts.get_mut(pos.line).and_then(|t| t.get_mut(pos.index)) {
                slot.clone_from(text);
            }
        }
        let mut lines = Vec::new();
        for block in &self.layout.blocks {
            let groups: Vec<LineGroup> = block
                .lines
                .iter()
                .filter_map(|&i| Some((self.vision.lines.get(i)?, texts.get(i)?)))
                .filter_map(|(line, words)| {
                    let words: Vec<pdf::Word> = line
                        .words
                        .iter()
                        .zip(words)
                        .filter_map(|(w, text)| {
                            Some(pdf::Word::new(
                                text.clone()?,
                                w.bounds.x,
                                w.bounds.y,
                                w.bounds.width,
                                w.bounds.height,
                            ))
                        })
                        .collect();
                    if words.is_empty() {
                        return None;
                    }
                    Some(match corner_fit(&line.corners) {
                        Some(fit) => LineGroup::with_geometry(words, fit),
                        None => LineGroup::new(words),
                    })
                })
                .collect();
            lines.extend(
                merge_rows(groups)
                    .into_iter()
                    .filter_map(LineGroup::into_line),
            );
        }
        lines
    }
}
