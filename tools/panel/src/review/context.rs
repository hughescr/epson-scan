//! The reference text shown with an item: its own line as the reference
//! orders it, the token marked, and at most one line above and one below,
//! each on its own line.
//!
//! A reference line can join pieces that lie apart on the page (the cells of
//! a table row, or, where the readers' order differs from the page's, parts
//! of other lines). Where the located tokens of a line (the anchors,
//! [`super::locate`]) are on different Vision lines, the line is split
//! there: on one row the pieces are cells, shown separated; on another row a
//! piece is a line of its own. The lines shown are the token's piece and
//! the pieces just before and after it. A token whose line order is
//! uncertain (`order_uncertain`) shows only its own cell, and the page says
//! why.

use std::ops::Range;

use serde_json::{Value, json};

use super::locate::{PageMap, display};

/// A reference line split where it crosses rows: rows, each a list of
/// cells, each a list of token indices (tokens in the text, and `k`).
fn split(toks: &[Value], map: &PageMap, line: Range<usize>, k: usize, word: Option<usize>) -> Vec<Vec<Vec<usize>>> {
    let shown = |i: usize| i == k || toks[i].get("in_text").and_then(Value::as_bool).unwrap_or(false);
    let mut rows: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new()]];
    let mut cur: Option<usize> = None;
    for i in line.filter(|&i| shown(i)) {
        let s = map.src_of(i, if i == k { word } else { None });
        if let (Some(c), Some(s)) = (cur, s)
            && c != s
        {
            let row = rows.last_mut().expect("a row");
            if row.last().is_some_and(|c| !c.is_empty()) {
                if map.same_row_src(c, s) {
                    row.push(Vec::new());
                } else {
                    rows.push(vec![Vec::new()]);
                }
            }
        }
        if s.is_some() {
            cur = s;
        }
        rows.last_mut().expect("a row").last_mut().expect("a cell").push(i);
    }
    rows.retain(|r| r.iter().any(|c| !c.is_empty()));
    rows
}

/// A row as JSON: its cells, each a list of texts with the token as
/// `{"tok": text}`.
fn row_json(toks: &[Value], row: &[Vec<usize>], k: usize) -> Value {
    let cells: Vec<Value> = row
        .iter()
        .filter(|c| !c.is_empty())
        .map(|c| {
            let parts: Vec<Value> = c
                .iter()
                .map(|&i| {
                    if i == k {
                        json!({"tok": display(&toks[i])})
                    } else {
                        json!(toks[i].get("text").and_then(Value::as_str).unwrap_or(""))
                    }
                })
                .collect();
            Value::Array(parts)
        })
        .collect();
    Value::Array(cells)
}

/// The context of token `k` (`word`: its Vision word when found): a list of
/// `{"role": "prev" | "own" | "next", "cells": [...]}` and a note (or null).
pub fn context(toks: &[Value], map: &PageMap, k: usize, word: Option<usize>) -> (Value, Value) {
    let lines = &map.lines;
    let l = map.line_of(k);
    let rows = split(toks, map, lines[l].clone(), k, word);
    let at = rows.iter().position(|r| r.iter().any(|c| c.contains(&k))).unwrap_or(0);
    let uncertain = toks[k].get("order_uncertain").and_then(Value::as_bool).unwrap_or(false);
    if uncertain {
        let own: Vec<Vec<usize>> = rows.get(at).into_iter().flatten().filter(|c| c.contains(&k)).cloned().collect();
        let own = if own.is_empty() { vec![vec![k]] } else { own };
        return (
            json!([{"role": "own", "cells": row_json(toks, &own, k)}]),
            json!(
                "line order uncertain: the readers disagree on the order of this line, so only the token's own part of it is shown"
            ),
        );
    }
    let prev = if at > 0 {
        rows.get(at - 1).cloned()
    } else if l > 0 {
        split(toks, map, lines[l - 1].clone(), k, word).pop()
    } else {
        None
    };
    let next = if at + 1 < rows.len() {
        rows.get(at + 1).cloned()
    } else if l + 1 < lines.len() {
        split(toks, map, lines[l + 1].clone(), k, word).into_iter().next()
    } else {
        None
    };
    let mut out = Vec::new();
    if let Some(p) = prev {
        out.push(json!({"role": "prev", "cells": row_json(toks, &p, k)}));
    }
    let own = rows.get(at).cloned().unwrap_or_else(|| vec![vec![k]]);
    out.push(json!({"role": "own", "cells": row_json(toks, &own, k)}));
    if let Some(n) = next {
        out.push(json!({"role": "next", "cells": row_json(toks, &n, k)}));
    }
    (Value::Array(out), Value::Null)
}
