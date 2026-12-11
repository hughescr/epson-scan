//! The Rust detokeniser against the reference: mlx-vlm's greedy tokens
//! (stop tokens removed) must decode to exactly the reference `text.md`
//! (Hugging Face `tokenizer.decode`). No GPU needed, but the dumps are made
//! with one; without them the test prints `SKIPPED:` (`refdump::present`).

use ovis_engine::refdump::{self, RefCase};
use ovis_engine::text::STOP;
use ovis_engine::tokenizer::Detokenizer;

#[test]
fn detokenizer_matches_reference_text() {
    if !refdump::present(&["bf16", "f32"]) {
        return;
    }
    let d = Detokenizer::load(&ovis_engine::default_model_dir()).unwrap();
    let mut checked = 0;
    for variant in ["bf16", "f32"] {
        let root = refdump::ref_root().join(variant);
        let mut dirs: Vec<_> = std::fs::read_dir(&root).unwrap_or_else(|e| panic!("{}: {e} (run ref/ovis_ref.py dump)", root.display())).flatten().collect();
        dirs.sort_by_key(|e| e.file_name());
        for ent in dirs {
            let rc = RefCase::open(&ent.path()).unwrap();
            let toks: Vec<i32> = rc.i32("tokens").unwrap().into_iter().filter(|t| !STOP.contains(t)).collect();
            let want = std::fs::read_to_string(ent.path().join("text.md")).unwrap();
            let got = d.decode(&toks);
            println!("{variant}/{:20} {} tokens, {} chars, identical {}", rc.index.image, toks.len(), got.chars().count(), got == want);
            assert_eq!(got, want, "{variant}/{}", rc.index.image);
            checked += 1;
        }
    }
    assert!(checked >= 6);
}
