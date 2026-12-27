//! Codex's own patch format, as small models write it.
//!
//! Codex takes a patch between `*** Begin Patch` and `*** End Patch`, and finds the place by the lines around a change.
//! Models have read far more of git's diffs: they number the lines (`@@ -3,7 +3,7 @@`), name the file a second time
//! (`---`, `+++`), or leave out the first or last line. Codex refuses each of those and the model sends the same patch
//! again. What is meant is clear, so it is put in Codex's words here. A patch already in them passes unchanged, and
//! what is not clear stays as it is: Codex then says what is wrong.

/// The name Codex gives its editing tool.
pub const TOOL: &str = "apply_patch";

const BEGIN: &str = "*** Begin Patch";
const END: &str = "*** End Patch";
const END_OF_FILE: &str = "*** End of File";

enum Part {
    Before,
    /// A new file. Every line starts with `+`; the first one shows whether the model knew.
    Add { marked: Option<bool> },
    /// Changes in a file: its name, and whether the first change was reached.
    Update { file: String, reached: bool },
    Delete,
}

pub fn mend(patch: &str) -> String {
    in_codex_words(patch).unwrap_or_else(|| patch.to_string())
}

/// None when it is not clear what is meant: a guess could write a line of the format into the person's file.
fn in_codex_words(patch: &str) -> Option<String> {
    let mut out = vec![BEGIN.to_string()];
    let mut part = Part::Before;
    let mut ended = false;
    for (n, line) in patch.trim().lines().enumerate() {
        if line.trim_end() == BEGIN && (n == 0 || ended) {
            // Several patches in one call are one patch over several files.
            (part, ended) = (Part::Before, false);
            continue;
        }
        if ended {
            // After the end: only the fence of a code block, or nothing.
            if line.trim().is_empty() || line.trim() == "```" {
                continue;
            }
            return None;
        }
        if line.trim_end() == END {
            ended = true;
            continue;
        }
        if let Some(next) = part_of(line) {
            part = next;
            out.push(line.to_string());
            continue;
        }
        match &mut part {
            Part::Before => return None,
            Part::Add { marked: None } if line_numbers(line).is_some() => {}
            Part::Add { .. } if line.trim_end() == END_OF_FILE => {}
            Part::Add { .. } if line.starts_with("*** ") => return None,
            Part::Add { marked } => {
                let known = *marked.get_or_insert(line.starts_with('+'));
                out.push(if known && line.starts_with('+') { line.to_string() } else { format!("+{line}") });
            }
            Part::Update { file, reached: false } if names_the_file(line, file) => {}
            Part::Update { reached: false, .. } if line.starts_with("*** ") && !line.starts_with("*** Move to: ") => {}
            Part::Update { reached, .. } => {
                *reached |= !line.starts_with("*** ");
                out.push(line_numbers(line).unwrap_or_else(|| line.to_string()));
            }
            Part::Delete => out.push(line.to_string()),
        }
    }
    out.push(END.to_string());
    (out.len() > 2).then(|| out.join("\n"))
}

fn part_of(line: &str) -> Option<Part> {
    if let Some(file) = line.strip_prefix("*** Update File: ") {
        return Some(Part::Update { file: file.trim().to_string(), reached: false });
    }
    if line.starts_with("*** Add File: ") {
        return Some(Part::Add { marked: None });
    }
    line.starts_with("*** Delete File: ").then_some(Part::Delete)
}

/// `@@ -3,7 +3,7 @@ fn main` without its numbers: `@@ fn main`. None for a line without them.
fn line_numbers(line: &str) -> Option<String> {
    let mut words = line.strip_prefix("@@ ")?.split_whitespace();
    let numbers = |word: Option<&str>, sign: char| {
        word.and_then(|word| word.strip_prefix(sign)).is_some_and(|range| !range.is_empty() && range.chars().all(|c| c.is_ascii_digit() || c == ','))
    };
    if !numbers(words.next(), '-') || !numbers(words.next(), '+') {
        return None;
    }
    let place = line.splitn(3, "@@").nth(2).unwrap_or_default().trim();
    Some(if place.is_empty() { "@@".to_string() } else { format!("@@ {place}") })
}

/// git's two lines above a change, `--- a/file` and `+++ b/file`.
fn names_the_file(line: &str, file: &str) -> bool {
    let Some(named) = line.strip_prefix("--- ").or_else(|| line.strip_prefix("+++ ")) else { return false };
    let named = named.trim();
    named == file || named.strip_prefix("a/").or_else(|| named.strip_prefix("b/")) == Some(file)
}

#[cfg(test)]
mod tests {
    use super::mend;

    #[test]
    fn a_patch_in_codex_words_passes_unchanged() {
        for patch in [
            "*** Begin Patch\n*** Update File: a.rs\n@@ fn main\n one\n-two\n+three\n\n four\n*** End of File\n*** End Patch",
            "*** Begin Patch\n*** Add File: a.md\n+# One\n+\n+--- two\n*** Delete File: b.md\n*** End Patch",
            "*** Begin Patch\n*** Update File: a.sql\n*** Move to: b.sql\n@@\n--- old note\n+++ new note\n*** End Patch",
        ] {
            assert_eq!(mend(patch), patch);
        }
    }

    #[test]
    fn git_line_numbers_and_file_names_go() {
        let git = "*** Begin Patch\n*** Update File: src/a.rs\n--- a/src/a.rs\n+++ b/src/a.rs\n@@ -1,3 +1,3 @@\n one\n-two\n+three\n@@ -20 +20,2 @@ fn end() {\n+four\n*** End Patch";
        assert_eq!(mend(git), "*** Begin Patch\n*** Update File: src/a.rs\n@@\n one\n-two\n+three\n@@ fn end() {\n+four\n*** End Patch");
    }

    #[test]
    fn a_missing_first_or_last_line_is_added() {
        let whole = "*** Begin Patch\n*** Update File: a.rs\n@@\n-two\n+three\n*** End Patch";
        assert_eq!(mend("*** Update File: a.rs\n@@\n-two\n+three\n*** End Patch\n"), whole);
        assert_eq!(mend("*** Update File: a.rs\r\n*** Lines\r\n@@\r\n-two\r\n+three"), whole);
    }

    #[test]
    fn a_new_file_written_plainly_gets_its_marks() {
        let whole = "*** Begin Patch\n*** Add File: a.py\n+x = 1\n+\n++y\n*** End Patch";
        assert_eq!(mend("*** Begin Patch\n*** Add File: a.py\nx = 1\n\n+y\n*** End Patch"), whole);
        assert_eq!(mend("*** Begin Patch\n*** Add File: a.py\n@@ -0,0 +1,3 @@\n+x = 1\n\n++y\n*** End Patch"), whole);
    }

    #[test]
    fn what_is_not_a_patch_stays() {
        for text in ["", "+ line", "s/a/b/", "*** Begin Patch\nprint(1)\n*** End Patch"] {
            assert_eq!(mend(text), text);
        }
    }

    #[test]
    fn two_patches_in_one_call_are_one() {
        let two = "*** Begin Patch\n*** Add File: a.md\n+x\n*** End Patch\n*** Begin Patch\n*** Add File: b.md\n+y\n*** End Patch";
        assert_eq!(mend(two), "*** Begin Patch\n*** Add File: a.md\n+x\n*** Add File: b.md\n+y\n*** End Patch");
    }

    #[test]
    fn a_line_of_the_format_never_lands_in_a_file() {
        let whole = "*** Begin Patch\n*** Add File: a.md\n+x\n*** End Patch";
        assert_eq!(mend(&format!("{whole}\n```")), whole);
        assert_eq!(mend(&format!("{whole}\n\n")), whole);
        for unclear in [
            format!("{whole}\nDone, the file is there."),
            format!("{whole}\n*** End Patch"),
            "*** Begin Patch\n*** Add File: a.md\n+x\n*** Begin Patch\n*** Add File: b.md\n+y\n*** End Patch".to_string(),
            "*** Begin Patch\n*** Add File: a.md\nx\n*** Change Line\ny\n*** End Patch".to_string(),
        ] {
            assert_eq!(mend(&unclear), unclear);
        }
    }

    #[test]
    fn a_file_may_hold_such_lines_itself() {
        let marked = "*** Begin Patch\n*** Add File: how.md\n+*** Begin Patch\n+*** Update File: a\n+*** End Patch\n+after\n*** End Patch";
        assert_eq!(mend(marked), marked);
        let changed = "*** Begin Patch\n*** Update File: how.md\n@@\n *** Begin Patch\n-*** End Patch\n+*** End Patch now\n*** End Patch";
        assert_eq!(mend(changed), changed);
        let plain = "*** Begin Patch\n*** Add File: how.md\nStart:\n*** Begin Patch\n*** End Patch\nafter\n*** End Patch";
        assert_eq!(mend(plain), plain);
    }
}
