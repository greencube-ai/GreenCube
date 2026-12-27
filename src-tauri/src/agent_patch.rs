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

/// What a line above a change or a new file says is to happen to a file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Add,
    Update,
    Delete,
}

pub fn mend(patch: &str) -> String {
    in_codex_words(patch).unwrap_or_else(|| patch.to_string())
}

/// None when it is not clear what is meant: a guess could write a line of the format into the person's file.
fn in_codex_words(patch: &str) -> Option<String> {
    let lines: Vec<&str> = patch.trim().lines().collect();
    let mut out = vec![BEGIN.to_string()];
    let mut at = usize::from(lines.first()?.trim_end() == BEGIN);
    while at < lines.len() {
        let (kind, file, after) = match heading(lines[at]) {
            Some((kind, file)) => (kind, file, at + 1),
            None => git_heading(&lines[at..]).map(|(kind, file)| (kind, file, at + 2))?,
        };
        let end = (after..lines.len()).find(|&n| is_end(lines[n]) || heading(lines[n]).is_some()).unwrap_or(lines.len());
        let body = &lines[after..end];
        // The same heading twice, with nothing between, is one.
        let doubled = body.is_empty() && lines.get(end) == Some(&lines[at]);
        if !doubled {
            match kind {
                Kind::Add => new_file(file, body, &mut out)?,
                Kind::Update => changes(file, body, &mut out),
                Kind::Delete => out.push(format!("*** Delete File: {file}")),
            }
        }
        at = end;
        if at < lines.len() && is_end(lines[at]) {
            at = after_the_end(&lines, at + 1, kind)?;
        }
    }
    out.push(END.to_string());
    (out.len() > 2).then(|| out.join("\n"))
}

fn is_end(line: &str) -> bool {
    line.trim_end() == END
}

/// Where the next patch of the same call starts: several are one patch over several files. Behind the last one only a
/// blank line, the fence of a code block or, in a change, the last line once more may stand.
fn after_the_end(lines: &[&str], from: usize, kind: Kind) -> Option<usize> {
    for (n, line) in lines.iter().enumerate().skip(from) {
        if line.trim_end() == BEGIN {
            return Some(n + 1);
        }
        let again = kind == Kind::Update && is_end(line);
        if !again && !line.trim().is_empty() && line.trim() != "```" {
            return None;
        }
    }
    Some(lines.len())
}

fn heading(line: &str) -> Option<(Kind, &str)> {
    [("*** Add File: ", Kind::Add), ("*** Update File: ", Kind::Update), ("*** Delete File: ", Kind::Delete)]
        .into_iter()
        .find_map(|(start, kind)| Some((kind, line.strip_prefix(start)?.trim())))
}

/// git's own two lines in place of a heading: `--- a/file` and `+++ b/file`, or `/dev/null` first for a new file.
fn git_heading<'a>(lines: &[&'a str]) -> Option<(Kind, &'a str)> {
    let old = lines.first()?.strip_prefix("--- ")?.trim();
    let new = lines.get(1)?.strip_prefix("+++ ")?.trim();
    let file = new.strip_prefix("b/").unwrap_or(new);
    if old == "/dev/null" {
        return Some((Kind::Add, file));
    }
    (old.strip_prefix("a/").unwrap_or(old) == file).then_some((Kind::Update, file))
}

/// Every line of a new file starts with `+`. All of them do or none does; anything between is not clear.
fn new_file(file: &str, body: &[&str], out: &mut Vec<String>) -> Option<()> {
    out.push(format!("*** Add File: {file}"));
    let first = body.iter().position(|line| !line.trim().is_empty() && line.trim_end() != "@@" && line_numbers(line).is_none());
    let body: Vec<&str> = body.iter().skip(first.unwrap_or(body.len())).copied().filter(|line| line.trim_end() != END_OF_FILE).collect();
    let written = || body.iter().filter(|line| !line.trim().is_empty());
    let marked = written().all(|line| line.starts_with('+'));
    if !marked && written().any(|line| line.starts_with('+') || line.starts_with("*** ") || line.trim() == END) {
        return None;
    }
    out.extend(body.iter().map(|line| if line.starts_with('+') { line.to_string() } else { format!("+{line}") }));
    Some(())
}

fn changes(file: &str, body: &[&str], out: &mut Vec<String>) {
    out.push(format!("*** Update File: {file}"));
    // The last line, indented like the lines above it, is not a line of the file.
    let body = if body.last().is_some_and(|line| line.trim() == END) { &body[..body.len() - 1] } else { body };
    let mut reached = false;
    for line in body {
        if !reached {
            // Codex deletes a file that is moved to its own name.
            let moves = line.strip_prefix("*** Move to: ").is_some_and(|to| plain_path(to) != plain_path(file));
            if line.trim().is_empty() || names_the_file(line, file) || (line.starts_with("*** ") && !moves) {
                continue;
            }
            reached = !moves;
        }
        out.push(line_numbers(line).unwrap_or_else(|| line.to_string()));
    }
}

fn plain_path(path: &str) -> String {
    let path = path.trim().replace('\\', "/");
    path.strip_prefix("./").unwrap_or(&path).to_string()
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
        let whole = "*** Begin Patch\n*** Add File: a.py\n+x = 1\n+\n+y = 2\n*** End Patch";
        for written in [
            "*** Begin Patch\n*** Add File: a.py\nx = 1\n\ny = 2\n*** End Patch",
            "*** Begin Patch\n*** Add File: a.py\n@@ -0,0 +1,3 @@\n+x = 1\n\n+y = 2\n*** End Patch",
            "*** Begin Patch\n*** Add File: a.py\n@@\n+x = 1\n+\n+y = 2\n*** End Patch",
            "*** Begin Patch\n*** Add File: a.py\n*** Add File: a.py\n\n@@ -1,0 +1,3 @@\n+x = 1\n+\n+y = 2\n*** End Patch",
            "*** Begin Patch\n--- /dev/null\n+++ b/a.py\n@@ -0,0 +1,3 @@\n+x = 1\n+\n+y = 2\n*** End Patch",
        ] {
            assert_eq!(mend(written), whole);
        }
        // Some lines marked and some not: nobody can tell which of the marks belong to the file.
        let mixed = "*** Begin Patch\n*** Add File: a.py\nx = 1\n+y = 2\n*** End Patch";
        assert_eq!(mend(mixed), mixed);
    }

    #[test]
    fn a_file_moved_to_its_own_name_stays() {
        for own in ["src/a.rs", "./src/a.rs", "src\\a.rs"] {
            let moved = format!("*** Begin Patch\n*** Update File: src/a.rs\n*** Move to: {own}\n@@\n-two\n+three\n*** End Patch");
            assert_eq!(mend(&moved), "*** Begin Patch\n*** Update File: src/a.rs\n@@\n-two\n+three\n*** End Patch");
        }
    }

    #[test]
    fn a_git_diff_inside_the_two_lines_is_a_patch() {
        let git = "*** Begin Patch\n--- a/a.rs\n+++ b/a.rs\n@@ -1,2 +1,2 @@\n one\n-two\n+three\n *** End Patch";
        assert_eq!(mend(git), "*** Begin Patch\n*** Update File: a.rs\n@@\n one\n-two\n+three\n*** End Patch");
        assert_eq!(mend(&format!("{git}\n*** End Patch")), mend(git));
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
