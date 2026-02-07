use crate::planner::FileChange;
use anyhow::{Context, Result};
use similar::TextDiff;
use std::path::Path;
use std::process::Command;
use tempfile::NamedTempFile;

pub fn render_diff(changes: &[FileChange], prefer_git: bool) -> Result<String> {
    let mut out = String::new();

    for change in changes {
        let file_diff = if prefer_git {
            match git_diff_for_file(change) {
                Ok(d) if !d.trim().is_empty() => d,
                _ => fallback_diff_for_file(change),
            }
        } else {
            fallback_diff_for_file(change)
        };
        out.push_str(&file_diff);
        if !file_diff.ends_with('\n') {
            out.push('\n');
        }
    }

    Ok(out)
}

pub fn is_git_repo(path: &Path) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(path)
        .arg("rev-parse")
        .arg("--is-inside-work-tree")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn git_diff_for_file(change: &FileChange) -> Result<String> {
    let mut tmp = NamedTempFile::new().context("failed to create temp file for git diff")?;
    use std::io::Write as _;
    tmp.write_all(change.updated.as_bytes())
        .context("failed to write temp content")?;

    let output = Command::new("git")
        .arg("diff")
        .arg("--no-index")
        .arg("--")
        .arg(&change.file_path)
        .arg(tmp.path())
        .output()
        .context("failed to run git diff")?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let tmp_path = tmp.path().to_string_lossy();
    Ok(stdout.replace(tmp_path.as_ref(), &change.file_path))
}

fn fallback_diff_for_file(change: &FileChange) -> String {
    let diff = TextDiff::from_lines(&change.original, &change.updated);
    let mut out = String::new();
    out.push_str(&format!("diff -- {}\n", change.file_path));
    out.push_str(&format!("--- a/{}\n", change.file_path));
    out.push_str(&format!("+++ b/{}\n", change.file_path));

    for group in diff.grouped_ops(3) {
        out.push_str("@@\n");
        for op in group {
            for change in diff.iter_inline_changes(&op) {
                let sign = match change.tag() {
                    similar::ChangeTag::Delete => '-',
                    similar::ChangeTag::Insert => '+',
                    similar::ChangeTag::Equal => ' ',
                };
                let mut line = String::new();
                for (emphasized, value) in change.iter_strings_lossy() {
                    if emphasized {
                        line.push_str(value.as_ref());
                    } else {
                        line.push_str(value.as_ref());
                    }
                }
                out.push(sign);
                out.push_str(&line);
            }
        }
    }

    out
}
