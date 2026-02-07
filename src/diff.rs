use crate::planner::FileChange;
use crate::ui;
use anyhow::{Context, Result};
use similar::TextDiff;
use std::path::Path;
use std::process::Command;
use tempfile::NamedTempFile;

#[derive(Debug, Clone, Copy)]
pub struct DiffStats {
    pub files: usize,
    pub hunks: usize,
    pub additions: usize,
    pub deletions: usize,
}

pub struct RenderedDiff {
    pub plain: String,
    pub colored: String,
    pub stats: DiffStats,
}

pub fn render_diff(changes: &[FileChange], prefer_git: bool) -> Result<RenderedDiff> {
    let mut plain = String::new();

    for change in changes {
        let file_diff = if prefer_git {
            match git_diff_for_file(change) {
                Ok(d) if !d.trim().is_empty() => d,
                _ => fallback_diff_for_file(change),
            }
        } else {
            fallback_diff_for_file(change)
        };
        plain.push_str(&file_diff);
        if !file_diff.ends_with('\n') {
            plain.push('\n');
        }
    }

    let stats = diff_stats(&plain, changes.len());
    let colored = ui::colorize_diff(&plain);

    Ok(RenderedDiff {
        plain,
        colored,
        stats,
    })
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

fn diff_stats(diff_text: &str, files: usize) -> DiffStats {
    let mut additions = 0usize;
    let mut deletions = 0usize;
    let mut hunks = 0usize;

    for line in diff_text.lines() {
        if line.starts_with("@@") {
            hunks += 1;
        } else if line.starts_with('+') && !line.starts_with("+++") {
            additions += 1;
        } else if line.starts_with('-') && !line.starts_with("---") {
            deletions += 1;
        }
    }

    DiffStats {
        files,
        hunks,
        additions,
        deletions,
    }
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
    let diff = stdout
        .replace(tmp_path.as_ref(), &change.file_path)
        .replace("a/./", "a/")
        .replace("b/./", "b/");
    Ok(diff)
}

fn fallback_diff_for_file(change: &FileChange) -> String {
    let display_path = change.file_path.trim_start_matches("./");
    let diff = TextDiff::from_lines(&change.original, &change.updated);
    let mut out = String::new();
    out.push_str(&format!("diff -- {display_path}\n"));
    out.push_str(&format!("--- a/{display_path}\n"));
    out.push_str(&format!("+++ b/{display_path}\n"));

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
                for (_, value) in change.iter_strings_lossy() {
                    line.push_str(value.as_ref());
                }
                out.push(sign);
                out.push_str(&line);
            }
        }
    }

    out
}
