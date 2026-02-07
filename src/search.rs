use crate::types::SearchCandidate;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn run_rg_search(
    root: &Path,
    regex_pattern: &str,
    globs: &[String],
    exts: &[String],
    context_lines: usize,
    max_matches_per_file: usize,
) -> Result<Vec<SearchCandidate>> {
    let mut cmd = Command::new("rg");
    cmd.arg("--json")
        .arg("--line-number")
        .arg("--color")
        .arg("never")
        .arg("-e")
        .arg(regex_pattern);

    for ext in exts {
        let normalized = ext.trim().trim_start_matches('.');
        if !normalized.is_empty() {
            cmd.arg("-g").arg(format!("*.{normalized}"));
        }
    }

    for glob in globs {
        cmd.arg("-g").arg(glob);
    }

    cmd.arg(root);

    let output = cmd
        .output()
        .with_context(|| format!("failed to run ripgrep with pattern `{regex_pattern}`"))?;

    if output.status.code().unwrap_or(2) > 1 {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ripgrep failed: {stderr}");
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut matches = Vec::new();
    let mut next_id = 1usize;
    let mut per_file_count: HashMap<String, usize> = HashMap::new();
    let mut file_cache: HashMap<String, Vec<String>> = HashMap::new();

    for line in stdout.lines() {
        let Ok(v): Result<Value, _> = serde_json::from_str(line) else {
            continue;
        };

        if v.get("type").and_then(Value::as_str) != Some("match") {
            continue;
        }

        let data = &v["data"];
        let Some(path_text) = data["path"]["text"].as_str() else {
            continue;
        };
        let Some(line_number) = data["line_number"].as_u64() else {
            continue;
        };
        let Some(line_text) = data["lines"]["text"].as_str() else {
            continue;
        };
        let submatches = data["submatches"].as_array().cloned().unwrap_or_default();

        let entry = per_file_count.entry(path_text.to_string()).or_insert(0);

        for sm in submatches {
            if *entry >= max_matches_per_file {
                continue;
            }

            let Some(start) = sm["start"].as_u64() else {
                continue;
            };
            let Some(end) = sm["end"].as_u64() else {
                continue;
            };
            let Some(matched_text) = sm["match"]["text"].as_str() else {
                continue;
            };

            let context_snippet = read_context_snippet(
                root,
                path_text,
                line_number as usize,
                context_lines,
                &mut file_cache,
            )
            .unwrap_or_default();

            matches.push(SearchCandidate {
                id: next_id,
                file_path: path_text.to_string(),
                line_number: line_number as usize,
                start_byte: start as usize,
                end_byte: end as usize,
                matched_text: matched_text.to_string(),
                line_text: line_text.to_string(),
                context_snippet,
            });
            next_id += 1;
            *entry += 1;
        }
    }

    Ok(matches)
}

fn read_context_snippet(
    root: &Path,
    file_path: &str,
    line_number: usize,
    context_lines: usize,
    cache: &mut HashMap<String, Vec<String>>,
) -> Option<String> {
    if !cache.contains_key(file_path) {
        let file_abs = resolve_path(root, file_path);
        let content = fs::read_to_string(file_abs).ok()?;
        let lines = content.lines().map(ToOwned::to_owned).collect::<Vec<_>>();
        cache.insert(file_path.to_string(), lines);
    }

    let lines = cache.get(file_path)?;
    if lines.is_empty() {
        return Some(String::new());
    }

    let idx = line_number.saturating_sub(1);
    let start = idx.saturating_sub(context_lines);
    let end = (idx + context_lines + 1).min(lines.len());

    let mut out = String::new();
    for (offset, line) in lines[start..end].iter().enumerate() {
        let n = start + offset + 1;
        out.push_str(&format!("{n:>6}: {line}\n"));
    }

    Some(out)
}

fn resolve_path(root: &Path, file_path: &str) -> PathBuf {
    let candidate = PathBuf::from(file_path);
    if candidate.is_absolute() {
        return candidate;
    }

    if candidate.exists() {
        return candidate;
    }

    root.join(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_relative_path() {
        let p = resolve_path(Path::new("."), "src/main.rs");
        assert!(p.ends_with("src/main.rs"));
    }
}
