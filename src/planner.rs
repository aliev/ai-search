use crate::types::{
    DecisionAction, LlmDecision, PlanFile, PlanStats, PlannedEdit, SearchCandidate, SkippedItem,
};
use std::collections::{HashMap, HashSet};

pub fn build_plan(
    mut decisions: Vec<LlmDecision>,
    candidates: &[SearchCandidate],
    min_confidence: f32,
) -> PlanBuildResult {
    let by_id: HashMap<usize, &SearchCandidate> = candidates.iter().map(|c| (c.id, c)).collect();
    let mut edits = Vec::new();
    let mut skipped = Vec::new();

    decisions.sort_by_key(|d| d.match_id);

    for d in &decisions {
        let Some(candidate) = by_id.get(&d.match_id) else {
            continue;
        };

        if d.action == DecisionAction::Skip {
            skipped.push(SkippedItem {
                match_id: d.match_id,
                file_path: candidate.file_path.clone(),
                reason: d.reason.clone(),
            });
            continue;
        }

        if d.confidence < min_confidence {
            skipped.push(SkippedItem {
                match_id: d.match_id,
                file_path: candidate.file_path.clone(),
                reason: format!(
                    "confidence {:.2} below threshold {:.2}",
                    d.confidence, min_confidence
                ),
            });
            continue;
        }

        let Some(replacement_text) = d.replacement.clone() else {
            skipped.push(SkippedItem {
                match_id: d.match_id,
                file_path: candidate.file_path.clone(),
                reason: "missing replacement".to_string(),
            });
            continue;
        };

        edits.push(PlannedEdit {
            match_id: d.match_id,
            file_path: candidate.file_path.clone(),
            line_number: candidate.line_number,
            start_byte: candidate.start_byte,
            end_byte: candidate.end_byte,
            original_text: candidate.matched_text.clone(),
            replacement_text,
            reason: d.reason.clone(),
            confidence: d.confidence,
        });
    }

    let (edits, overlap_skips) = remove_overlaps(edits, candidates);
    skipped.extend(overlap_skips);

    let files_touched = edits
        .iter()
        .map(|e| e.file_path.as_str())
        .collect::<HashSet<_>>()
        .len();

    let stats = PlanStats {
        candidates_total: candidates.len(),
        decisions_total: decisions.len(),
        edits_total: edits.len(),
        skipped_total: skipped.len(),
        files_touched,
    };

    PlanBuildResult {
        decisions,
        edits,
        skipped,
        stats,
    }
}

pub struct PlanBuildResult {
    pub decisions: Vec<LlmDecision>,
    pub edits: Vec<PlannedEdit>,
    pub skipped: Vec<SkippedItem>,
    pub stats: PlanStats,
}

pub fn materialize_file_changes(
    plan: &PlanFile,
    read_file: impl Fn(&str) -> std::io::Result<String>,
) -> MaterializedChanges {
    let mut edits_by_file: HashMap<&str, Vec<&PlannedEdit>> = HashMap::new();
    for edit in &plan.edits {
        edits_by_file
            .entry(edit.file_path.as_str())
            .or_default()
            .push(edit);
    }

    let mut changed_files = Vec::new();
    let mut skipped = Vec::new();

    for (file, file_edits) in edits_by_file {
        match read_file(file) {
            Ok(content) => {
                let (result, rejected) = apply_file_edits(&content, &file_edits);
                skipped.extend(rejected.into_iter().map(|reason| SkippedItem {
                    match_id: 0,
                    file_path: file.to_string(),
                    reason,
                }));

                if let Some(updated) = result {
                    changed_files.push(FileChange {
                        file_path: file.to_string(),
                        original: content,
                        updated,
                    });
                }
            }
            Err(err) => skipped.push(SkippedItem {
                match_id: 0,
                file_path: file.to_string(),
                reason: format!("failed to read file: {err}"),
            }),
        }
    }

    MaterializedChanges {
        changed_files,
        skipped,
    }
}

#[derive(Debug)]
pub struct FileChange {
    pub file_path: String,
    pub original: String,
    pub updated: String,
}

pub struct MaterializedChanges {
    pub changed_files: Vec<FileChange>,
    pub skipped: Vec<SkippedItem>,
}

fn remove_overlaps(
    edits: Vec<PlannedEdit>,
    _candidates: &[SearchCandidate],
) -> (Vec<PlannedEdit>, Vec<SkippedItem>) {
    let mut by_file: HashMap<String, Vec<PlannedEdit>> = HashMap::new();
    for edit in edits {
        by_file
            .entry(edit.file_path.clone())
            .or_default()
            .push(edit);
    }

    let mut accepted = Vec::new();
    let mut skipped = Vec::new();

    for (file, mut list) in by_file {
        list.sort_by_key(|e| (e.line_number, e.start_byte, e.end_byte));
        let mut prev_line = 0usize;
        let mut prev_end = 0usize;
        let mut has_prev = false;
        for edit in list {
            let overlap = has_prev && prev_line == edit.line_number && edit.start_byte < prev_end;
            if overlap {
                skipped.push(SkippedItem {
                    match_id: edit.match_id,
                    file_path: file.clone(),
                    reason: "overlapping replacement range".to_string(),
                });
                continue;
            }

            prev_line = edit.line_number;
            prev_end = edit.end_byte;
            has_prev = true;
            accepted.push(edit);
        }
    }

    (accepted, skipped)
}

fn apply_file_edits(content: &str, edits: &[&PlannedEdit]) -> (Option<String>, Vec<String>) {
    if edits.is_empty() {
        return (None, Vec::new());
    }

    let line_offsets = compute_line_offsets(content);
    let mut resolved = Vec::new();
    let mut rejected = Vec::new();

    for edit in edits {
        let Some(line_start) = line_offsets
            .get(edit.line_number.saturating_sub(1))
            .copied()
        else {
            rejected.push(format!(
                "line {} out of bounds for edit {}",
                edit.line_number, edit.match_id
            ));
            continue;
        };

        let start = line_start.saturating_add(edit.start_byte);
        let end = line_start.saturating_add(edit.end_byte);

        if start > end || end > content.len() {
            rejected.push(format!("invalid byte range for edit {}", edit.match_id));
            continue;
        }

        let current = &content[start..end];
        if current != edit.original_text {
            rejected.push(format!(
                "content mismatch for edit {} (expected `{}`, got `{}`)",
                edit.match_id, edit.original_text, current
            ));
            continue;
        }

        resolved.push((start, end, edit.replacement_text.as_str()));
    }

    if resolved.is_empty() {
        return (None, rejected);
    }

    resolved.sort_by_key(|(start, end, _)| (*start, *end));

    let mut output = String::with_capacity(content.len());
    let mut cursor = 0usize;
    for (start, end, replacement) in resolved {
        if start < cursor {
            rejected.push("overlapping resolved byte ranges".to_string());
            continue;
        }
        output.push_str(&content[cursor..start]);
        output.push_str(replacement);
        cursor = end;
    }
    output.push_str(&content[cursor..]);

    if output == content {
        (None, rejected)
    } else {
        (Some(output), rejected)
    }
}

fn compute_line_offsets(content: &str) -> Vec<usize> {
    let mut offsets = vec![0usize];
    for (idx, ch) in content.char_indices() {
        if ch == '\n' {
            offsets.push(idx + 1);
        }
    }
    offsets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SearchCandidate;

    #[test]
    fn rejects_overlapping_ranges() {
        let candidates = vec![
            SearchCandidate {
                id: 1,
                file_path: "a.rs".to_string(),
                line_number: 1,
                start_byte: 0,
                end_byte: 3,
                matched_text: "foo".to_string(),
                line_text: "foobar".to_string(),
                context_snippet: String::new(),
            },
            SearchCandidate {
                id: 2,
                file_path: "a.rs".to_string(),
                line_number: 1,
                start_byte: 2,
                end_byte: 5,
                matched_text: "oba".to_string(),
                line_text: "foobar".to_string(),
                context_snippet: String::new(),
            },
        ];

        let decisions = vec![
            LlmDecision {
                match_id: 1,
                action: DecisionAction::Replace,
                replacement: Some("bar".to_string()),
                reason: "x".to_string(),
                confidence: 0.9,
            },
            LlmDecision {
                match_id: 2,
                action: DecisionAction::Replace,
                replacement: Some("baz".to_string()),
                reason: "x".to_string(),
                confidence: 0.9,
            },
        ];

        let result = build_plan(decisions, &candidates, 0.6);
        assert_eq!(result.edits.len(), 1);
        assert_eq!(result.skipped.len(), 1);
    }

    #[test]
    fn applies_single_edit() {
        let content = "foo();\n";
        let edit = PlannedEdit {
            match_id: 1,
            file_path: "a.rs".to_string(),
            line_number: 1,
            start_byte: 0,
            end_byte: 5,
            original_text: "foo()".to_string(),
            replacement_text: "foo(ctx)".to_string(),
            reason: String::new(),
            confidence: 1.0,
        };
        let (updated, rejected) = apply_file_edits(content, &[&edit]);
        assert!(rejected.is_empty());
        assert_eq!(updated.as_deref(), Some("foo(ctx);\n"));
    }
}
