use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchCandidate {
    pub id: usize,
    pub file_path: String,
    pub line_number: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub matched_text: String,
    pub line_text: String,
    pub context_snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmDecision {
    pub match_id: usize,
    pub action: DecisionAction,
    pub replacement: Option<String>,
    pub reason: String,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DecisionAction {
    Replace,
    Skip,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedEdit {
    pub match_id: usize,
    pub file_path: String,
    pub line_number: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub original_text: String,
    pub replacement_text: String,
    pub reason: String,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedItem {
    pub match_id: usize,
    pub file_path: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PlanStats {
    pub candidates_total: usize,
    pub decisions_total: usize,
    pub edits_total: usize,
    pub skipped_total: usize,
    pub files_touched: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanFile {
    pub version: u32,
    pub created_at: String,
    pub instruction: String,
    pub model: String,
    #[serde(default)]
    pub search_only: bool,
    pub search_template: String,
    pub search_pattern: String,
    pub replacement_hint: Option<String>,
    pub path: String,
    pub globs: Vec<String>,
    pub exts: Vec<String>,
    pub context_lines: usize,
    pub candidates: Vec<SearchCandidate>,
    pub decisions: Vec<LlmDecision>,
    pub edits: Vec<PlannedEdit>,
    pub skipped: Vec<SkippedItem>,
    pub stats: PlanStats,
}

#[derive(Debug, Clone)]
pub struct PlanInputs {
    pub instruction: String,
    pub model: String,
    pub search_only: bool,
    pub path: String,
    pub globs: Vec<String>,
    pub exts: Vec<String>,
    pub max_matches_per_file: usize,
    pub context_lines: usize,
    pub min_confidence: f32,
}
