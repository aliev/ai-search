use crate::types::{DecisionAction, LlmDecision, SearchCandidate};
use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;
use std::time::Duration;

const OLLAMA_URL: &str = "http://127.0.0.1:11434/api/chat";

#[derive(Debug, Clone, Default)]
pub struct InstructionInterpretation {
    pub search_only: bool,
    pub exts: Vec<String>,
    pub globs: Vec<String>,
    pub pattern_hint: Option<String>,
    pub replacement_hint: Option<String>,
    pub decision_mode: DecisionMode,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DecisionMode {
    LiteralReplaceAll,
    #[default]
    ModelDecide,
}

#[derive(Debug, Clone)]
pub struct InterpretationTrace {
    pub normalized: InstructionInterpretation,
    pub request_json: String,
    pub response_json: String,
}

#[derive(Debug, Clone)]
pub struct DecisionBatchTrace {
    pub decisions: Vec<LlmDecision>,
    pub request_json: String,
    pub response_json: String,
}

pub fn interpret_instruction_trace(
    client: &Client,
    model: &str,
    instruction: &str,
) -> Result<InterpretationTrace> {
    let system_prompt = "You interpret code-search instructions. Return only JSON, no markdown.\
Schema: {\"search_only\":boolean,\"exts\":string[],\"globs\":string[],\"pattern_hint\":string|null,\"replacement_hint\":string|null,\"decision_mode\":\"literal_replace_all\"|\"model_decide\"}.\
Rules:\
- Extract file scope from phrases like \"rust files\" -> exts [\"rs\"].\
- Treat \"regular text files\"/\"plain text\" as broad text set, typically exts [\"txt\",\"md\",\"rst\",\"log\",\"toml\",\"yaml\",\"yml\",\"ini\",\"cfg\",\"json\"].\
- If instruction says not to replace or highlight only, set search_only=true.\
- If replacement is not explicit, replacement_hint=null.\
- If instruction is a plain text replacement like \"contains X and replace with Y\" without semantic constraints, set decision_mode=\"literal_replace_all\".\
- Otherwise set decision_mode=\"model_decide\".\
- Keep arrays concise and safe.";

    let body = json!({
        "model": model,
        "stream": false,
        "format": "json",
        "options": { "temperature": 0 },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction}
        ]
    });
    let request_json = serde_json::to_string_pretty(&body).unwrap_or_else(|_| body.to_string());

    let resp = client
        .post(OLLAMA_URL)
        .timeout(Duration::from_secs(120))
        .json(&body)
        .send()
        .context("failed to call Ollama API for instruction interpretation")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().unwrap_or_default();
        bail!("Ollama interpretation API error ({status}): {text}");
    }

    let chat: OllamaChatResponse = resp
        .json()
        .context("failed to parse Ollama interpretation API response JSON")?;
    let response_json = chat.message.content;
    let raw: InterpretationRaw = serde_json::from_str(&response_json)
        .context("model returned invalid instruction interpretation JSON")?;

    Ok(InterpretationTrace {
        normalized: normalize_interpretation(raw),
        request_json,
        response_json,
    })
}

pub fn decide_batch_trace(
    client: &Client,
    model: &str,
    instruction: &str,
    replacement_hint: Option<&str>,
    file_path: &str,
    candidates: &[SearchCandidate],
) -> Result<DecisionBatchTrace> {
    if candidates.is_empty() {
        return Ok(DecisionBatchTrace {
            decisions: Vec::new(),
            request_json: "{}".to_string(),
            response_json: "{}".to_string(),
        });
    }

    let system_prompt = "You are a code refactoring assistant. Return only JSON. Do not include markdown.\
Use schema: {\"decisions\":[{\"match_id\":number,\"action\":\"replace\"|\"skip\",\"replacement\":string|null,\"reason\":string,\"confidence\":number}]}.\
Rules: decide per candidate. Keep code syntactically valid. If uncertain, action=skip with reason.\
For action=replace, replacement must be the exact new text for matched_text only (not the full line, not context, no extra lines).\
Return exactly one decision per provided match_id.\
If instruction says highlight/search only or says not to replace, return action=skip for all candidates.";

    let candidates_payload = candidates
        .iter()
        .map(|c| {
            json!({
                "match_id": c.id,
                "line_number": c.line_number,
                "matched_text": c.matched_text,
                "line_text": c.line_text,
                "context_snippet": c.context_snippet,
            })
        })
        .collect::<Vec<_>>();

    let user_prompt = json!({
        "instruction": instruction,
        "replacement_hint": replacement_hint,
        "file_path": file_path,
        "candidates": candidates_payload,
    })
    .to_string();

    let body = json!({
        "model": model,
        "stream": false,
        "format": "json",
        "options": { "temperature": 0 },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    });
    let request_json = serde_json::to_string_pretty(&body).unwrap_or_else(|_| body.to_string());

    let resp = client
        .post(OLLAMA_URL)
        .timeout(Duration::from_secs(120))
        .json(&body)
        .send()
        .context("failed to call Ollama API")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().unwrap_or_default();
        bail!("Ollama API error ({status}): {text}");
    }

    let chat: OllamaChatResponse = resp
        .json()
        .context("failed to parse Ollama API response JSON")?;
    let response_json = chat.message.content;

    let parsed: ModelDecisions = serde_json::from_str(&response_json)
        .context("model returned invalid JSON decision payload")?;
    Ok(DecisionBatchTrace {
        decisions: validate_decisions(candidates, parsed.decisions)?,
        request_json,
        response_json,
    })
}

pub fn build_client() -> Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .context("failed to build HTTP client")
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    message: OllamaMessage,
}

#[derive(Debug, Deserialize)]
struct OllamaMessage {
    content: String,
}

#[derive(Debug, Deserialize)]
struct ModelDecisions {
    decisions: Vec<ModelDecisionRaw>,
}

#[derive(Debug, Deserialize)]
struct ModelDecisionRaw {
    match_id: usize,
    action: String,
    replacement: Option<String>,
    reason: Option<String>,
    confidence: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct InterpretationRaw {
    search_only: Option<bool>,
    exts: Option<Vec<String>>,
    globs: Option<Vec<String>>,
    pattern_hint: Option<String>,
    replacement_hint: Option<String>,
    decision_mode: Option<String>,
}

fn normalize_interpretation(raw: InterpretationRaw) -> InstructionInterpretation {
    InstructionInterpretation {
        search_only: raw.search_only.unwrap_or(false),
        exts: normalize_exts(raw.exts.unwrap_or_default()),
        globs: normalize_globs(raw.globs.unwrap_or_default()),
        pattern_hint: normalize_optional_text(raw.pattern_hint),
        replacement_hint: normalize_optional_text(raw.replacement_hint),
        decision_mode: normalize_decision_mode(raw.decision_mode.as_deref()),
    }
}

fn normalize_decision_mode(value: Option<&str>) -> DecisionMode {
    match value.unwrap_or_default() {
        "literal_replace_all" => DecisionMode::LiteralReplaceAll,
        _ => DecisionMode::ModelDecide,
    }
}

fn normalize_exts(exts: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for ext in exts {
        let normalized = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        if normalized.is_empty() || normalized.len() > 16 {
            continue;
        }
        if !normalized.chars().all(|c| c.is_ascii_alphanumeric()) {
            continue;
        }
        if seen.insert(normalized.clone()) {
            out.push(normalized);
        }
    }
    out
}

fn normalize_globs(globs: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for glob in globs {
        let trimmed = glob.trim();
        if trimmed.is_empty() || trimmed.len() > 128 {
            continue;
        }
        if seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn normalize_optional_text(value: Option<String>) -> Option<String> {
    let text = value?.trim().to_string();
    if text.is_empty() { None } else { Some(text) }
}

fn validate_decisions(
    candidates: &[SearchCandidate],
    raw: Vec<ModelDecisionRaw>,
) -> Result<Vec<LlmDecision>> {
    let ids: HashSet<usize> = candidates.iter().map(|c| c.id).collect();
    let mut out = Vec::new();

    for item in raw {
        if !ids.contains(&item.match_id) {
            continue;
        }

        let action = match item.action.as_str() {
            "replace" => DecisionAction::Replace,
            "skip" => DecisionAction::Skip,
            _ => continue,
        };

        if action == DecisionAction::Replace && item.replacement.is_none() {
            continue;
        }

        out.push(LlmDecision {
            match_id: item.match_id,
            action,
            replacement: item.replacement,
            reason: item
                .reason
                .unwrap_or_else(|| "no reason provided".to_string()),
            confidence: item.confidence.unwrap_or(0.0).clamp(0.0, 1.0),
        });
    }

    // Ensure each candidate has a decision; default to skip when omitted by model.
    for c in candidates {
        if out.iter().any(|d| d.match_id == c.id) {
            continue;
        }
        out.push(LlmDecision {
            match_id: c.id,
            action: DecisionAction::Skip,
            replacement: None,
            reason: "model omitted decision".to_string(),
            confidence: 0.0,
        });
    }

    Ok(out)
}
