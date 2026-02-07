use crate::types::{DecisionAction, LlmDecision, SearchCandidate};
use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;
use std::time::Duration;

const OLLAMA_URL: &str = "http://127.0.0.1:11434/api/chat";

pub fn decide_batch(
    client: &Client,
    model: &str,
    instruction: &str,
    replacement_hint: Option<&str>,
    file_path: &str,
    candidates: &[SearchCandidate],
) -> Result<Vec<LlmDecision>> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let system_prompt = "You are a code refactoring assistant. Return only JSON. Do not include markdown.\
Use schema: {\"decisions\":[{\"match_id\":number,\"action\":\"replace\"|\"skip\",\"replacement\":string|null,\"reason\":string,\"confidence\":number}]}.\
Rules: decide per candidate. Keep code syntactically valid. If uncertain, action=skip with reason.";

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

    let parsed: ModelDecisions = serde_json::from_str(&chat.message.content)
        .context("model returned invalid JSON decision payload")?;

    validate_decisions(candidates, parsed.decisions)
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
