use crate::diff;
use crate::instruction;
use crate::ollama;
use crate::planner;
use crate::search;
use crate::types::{DecisionAction, LlmDecision, PlanFile, PlanInputs, SearchCandidate};
use crate::ui;
use anyhow::{Context, Result, anyhow, bail};
use chrono::Utc;
use clap::{Args, Parser, Subcommand};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    ui::set_color_enabled(!cli.no_color && std::env::var_os("NO_COLOR").is_none());

    match cli.command {
        Commands::Plan(cmd) => {
            let inputs = cmd.build_inputs()?;
            let plan = generate_plan(&inputs, !cmd.json, cli.debug)?;
            let plan_path = cmd
                .out_plan
                .clone()
                .unwrap_or_else(default_plan_output_path);
            save_plan(&plan_path, &plan)?;
            render_plan_result(&plan, &plan_path, cmd.json)?;
        }
        Commands::Run(cmd) => {
            let inputs = cmd.build_inputs()?;
            let plan = generate_plan(&inputs, true, cli.debug)?;
            let plan_path = cmd
                .out_plan
                .clone()
                .unwrap_or_else(default_plan_output_path);
            save_plan(&plan_path, &plan)?;
            render_plan_result(&plan, &plan_path, false)?;
            preview_and_apply_plan(&plan, cmd.yes, cmd.non_interactive, false)?;
        }
        Commands::Preview(cmd) => {
            let plan = load_plan(&cmd.plan_file)?;
            if plan.search_only {
                if cmd.json {
                    let payload = serde_json::json!({
                        "plan_file": cmd.plan_file,
                        "mode": if plan.candidates.is_empty() { "no_matches" } else { "matches_only" },
                        "search_only": true,
                        "matches_total": plan.candidates.len(),
                        "files_with_matches": files_with_candidates(&plan),
                        "matches": candidate_json_entries(&plan),
                    });
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else if plan.candidates.is_empty() {
                    println!("{}", ui::warn("No matches found."));
                } else {
                    print_candidate_hits(&plan);
                    println!(
                        "{}",
                        ui::step("Search-only mode: no replacement diff generated.")
                    );
                }
                return Ok(());
            }
            let root = PathBuf::from(&plan.path);
            let materialized = planner::materialize_file_changes(&plan, |file| {
                fs::read_to_string(resolve_plan_file_path(&root, file))
            });
            if materialized.changed_files.is_empty() {
                if cmd.json {
                    let payload = serde_json::json!({
                        "plan_file": cmd.plan_file,
                        "mode": if plan.candidates.is_empty() { "no_matches" } else { "matches_only" },
                        "search_only": plan.search_only,
                        "matches_total": plan.candidates.len(),
                        "files_with_matches": files_with_candidates(&plan),
                        "matches": candidate_json_entries(&plan),
                        "skipped": materialized.skipped,
                    });
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else if plan.candidates.is_empty() {
                    println!("{}", ui::warn("No matches found."));
                } else {
                    print_candidate_hits(&plan);
                    println!(
                        "{}",
                        ui::warn("No applicable changes found. Showing matched locations only.")
                    );
                }
                return Ok(());
            }

            let use_git = diff::is_git_repo(&root);
            let rendered = diff::render_diff(&materialized.changed_files, use_git)?;

            if cmd.json {
                let payload = serde_json::json!({
                    "plan_file": cmd.plan_file,
                    "files_changed": materialized.changed_files.len(),
                    "skipped": materialized.skipped,
                    "diff": rendered.plain,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!("{}", ui::section("Preview"));
                println!("{}", rendered.colored);
                print_diff_stats(rendered.stats);
                print_materialized_summary(materialized.skipped.len());
            }
        }
        Commands::Apply(cmd) => {
            let plan = load_plan(&cmd.plan_file)?;
            preview_and_apply_plan(&plan, cmd.yes, cmd.non_interactive, cmd.json)?;
        }
    }

    Ok(())
}

#[derive(Debug, Parser)]
#[command(name = "ai-search", version, about = "AI-based search and replace CLI")]
struct Cli {
    #[arg(long, global = true)]
    no_color: bool,

    #[arg(
        long,
        global = true,
        help = "Print raw model request/response diagnostics"
    )]
    debug: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    Plan(PlanCommand),
    Run(RunCommand),
    Preview(PreviewCommand),
    Apply(ApplyCommand),
}

#[derive(Debug, Args)]
struct PlanCommand {
    /// Natural language instruction with quoted search/replacement hints.
    instruction: String,

    #[arg(long, default_value = ".")]
    path: String,

    #[arg(long)]
    glob: Vec<String>,

    #[arg(long)]
    ext: Vec<String>,

    #[arg(long, env = "AI_SEARCH_MODEL", default_value = "llama3.1:8b")]
    model: String,

    #[arg(long, default_value_t = 50)]
    max_matches_per_file: usize,

    #[arg(long, default_value_t = 2)]
    context_lines: usize,

    #[arg(long, default_value_t = 0.6)]
    min_confidence: f32,

    #[arg(long)]
    out_plan: Option<PathBuf>,

    #[arg(long)]
    json: bool,

    #[arg(long, help = "Search only; do not request or apply replacements")]
    search_only: bool,
}

impl PlanCommand {
    fn build_inputs(&self) -> Result<PlanInputs> {
        if self.max_matches_per_file == 0 {
            bail!("--max-matches-per-file must be > 0");
        }

        if !(0.0..=1.0).contains(&self.min_confidence) {
            bail!("--min-confidence must be between 0 and 1");
        }

        Ok(PlanInputs {
            instruction: self.instruction.clone(),
            model: self.model.clone(),
            search_only: self.search_only,
            path: self.path.clone(),
            globs: self.glob.clone(),
            exts: self.ext.clone(),
            max_matches_per_file: self.max_matches_per_file,
            context_lines: self.context_lines,
            min_confidence: self.min_confidence,
        })
    }
}

#[derive(Debug, Args)]
struct RunCommand {
    /// Natural language instruction with quoted search/replacement hints.
    instruction: String,

    #[arg(long, default_value = ".")]
    path: String,

    #[arg(long)]
    glob: Vec<String>,

    #[arg(long)]
    ext: Vec<String>,

    #[arg(long, env = "AI_SEARCH_MODEL", default_value = "llama3.1:8b")]
    model: String,

    #[arg(long, default_value_t = 50)]
    max_matches_per_file: usize,

    #[arg(long, default_value_t = 2)]
    context_lines: usize,

    #[arg(long, default_value_t = 0.6)]
    min_confidence: f32,

    #[arg(long)]
    out_plan: Option<PathBuf>,

    #[arg(long)]
    yes: bool,

    #[arg(long)]
    non_interactive: bool,

    #[arg(long, help = "Search only; do not request or apply replacements")]
    search_only: bool,
}

impl RunCommand {
    fn build_inputs(&self) -> Result<PlanInputs> {
        if self.max_matches_per_file == 0 {
            bail!("--max-matches-per-file must be > 0");
        }

        if !(0.0..=1.0).contains(&self.min_confidence) {
            bail!("--min-confidence must be between 0 and 1");
        }

        Ok(PlanInputs {
            instruction: self.instruction.clone(),
            model: self.model.clone(),
            search_only: self.search_only,
            path: self.path.clone(),
            globs: self.glob.clone(),
            exts: self.ext.clone(),
            max_matches_per_file: self.max_matches_per_file,
            context_lines: self.context_lines,
            min_confidence: self.min_confidence,
        })
    }
}

#[derive(Debug, Args)]
struct PreviewCommand {
    #[arg(long)]
    plan_file: PathBuf,

    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct ApplyCommand {
    #[arg(long)]
    plan_file: PathBuf,

    #[arg(long)]
    yes: bool,

    #[arg(long)]
    non_interactive: bool,

    #[arg(long)]
    json: bool,
}

fn generate_plan(inputs: &PlanInputs, show_progress: bool, debug: bool) -> Result<PlanFile> {
    let root = Path::new(&inputs.path);
    let root_for_plan = root
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(&inputs.path));
    let parsed = instruction::parse_instruction(&inputs.instruction);
    let mut search_template = parsed.search_template;
    let mut search_regex = parsed.search_regex;
    let mut resolved_exts = inputs.exts.clone();
    let mut resolved_globs = inputs.globs.clone();
    let mut search_only = inputs.search_only;

    if show_progress {
        println!("{}", ui::section("Planning"));
        println!("{}", ui::step("Interpreting instruction"));
    }

    let interpret_spinner = if show_progress {
        ui::start_spinner("ollama: interpreting instruction")
    } else {
        None
    };
    let trace = match ollama::build_client().and_then(|client| {
        ollama::interpret_instruction_trace(&client, &inputs.model, &inputs.instruction)
    }) {
        Ok(trace) => {
            ui::finish_progress(interpret_spinner, "ollama: instruction interpreted");
            trace
        }
        Err(err) => {
            ui::finish_progress(interpret_spinner, "ollama: interpretation failed");
            debug_block(debug, "llm.interpret.error", &err.to_string());
            return Err(err).with_context(|| "failed to interpret instruction via model");
        }
    };
    let interpreted_data = trace.normalized;
    let decision_mode = interpreted_data.decision_mode;

    debug_block(debug, "llm.interpret.request", &trace.request_json);
    debug_block(debug, "llm.interpret.response", &trace.response_json);

    if resolved_exts.is_empty() && !interpreted_data.exts.is_empty() {
        resolved_exts = interpreted_data.exts;
    }
    if resolved_globs.is_empty() && !interpreted_data.globs.is_empty() {
        resolved_globs = interpreted_data.globs;
    }
    let replacement_hint = interpreted_data.replacement_hint;
    if let Some(pattern_hint) = interpreted_data.pattern_hint {
        search_template = pattern_hint;
        search_regex = instruction::template_to_search_regex(&search_template);
    }
    let model_search_only = replacement_hint.is_none();
    search_only |= model_search_only;

    if show_progress {
        println!(
            "{}",
            ui::step(&format!(
                "Resolved scope: {}",
                format_scope(&resolved_exts, &resolved_globs)
            ))
        );
        if search_only {
            println!(
                "{}",
                ui::step("Operation mode: search-only (replacement_hint=null)")
            );
        } else {
            println!(
                "{}",
                ui::step("Operation mode: replace (replacement_hint resolved)")
            );
            let mode_label = match decision_mode {
                ollama::DecisionMode::LiteralReplaceAll => "Decision mode: literal_replace_all",
                ollama::DecisionMode::ModelDecide => "Decision mode: model_decide",
            };
            println!("{}", ui::step(mode_label));
        }
        if interpreted_data.search_only != model_search_only {
            println!(
                "{}",
                ui::warn(
                    "Model search_only conflicted with replacement_hint; using replacement_hint"
                )
            );
        }
        println!(
            "{}",
            ui::step("Multi-step mode: LLM interpretation applied")
        );
        println!("{}", ui::step("Scanning files with ripgrep"));
    }

    let rg_spinner = if show_progress {
        ui::start_spinner("ripgrep: scanning files")
    } else {
        None
    };

    let candidates = search::run_rg_search(
        root,
        &search_regex,
        &resolved_globs,
        &resolved_exts,
        inputs.context_lines,
        inputs.max_matches_per_file,
    )?;
    ui::finish_progress(
        rg_spinner,
        format!("ripgrep: found {} candidate matches", candidates.len()),
    );

    if show_progress {
        println!(
            "{}",
            ui::step(&format!("Found {} candidate matches", candidates.len()))
        );
    }

    let decisions = if search_only {
        if show_progress {
            println!(
                "{}",
                ui::step("Search-only mode enabled: skipping replacement planning")
            );
        }
        Vec::new()
    } else {
        match decision_mode {
            ollama::DecisionMode::LiteralReplaceAll => {
                let replacement = replacement_hint.as_deref().ok_or_else(|| {
                    anyhow!("decision_mode literal_replace_all requires replacement_hint")
                })?;
                if show_progress && !candidates.is_empty() {
                    println!(
                        "{}",
                        ui::step(
                            "Decision mode literal_replace_all: skipping model edit decisions"
                        )
                    );
                }
                literal_replace_decisions(&candidates, replacement)
            }
            ollama::DecisionMode::ModelDecide => {
                if show_progress && !candidates.is_empty() {
                    println!("{}", ui::step("Requesting model decisions from Ollama"));
                }
                run_model_decisions(
                    &inputs.model,
                    &inputs.instruction,
                    replacement_hint.as_deref(),
                    &candidates,
                    show_progress,
                    debug,
                )?
            }
        }
    };

    let built = planner::build_plan(decisions, &candidates, inputs.min_confidence);

    if show_progress {
        println!(
            "{}",
            ui::ok(&format!(
                "Plan ready: {} edits in {} files",
                built.stats.edits_total, built.stats.files_touched
            ))
        );
    }

    Ok(PlanFile {
        version: 1,
        created_at: Utc::now().to_rfc3339(),
        instruction: inputs.instruction.clone(),
        model: inputs.model.clone(),
        search_only,
        search_template,
        search_pattern: search_regex,
        replacement_hint,
        path: root_for_plan.to_string_lossy().to_string(),
        globs: resolved_globs,
        exts: resolved_exts,
        context_lines: inputs.context_lines,
        candidates,
        decisions: built.decisions,
        edits: built.edits,
        skipped: built.skipped,
        stats: built.stats,
    })
}

fn run_model_decisions(
    model: &str,
    instruction: &str,
    replacement_hint: Option<&str>,
    candidates: &[SearchCandidate],
    show_progress: bool,
    debug: bool,
) -> Result<Vec<LlmDecision>> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let client = ollama::build_client()?;
    let mut grouped: BTreeMap<String, Vec<SearchCandidate>> = BTreeMap::new();
    for c in candidates {
        grouped
            .entry(c.file_path.clone())
            .or_default()
            .push(c.clone());
    }

    let total_files = grouped.len();
    let pb = if show_progress {
        ui::start_progress(total_files as u64, "ollama: processing file batches")
    } else {
        None
    };

    let mut all = Vec::new();
    for (idx, (file_path, chunk)) in grouped.into_iter().enumerate() {
        ui::set_progress_message(
            &pb,
            format!("ollama: {} ({}/{})", file_path, idx + 1, total_files),
        );
        let trace = ollama::decide_batch_trace(
            &client,
            model,
            instruction,
            replacement_hint,
            &file_path,
            &chunk,
        )
        .with_context(|| format!("failed to get decisions from model for file {file_path}"))?;
        debug_block(
            debug,
            &format!("llm.decide.request.{file_path}"),
            &trace.request_json,
        );
        debug_block(
            debug,
            &format!("llm.decide.response.{file_path}"),
            &trace.response_json,
        );
        let mut batch_decisions = trace.decisions;
        all.append(&mut batch_decisions);
        ui::inc_progress(&pb, 1);
    }

    ui::finish_progress(
        pb,
        format!("ollama: completed {} file batches", total_files),
    );

    Ok(all)
}

fn literal_replace_decisions(
    candidates: &[SearchCandidate],
    replacement: &str,
) -> Vec<LlmDecision> {
    candidates
        .iter()
        .map(|candidate| LlmDecision {
            match_id: candidate.id,
            action: DecisionAction::Replace,
            replacement: Some(replacement.to_string()),
            reason: "literal_replace_all mode".to_string(),
            confidence: 1.0,
        })
        .collect()
}

fn load_plan(path: &Path) -> Result<PlanFile> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("failed to read plan file {}", path.display()))?;
    let plan: PlanFile = serde_json::from_str(&content)
        .with_context(|| format!("failed to parse plan file {}", path.display()))?;
    Ok(plan)
}

fn save_plan(path: &Path, plan: &PlanFile) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(plan).context("failed to serialize plan")?;
    fs::write(path, json).with_context(|| format!("failed to write plan to {}", path.display()))?;
    Ok(())
}

fn default_plan_output_path() -> PathBuf {
    let stamp = Utc::now().format("%Y%m%d-%H%M%S");
    PathBuf::from(format!("target/ai-search/plan-{stamp}.json"))
}

fn resolve_plan_file_path(root: &Path, file: &str) -> PathBuf {
    let p = PathBuf::from(file);
    if p.is_absolute() {
        return p;
    }
    if p.exists() {
        return p;
    }
    root.join(p)
}

fn confirm_apply() -> Result<bool> {
    print!("{} ", ui::warn("Apply these changes? [y/N]:"));
    io::stdout().flush().context("failed to flush prompt")?;

    let mut input = String::new();
    io::stdin()
        .read_line(&mut input)
        .context("failed to read confirmation")?;
    let answer = input.trim().to_lowercase();
    Ok(answer == "y" || answer == "yes")
}

fn atomic_write(path: &Path, content: &str) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("path has no parent: {}", path.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create parent directory {}", parent.display()))?;

    let tmp_path = parent.join(format!(
        ".{}.ai-search.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("tmp")
    ));

    fs::write(&tmp_path, content)
        .with_context(|| format!("failed to write temporary file {}", tmp_path.display()))?;
    fs::rename(&tmp_path, path)
        .with_context(|| format!("failed to atomically move {}", tmp_path.display()))?;
    Ok(())
}

fn preview_and_apply_plan(
    plan: &PlanFile,
    yes: bool,
    non_interactive: bool,
    json_output: bool,
) -> Result<()> {
    if plan.search_only {
        if json_output {
            let payload = serde_json::json!({
                "mode": if plan.candidates.is_empty() { "no_matches" } else { "matches_only" },
                "search_only": true,
                "matches_total": plan.candidates.len(),
                "files_with_matches": files_with_candidates(plan),
                "matches": candidate_json_entries(plan),
                "applied_files": 0,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else if plan.candidates.is_empty() {
            println!("{}", ui::warn("No matches found."));
        } else {
            print_candidate_hits(plan);
            println!("{}", ui::step("Search-only mode: apply is skipped."));
        }
        return Ok(());
    }

    let root = PathBuf::from(&plan.path);
    let materialized = planner::materialize_file_changes(plan, |file| {
        fs::read_to_string(resolve_plan_file_path(&root, file))
    });

    if materialized.changed_files.is_empty() {
        if json_output {
            let payload = serde_json::json!({
                "mode": if plan.candidates.is_empty() { "no_matches" } else { "matches_only" },
                "matches_total": plan.candidates.len(),
                "files_with_matches": files_with_candidates(plan),
                "matches": candidate_json_entries(plan),
                "skipped": materialized.skipped,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else if plan.candidates.is_empty() {
            println!("{}", ui::warn("No matches found."));
        } else {
            print_candidate_hits(plan);
            println!(
                "{}",
                ui::warn("No applicable changes found. Showing matched locations only.")
            );
        }
        return Ok(());
    }

    let use_git = diff::is_git_repo(&root);
    let rendered = diff::render_diff(&materialized.changed_files, use_git)?;
    if !json_output {
        println!("{}", ui::section("Diff Preview"));
    }
    println!(
        "{}",
        if json_output {
            rendered.plain.clone()
        } else {
            rendered.colored.clone()
        }
    );
    if !json_output {
        print_diff_stats(rendered.stats);
    }

    if non_interactive && !yes {
        bail!("--non-interactive requires --yes for apply");
    }

    if !yes && !confirm_apply()? {
        println!("{}", ui::warn("Apply cancelled."));
        return Ok(());
    }

    for file in &materialized.changed_files {
        let abs = resolve_plan_file_path(&root, &file.file_path);
        atomic_write(&abs, &file.updated)
            .with_context(|| format!("failed to write {}", abs.display()))?;
    }

    if json_output {
        let payload = serde_json::json!({
            "applied_files": materialized.changed_files.len(),
            "skipped": materialized.skipped,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "{}",
            ui::ok(&format!(
                "Applied changes to {} files.",
                materialized.changed_files.len()
            ))
        );
        if !materialized.skipped.is_empty() {
            print_materialized_summary(materialized.skipped.len());
        }
    }

    Ok(())
}

fn print_candidate_hits(plan: &PlanFile) {
    const MAX_PREVIEW_MATCHES: usize = 30;

    println!("{}", ui::section("Matched Locations"));
    println!(
        "{}",
        ui::subtle(&format!(
            "Matches: {} across {} files",
            plan.candidates.len(),
            files_with_candidates(plan)
        ))
    );

    let mut by_file: BTreeMap<&str, Vec<&SearchCandidate>> = BTreeMap::new();
    for candidate in &plan.candidates {
        by_file
            .entry(candidate.file_path.as_str())
            .or_default()
            .push(candidate);
    }

    let mut shown = 0usize;
    for (file, hits) in by_file {
        println!("{}", ui::step(&format!("{file} ({})", hits.len())));
        for hit in hits {
            if shown >= MAX_PREVIEW_MATCHES {
                break;
            }
            let line = render_line_with_match_highlight(hit);
            println!("  L{}: {}", hit.line_number, line);
            shown += 1;
        }
        if shown >= MAX_PREVIEW_MATCHES {
            break;
        }
    }

    if plan.candidates.len() > shown {
        println!(
            "{}",
            ui::subtle(&format!(
                "... and {} more matches",
                plan.candidates.len() - shown
            ))
        );
    }
}

fn files_with_candidates(plan: &PlanFile) -> usize {
    let mut files = BTreeMap::<&str, usize>::new();
    for candidate in &plan.candidates {
        *files.entry(candidate.file_path.as_str()).or_insert(0) += 1;
    }
    files.len()
}

fn candidate_json_entries(plan: &PlanFile) -> Vec<serde_json::Value> {
    plan.candidates
        .iter()
        .map(|c| {
            serde_json::json!({
                "id": c.id,
                "file": c.file_path,
                "line": c.line_number,
                "match": c.matched_text,
                "line_text": c.line_text.trim_end(),
            })
        })
        .collect()
}

fn render_line_with_match_highlight(hit: &SearchCandidate) -> String {
    let line = hit.line_text.trim_end_matches(&['\n', '\r'][..]);

    if let Some((start, end)) =
        resolve_match_range(line, hit.start_byte, hit.end_byte, &hit.matched_text)
    {
        let prefix = &line[..start];
        let matched = &line[start..end];
        let suffix = &line[end..];
        return format!("{prefix}{}{suffix}", ui::highlight_match(matched));
    }

    line.to_string()
}

fn resolve_match_range(
    line: &str,
    start: usize,
    end: usize,
    matched_text: &str,
) -> Option<(usize, usize)> {
    if start <= end
        && end <= line.len()
        && line.is_char_boundary(start)
        && line.is_char_boundary(end)
    {
        return Some((start, end));
    }

    if matched_text.is_empty() {
        return None;
    }

    line.find(matched_text)
        .map(|s| (s, s.saturating_add(matched_text.len())))
}

fn render_plan_result(plan: &PlanFile, plan_path: &Path, json_output: bool) -> Result<()> {
    if json_output {
        let payload = serde_json::json!({
            "plan_file": plan_path,
            "search_only": plan.search_only,
            "stats": plan.stats,
            "skipped": plan.skipped,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("{}", ui::section("Plan Summary"));
    println!("Plan file: {}", plan_path.display());
    println!("Instruction: {}", plan.instruction);
    println!("Model: {}", plan.model);
    if plan.search_only {
        println!(
            "{}",
            ui::step("Search-only mode: replacements are disabled")
        );
    }
    println!(
        "{}",
        ui::subtle(&format!(
            "Candidates: {} | Edits: {} | Skipped: {} | Files touched: {}",
            plan.stats.candidates_total,
            plan.stats.edits_total,
            plan.stats.skipped_total,
            plan.stats.files_touched
        ))
    );

    if !plan.skipped.is_empty() {
        println!("{}", ui::warn("Top skipped reasons:"));
        for item in plan.skipped.iter().take(5) {
            println!("- [{}] {}", item.file_path, item.reason);
        }
    }

    Ok(())
}

fn print_diff_stats(stats: diff::DiffStats) {
    println!(
        "{}",
        ui::subtle(&format!(
            "Files: {} | Hunks: {} | +{} / -{}",
            stats.files, stats.hunks, stats.additions, stats.deletions
        ))
    );
}

fn print_materialized_summary(skipped: usize) {
    println!(
        "{}",
        ui::subtle(&format!("Skipped during materialization: {skipped}"))
    );
}

fn format_scope(exts: &[String], globs: &[String]) -> String {
    let ext_part = if exts.is_empty() {
        "ext=*".to_string()
    } else {
        format!("ext={}", exts.join(","))
    };
    let glob_part = if globs.is_empty() {
        "glob=*".to_string()
    } else {
        format!("glob={}", globs.join(","))
    };
    format!("{ext_part}; {glob_part}")
}

fn debug_block(enabled: bool, label: &str, payload: &str) {
    if !enabled {
        return;
    }
    println!("{}", ui::section(&format!("DEBUG {label}")));
    println!("{payload}");
}

#[cfg(test)]
mod tests {
    use super::{format_scope, literal_replace_decisions, resolve_match_range};
    use crate::types::{DecisionAction, SearchCandidate};

    #[test]
    fn resolve_match_range_uses_byte_range_when_valid() {
        let line = "let x = foo(bar);";
        assert_eq!(resolve_match_range(line, 8, 11, "foo"), Some((8, 11)));
    }

    #[test]
    fn resolve_match_range_falls_back_to_text_lookup() {
        let line = "let x = foo(bar);";
        assert_eq!(resolve_match_range(line, 999, 1000, "foo"), Some((8, 11)));
    }

    #[test]
    fn format_scope_renders_defaults() {
        assert_eq!(format_scope(&[], &[]), "ext=*; glob=*");
        assert_eq!(
            format_scope(&["rs".to_string()], &["src/**".to_string()]),
            "ext=rs; glob=src/**"
        );
    }

    #[test]
    fn literal_replace_decisions_replaces_all_candidates() {
        let candidates = vec![
            SearchCandidate {
                id: 1,
                file_path: "a.rs".to_string(),
                line_number: 1,
                start_byte: 0,
                end_byte: 3,
                matched_text: "foo".to_string(),
                line_text: "foo();".to_string(),
                context_snippet: String::new(),
            },
            SearchCandidate {
                id: 2,
                file_path: "b.rs".to_string(),
                line_number: 2,
                start_byte: 4,
                end_byte: 7,
                matched_text: "foo".to_string(),
                line_text: "bar foo();".to_string(),
                context_snippet: String::new(),
            },
        ];

        let decisions = literal_replace_decisions(&candidates, "bar");
        assert_eq!(decisions.len(), 2);
        assert!(
            decisions
                .iter()
                .all(|d| d.action == DecisionAction::Replace)
        );
        assert!(
            decisions
                .iter()
                .all(|d| d.replacement.as_deref() == Some("bar"))
        );
    }
}
