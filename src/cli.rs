use crate::diff;
use crate::instruction;
use crate::ollama;
use crate::planner;
use crate::search;
use crate::types::{LlmDecision, PlanFile, PlanInputs, SearchCandidate};
use anyhow::{Context, Result, anyhow, bail};
use chrono::Utc;
use clap::{Args, Parser, Subcommand};
use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Plan(cmd) => {
            let inputs = cmd.build_inputs()?;
            let plan = generate_plan(&inputs)?;
            let plan_path = cmd
                .out_plan
                .clone()
                .unwrap_or_else(default_plan_output_path);
            save_plan(&plan_path, &plan)?;
            render_plan_result(&plan, &plan_path, cmd.json)?;
        }
        Commands::Run(cmd) => {
            let inputs = cmd.build_inputs()?;
            let plan = generate_plan(&inputs)?;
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
            let root = PathBuf::from(&plan.path);
            let materialized = planner::materialize_file_changes(&plan, |file| {
                fs::read_to_string(resolve_plan_file_path(&root, file))
            });
            let use_git = diff::is_git_repo(&root);
            let rendered = diff::render_diff(&materialized.changed_files, use_git)?;

            if cmd.json {
                let payload = serde_json::json!({
                    "plan_file": cmd.plan_file,
                    "files_changed": materialized.changed_files.len(),
                    "skipped": materialized.skipped,
                    "diff": rendered,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!("{}", rendered);
                print_materialized_summary(
                    materialized.changed_files.len(),
                    materialized.skipped.len(),
                );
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

fn generate_plan(inputs: &PlanInputs) -> Result<PlanFile> {
    let root = Path::new(&inputs.path);
    let root_for_plan = root
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(&inputs.path));
    let parsed = instruction::parse_instruction(&inputs.instruction);

    let candidates = search::run_rg_search(
        root,
        &parsed.search_regex,
        &inputs.globs,
        &inputs.exts,
        inputs.context_lines,
        inputs.max_matches_per_file,
    )?;

    let decisions = run_model_decisions(
        &inputs.model,
        &inputs.instruction,
        parsed.replacement_hint.as_deref(),
        &candidates,
    )?;

    let built = planner::build_plan(decisions, &candidates, inputs.min_confidence);

    Ok(PlanFile {
        version: 1,
        created_at: Utc::now().to_rfc3339(),
        instruction: inputs.instruction.clone(),
        model: inputs.model.clone(),
        search_template: parsed.search_template,
        search_pattern: parsed.search_regex,
        replacement_hint: parsed.replacement_hint,
        path: root_for_plan.to_string_lossy().to_string(),
        globs: inputs.globs.clone(),
        exts: inputs.exts.clone(),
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
) -> Result<Vec<LlmDecision>> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let client = ollama::build_client()?;
    let mut grouped: HashMap<&str, Vec<SearchCandidate>> = HashMap::new();
    for c in candidates {
        grouped
            .entry(c.file_path.as_str())
            .or_default()
            .push(c.clone());
    }

    let mut all = Vec::new();
    for (file_path, chunk) in grouped {
        let mut batch_decisions = ollama::decide_batch(
            &client,
            model,
            instruction,
            replacement_hint,
            file_path,
            &chunk,
        )
        .with_context(|| {
            format!(
                "failed to get decisions from model for file {}. Ensure Ollama daemon is running (e.g. `ollama serve`).",
                file_path
            )
        })?;
        all.append(&mut batch_decisions);
    }

    Ok(all)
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
    print!("Apply these changes? [y/N]: ");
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
    let root = PathBuf::from(&plan.path);
    let materialized = planner::materialize_file_changes(plan, |file| {
        fs::read_to_string(resolve_plan_file_path(&root, file))
    });

    if materialized.changed_files.is_empty() {
        println!("No applicable changes found.");
        return Ok(());
    }

    let use_git = diff::is_git_repo(&root);
    let rendered = diff::render_diff(&materialized.changed_files, use_git)?;
    println!("{}", rendered);

    if non_interactive && !yes {
        bail!("--non-interactive requires --yes for apply");
    }

    if !yes && !confirm_apply()? {
        println!("Apply cancelled.");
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
            "Applied changes to {} files.",
            materialized.changed_files.len()
        );
        if !materialized.skipped.is_empty() {
            println!(
                "Skipped {} items during materialization.",
                materialized.skipped.len()
            );
        }
    }

    Ok(())
}

fn render_plan_result(plan: &PlanFile, plan_path: &Path, json_output: bool) -> Result<()> {
    if json_output {
        let payload = serde_json::json!({
            "plan_file": plan_path,
            "stats": plan.stats,
            "skipped": plan.skipped,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("Plan saved: {}", plan_path.display());
    println!("Instruction: {}", plan.instruction);
    println!("Model: {}", plan.model);
    println!("Candidates: {}", plan.stats.candidates_total);
    println!("Edits: {}", plan.stats.edits_total);
    println!("Skipped: {}", plan.stats.skipped_total);
    println!("Files touched: {}", plan.stats.files_touched);

    if !plan.skipped.is_empty() {
        println!("Top skipped reasons:");
        for item in plan.skipped.iter().take(5) {
            println!("- [{}] {}", item.file_path, item.reason);
        }
    }

    Ok(())
}

fn print_materialized_summary(files_changed: usize, skipped: usize) {
    println!("Files changed in preview: {files_changed}");
    println!("Skipped during materialization: {skipped}");
}
