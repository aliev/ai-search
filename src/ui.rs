use indicatif::{ProgressBar, ProgressStyle};
use owo_colors::OwoColorize;
use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};

static COLOR_ENABLED: AtomicBool = AtomicBool::new(true);

pub fn set_color_enabled(enabled: bool) {
    COLOR_ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn color_enabled() -> bool {
    COLOR_ENABLED.load(Ordering::Relaxed)
}

fn progress_enabled() -> bool {
    std::io::stdout().is_terminal()
}

pub fn start_spinner(message: &str) -> Option<ProgressBar> {
    if !progress_enabled() {
        return None;
    }

    let pb = ProgressBar::new_spinner();
    let style = ProgressStyle::with_template("{spinner:.cyan} {msg}")
        .unwrap_or_else(|_| ProgressStyle::default_spinner())
        .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ ");
    pb.set_style(style);
    pb.set_message(message.to_string());
    pb.enable_steady_tick(std::time::Duration::from_millis(90));
    Some(pb)
}

pub fn start_progress(total: u64, message: &str) -> Option<ProgressBar> {
    if !progress_enabled() {
        return None;
    }

    let pb = ProgressBar::new(total);
    let style =
        ProgressStyle::with_template("{spinner:.cyan} {msg} [{bar:30.cyan/blue}] {pos}/{len}")
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("##-");
    pb.set_style(style);
    pb.set_message(message.to_string());
    Some(pb)
}

pub fn set_progress_message(pb: &Option<ProgressBar>, message: impl Into<String>) {
    if let Some(pb) = pb {
        pb.set_message(message.into());
    }
}

pub fn inc_progress(pb: &Option<ProgressBar>, delta: u64) {
    if let Some(pb) = pb {
        pb.inc(delta);
    }
}

pub fn finish_progress(pb: Option<ProgressBar>, message: impl Into<String>) {
    if let Some(pb) = pb {
        pb.finish_with_message(message.into());
    }
}

pub fn section(title: &str) -> String {
    let text = format!("== {title} ==");
    if color_enabled() {
        format!("{}", text.bold().bright_cyan())
    } else {
        text
    }
}

pub fn step(text: &str) -> String {
    if color_enabled() {
        format!("{}", format!("> {text}").bright_blue())
    } else {
        format!("> {text}")
    }
}

pub fn ok(text: &str) -> String {
    if color_enabled() {
        format!("{}", text.bright_green().bold())
    } else {
        text.to_string()
    }
}

pub fn warn(text: &str) -> String {
    if color_enabled() {
        format!("{}", text.bright_yellow().bold())
    } else {
        text.to_string()
    }
}

pub fn subtle(text: &str) -> String {
    if color_enabled() {
        format!("{}", text.bright_black())
    } else {
        text.to_string()
    }
}

pub fn highlight_match(text: &str) -> String {
    if color_enabled() {
        format!("{}", text.bold().bright_yellow())
    } else {
        format!("[[{text}]]")
    }
}

pub fn colorize_diff(diff: &str) -> String {
    if !color_enabled() {
        return diff.to_string();
    }

    let mut out = String::new();
    for line in diff.lines() {
        let painted = if line.starts_with("diff --") {
            format!("{}", line.bold().bright_blue())
        } else if line.starts_with("index ") {
            format!("{}", line.bright_black())
        } else if line.starts_with("--- ") {
            format!("{}", line.bright_red())
        } else if line.starts_with("+++ ") {
            format!("{}", line.bright_green())
        } else if line.starts_with("@@") {
            format!("{}", line.bold().bright_magenta())
        } else if line.starts_with('+') {
            format!("{}", line.bright_green())
        } else if line.starts_with('-') {
            format!("{}", line.bright_red())
        } else {
            line.to_string()
        };
        out.push_str(&painted);
        out.push('\n');
    }

    out
}
