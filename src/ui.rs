use owo_colors::OwoColorize;
use std::sync::atomic::{AtomicBool, Ordering};

static COLOR_ENABLED: AtomicBool = AtomicBool::new(true);

pub fn set_color_enabled(enabled: bool) {
    COLOR_ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn color_enabled() -> bool {
    COLOR_ENABLED.load(Ordering::Relaxed)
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
