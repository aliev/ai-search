use regex::Regex;

#[derive(Debug, Clone)]
pub struct ParsedInstruction {
    pub search_template: String,
    pub search_regex: String,
    pub replacement_hint: Option<String>,
}

pub fn parse_instruction(instruction: &str) -> ParsedInstruction {
    let quoted = extract_quoted_segments(instruction);
    let search_template = quoted
        .first()
        .cloned()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| instruction.trim().to_string());
    let replacement_hint = extract_replacement_hint(instruction, &quoted);
    let search_regex = template_to_search_regex(&search_template);

    ParsedInstruction {
        search_template,
        search_regex,
        replacement_hint,
    }
}

fn extract_quoted_segments(input: &str) -> Vec<String> {
    let re = Regex::new(r#""([^"]+)"|'([^']+)'"#).expect("valid regex");
    re.captures_iter(input)
        .filter_map(|cap| {
            cap.get(1)
                .or_else(|| cap.get(2))
                .map(|m| m.as_str().trim().to_string())
        })
        .collect()
}

fn extract_replacement_hint(instruction: &str, quoted: &[String]) -> Option<String> {
    let lower = instruction.to_lowercase();
    if !(lower.contains("replace with") || lower.contains("replace it with")) {
        return quoted.get(1).cloned();
    }

    quoted.get(1).cloned()
}

pub fn template_to_search_regex(template: &str) -> String {
    let escaped = regex::escape(template);
    escaped.replace(r"\.\.\.", ".*?")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quoted_templates() {
        let parsed = parse_instruction(
            "find all occurrences of \"foo(...)\" and replace with \"foo(..., ctx)\"",
        );
        assert_eq!(parsed.search_template, "foo(...)");
        assert_eq!(parsed.replacement_hint.as_deref(), Some("foo(..., ctx)"));
        assert_eq!(parsed.search_regex, r"foo\(.*?\)");
    }

    #[test]
    fn falls_back_to_raw_instruction() {
        let parsed = parse_instruction("foo\\(bar\\)");
        assert_eq!(parsed.search_template, "foo\\(bar\\)");
        assert!(parsed.search_regex.contains("foo"));
        assert!(parsed.search_regex.contains("bar"));
    }
}
