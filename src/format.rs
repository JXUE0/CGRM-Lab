//! Pure-Rust scientific Markdown, Unicode math, instruction list & ASCII schematic parser.
#![allow(dead_code)]

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RichBlock {
    Heading { level: u8, text: String },
    Paragraph(String),
    BulletItem { marker: String, text: String },
    CodeBlock { lang: String, code: String },
}

fn replace_balanced_macro_1(input: &str, macro_name: &str, prefix: &str, suffix: &str) -> String {
    let mut s = input.to_string();
    let needle = format!("{macro_name}{{");
    while let Some(start) = s.find(&needle) {
        let body_start = start + needle.len();
        let bytes = s.as_bytes();
        let mut depth = 1usize;
        let mut i = body_start;
        while i < bytes.len() && depth > 0 {
            if bytes[i] == b'{' {
                depth += 1;
            } else if bytes[i] == b'}' {
                depth -= 1;
            }
            if depth > 0 {
                i += 1;
            }
        }
        if depth != 0 {
            break;
        }
        let inner = s[body_start..i].to_string();
        let replacement = format!("{prefix}{inner}{suffix}");
        s.replace_range(start..=i, &replacement);
    }
    s
}

fn replace_frac(input: &str) -> String {
    let mut s = input.to_string();
    let needle = r"\frac{";
    while let Some(start) = s.find(needle) {
        let a_start = start + needle.len();
        let bytes = s.as_bytes();
        let mut depth = 1usize;
        let mut i = a_start;
        while i < bytes.len() && depth > 0 {
            if bytes[i] == b'{' {
                depth += 1;
            } else if bytes[i] == b'}' {
                depth -= 1;
            }
            if depth > 0 {
                i += 1;
            }
        }
        if depth != 0 || i + 1 >= bytes.len() || bytes[i + 1] != b'{' {
            break;
        }
        let num = s[a_start..i].to_string();
        let b_start = i + 2;
        depth = 1;
        let mut j = b_start;
        while j < bytes.len() && depth > 0 {
            if bytes[j] == b'{' {
                depth += 1;
            } else if bytes[j] == b'}' {
                depth -= 1;
            }
            if depth > 0 {
                j += 1;
            }
        }
        if depth != 0 {
            break;
        }
        let den = s[b_start..j].to_string();
        let repl = format!("({num}) / ({den})");
        s.replace_range(start..=j, &repl);
    }
    s
}

pub fn clean_scientific_math(text: &str) -> String {
    let mut s = text
        .replace(r"\[", "")
        .replace(r"\]", "")
        .replace(r"\(", "")
        .replace(r"\)", "")
        .replace("$$", "");
    s = replace_frac(&s);
    s = replace_balanced_macro_1(&s, r"\sqrt", "√(", ")");
    s = replace_balanced_macro_1(&s, r"\text", "", "");
    s = replace_balanced_macro_1(&s, r"\mathrm", "", "");
    s = replace_balanced_macro_1(&s, r"\mathbf", "", "");

    const REPLACEMENTS: &[(&str, &str)] = &[
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\pm", "±"),
        (r"\approx", "≈"),
        (r"\neq", "≠"),
        (r"\leq", "≤"),
        (r"\geq", "≥"),
        (r"\rightarrow", "→"),
        (r"\Rightarrow", "⇒"),
        (r"\infty", "∞"),
        (r"\pi", "π"),
        (r"\sigma", "σ"),
        (r"\lambda", "λ"),
        (r"\Delta", "Δ"),
        (r"\delta", "δ"),
        (r"\omega", "ω"),
        (r"\Omega", "Ω"),
        (r"\theta", "θ"),
        (r"\phi", "φ"),
        (r"\mu", "μ"),
        (r"\epsilon", "ε"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\gamma", "γ"),
        (r"\tau", "τ"),
        (r"\degree", "°"),
        (r"\circ", "°"),
    ];
    for (from, to) in REPLACEMENTS {
        s = s.replace(from, to);
    }
    s
}

fn detect_numbered_prefix(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim_start();
    let dot = trimmed.find(". ")?;
    if dot == 0 || dot > 4 {
        return None;
    }
    if !trimmed[..dot].chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((
        format!("{}.", &trimmed[..dot]),
        trimmed[dot + 2..].trim().to_string(),
    ))
}

pub fn parse_rich_blocks(markdown: &str) -> Vec<RichBlock> {
    let mut blocks = Vec::new();
    let mut in_fence = false;
    let mut fence_lang = String::new();
    let mut fence_buf: Vec<String> = Vec::new();
    let mut para_buf: Vec<String> = Vec::new();

    let flush_para = |blocks: &mut Vec<RichBlock>, para_buf: &mut Vec<String>| {
        if !para_buf.is_empty() {
            let joined = para_buf.join("\n");
            blocks.push(RichBlock::Paragraph(clean_scientific_math(&joined)));
            para_buf.clear();
        }
    };

    for raw_line in markdown.lines() {
        let trimmed = raw_line.trim();
        if let Some(after) = trimmed.strip_prefix("```") {
            if in_fence {
                blocks.push(RichBlock::CodeBlock {
                    lang: fence_lang.clone(),
                    code: fence_buf.join("\n"),
                });
                fence_buf.clear();
                fence_lang.clear();
                in_fence = false;
            } else {
                flush_para(&mut blocks, &mut para_buf);
                in_fence = true;
                fence_lang = after.trim().to_string();
            }
            continue;
        }
        if in_fence {
            fence_buf.push(raw_line.to_string());
            continue;
        }
        if trimmed.is_empty() {
            flush_para(&mut blocks, &mut para_buf);
            continue;
        }
        if trimmed.starts_with('#') {
            let level = trimmed.chars().take_while(|&c| c == '#').count().min(4) as u8;
            let rest = trimmed[level as usize..].trim();
            if !rest.is_empty() && trimmed.as_bytes().get(level as usize) == Some(&b' ') {
                flush_para(&mut blocks, &mut para_buf);
                blocks.push(RichBlock::Heading {
                    level,
                    text: clean_scientific_math(rest),
                });
                continue;
            }
        }
        if let Some((marker, rest)) = detect_numbered_prefix(raw_line) {
            flush_para(&mut blocks, &mut para_buf);
            blocks.push(RichBlock::BulletItem {
                marker,
                text: clean_scientific_math(&rest),
            });
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            flush_para(&mut blocks, &mut para_buf);
            blocks.push(RichBlock::BulletItem {
                marker: "•".into(),
                text: clean_scientific_math(rest.trim()),
            });
            continue;
        }
        para_buf.push(raw_line.to_string());
    }

    if in_fence {
        blocks.push(RichBlock::CodeBlock {
            lang: fence_lang,
            code: fence_buf.join("\n"),
        });
    }
    flush_para(&mut blocks, &mut para_buf);
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_scientific_math() {
        let s = r"\[ T = 2\pi\sqrt{\frac{L}{g}} \pm 0.004 \times 10^2 \approx \sigma \rightarrow \Delta \lambda \]";
        let out = clean_scientific_math(s);
        assert!(out.contains("π"));
        assert!(out.contains("√"));
        assert!(out.contains("±"));
        assert!(out.contains("×"));
        assert!(out.contains("≈"));
        assert!(out.contains("σ"));
        assert!(out.contains("→"));
        assert!(out.contains("Δ"));
        assert!(out.contains("λ"));
        assert!(!out.contains(r"\["));
        assert!(!out.contains(r"\frac"));
    }

    #[test]
    fn test_parse_rich_blocks_schematics_and_malformed_input() {
        let doc = "### Steps\n1. Connect R and C in series\n- Measure voltage\n```text\n+5V ---[R]---+--- Vout\n             |\n            [C]\n```\n```unclosed\nstill kept safely\n";
        let blocks = parse_rich_blocks(doc);
        assert!(blocks.iter().any(|b| matches!(b, RichBlock::Heading { level: 3, text } if text == "Steps")));
        assert!(blocks.iter().any(|b| matches!(b, RichBlock::BulletItem { marker, .. } if marker == "1.")));
        assert!(blocks.iter().any(|b| matches!(b, RichBlock::CodeBlock { lang, code } if lang == "text" && code.contains("[R]"))));
        assert!(blocks.iter().any(|b| matches!(b, RichBlock::CodeBlock { code, .. } if code.contains("still kept safely"))));

        let giant = "A".repeat(2000);
        let gb = parse_rich_blocks(&giant);
        assert_eq!(gb.len(), 1);
    }
}
