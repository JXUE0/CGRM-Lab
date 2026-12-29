//! Unbreakable pure-Rust scientific Markdown, Unicode math, instruction list & ASCII schematic renderer.

use egui::{Color32, FontId, Frame, Margin, RichText, Rounding, ScrollArea, Stroke, Ui};

#[derive(Debug, Clone, PartialEq, Eq)]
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
        (r"\to", "→"),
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
            if !rest.is_empty() {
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

fn render_inline_text(ui: &mut Ui, text: &str, base_color: Color32) {
    // Simple zero-panic inline formatting for **bold** and `code` spans wrapped in a LayoutJob
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = ui.available_width().max(120.0);

    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut buf = String::new();

    let flush_plain = |job: &mut egui::text::LayoutJob, buf: &mut String| {
        if !buf.is_empty() {
            job.append(
                buf,
                0.0,
                egui::TextFormat {
                    font_id: FontId::proportional(14.0),
                    color: base_color,
                    ..Default::default()
                },
            );
            buf.clear();
        }
    };

    while i < n {
        if i + 1 < n && chars[i] == '*' && chars[i + 1] == '*' {
            if let Some(rel_end) = chars[i + 2..].windows(2).position(|w| w == ['*', '*']) {
                flush_plain(&mut job, &mut buf);
                let bold_str: String = chars[i + 2..i + 2 + rel_end].iter().collect();
                job.append(
                    &bold_str,
                    0.0,
                    egui::TextFormat {
                        font_id: FontId::proportional(14.2),
                        color: Color32::from_rgb(241, 245, 249),
                        ..Default::default()
                    },
                );
                i = i + 4 + rel_end;
                continue;
            }
        }
        if chars[i] == '`' {
            if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '`') {
                flush_plain(&mut job, &mut buf);
                let code_str: String = chars[i + 1..i + 1 + rel_end].iter().collect();
                job.append(
                    &code_str,
                    0.0,
                    egui::TextFormat {
                        font_id: FontId::monospace(12.8),
                        color: Color32::from_rgb(94, 234, 212),
                        background: Color32::from_rgb(20, 30, 38),
                        ..Default::default()
                    },
                );
                i = i + 2 + rel_end;
                continue;
            }
        }
        buf.push(chars[i]);
        i += 1;
    }
    flush_plain(&mut job, &mut buf);
    ui.label(job);
}

pub fn render_rich_blocks(ui: &mut Ui, markdown: &str, id_salt: &str) {
    let blocks = parse_rich_blocks(markdown);
    for (idx, block) in blocks.iter().enumerate() {
        match block {
            RichBlock::Heading { level, text } => {
                ui.add_space(4.0);
                let size = match level {
                    1 => 18.0,
                    2 => 16.5,
                    _ => 15.0,
                };
                ui.label(
                    RichText::new(text)
                        .size(size)
                        .strong()
                        .color(Color32::from_rgb(240, 246, 252)),
                );
                ui.add_space(2.0);
            }
            RichBlock::Paragraph(text) => {
                render_inline_text(ui, text, Color32::from_rgb(214, 222, 235));
                ui.add_space(4.0);
            }
            RichBlock::BulletItem { marker, text } => {
                ui.horizontal_top(|ui| {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(marker)
                            .monospace()
                            .strong()
                            .color(Color32::from_rgb(20, 184, 166)),
                    );
                    ui.vertical(|ui| {
                        render_inline_text(ui, text, Color32::from_rgb(214, 222, 235));
                    });
                });
                ui.add_space(2.0);
            }
            RichBlock::CodeBlock { lang, code } => {
                ui.add_space(3.0);
                Frame::none()
                    .fill(Color32::from_rgb(13, 16, 23))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(42, 50, 65)))
                    .rounding(Rounding::same(6.0))
                    .inner_margin(Margin::same(8.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let title = if lang.is_empty() { "schematic / code" } else { lang.as_str() };
                            ui.label(
                                RichText::new(title)
                                    .monospace()
                                    .size(11.0)
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("Copy").clicked() {
                                    ui.output_mut(|o| o.copied_text = code.clone());
                                }
                            });
                        });
                        ui.separator();
                        ScrollArea::horizontal()
                            .id_salt(format!("{id_salt}_code_{idx}"))
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(code)
                                            .monospace()
                                            .size(12.5)
                                            .color(Color32::from_rgb(203, 213, 225)),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            });
                    });
                ui.add_space(4.0);
            }
        }
    }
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
