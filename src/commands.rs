//! Reads the commands that a model wrote. Small models forget a bracket, put words around the array or leave out the tags.
//! What can only mean one thing is read, and the rest comes back with a reason that the model can act on.

use serde_json::Value;

#[derive(Debug, PartialEq)]
pub struct Written {
    pub commands: Vec<Value>,
    /// Some brackets were missing or left over.
    pub mended: bool,
}

/// `whole` is false when the model was cut at its token limit, and what is missing at the end can't be known.
pub fn read(text: &str, whole: bool) -> Result<Written, String> {
    let text = text.trim();
    if text.is_empty() || text.trim_matches(['`', '\n', ' ']).trim_start_matches("json").trim() == "[]" {
        return Ok(Written { commands: Vec::new(), mended: false });
    }
    let Some(start) = start_of(text) else {
        return Err("There is no command in it: a command is an object with \"op\".".into());
    };
    let text = &text[start..];
    let error = match values(text) {
        Ok(commands) => return checked(commands, false),
        Err(e) => e,
    };
    // A closing bracket in the wrong place is one too many, or the one before it is missing. Only one of them gives commands.
    let ways: Vec<String> = [true, false].into_iter().filter_map(|missing| mend(text, whole, missing)).collect();
    if ways.is_empty() && !whole {
        return Err("The commands were cut at the token limit. Write shorter ones.".into());
    }
    ways.iter().find_map(|w| checked(values(w).ok()?, true).ok()).ok_or(error)
}

fn checked(commands: Vec<Value>, mended: bool) -> Result<Written, String> {
    match commands.iter().find(|c| !c["op"].is_string()) {
        Some(c) => Err(format!("Each command is an object with \"op\", and this one isn't: {}", snippet(&c.to_string(), 0))),
        None => Ok(Written { commands, mended }),
    }
}

/// Where the array starts: the brackets just before the first `"op"`, or else the first one.
fn start_of(text: &str) -> Option<usize> {
    let op = text.find("\"op\"")?;
    let before = text[..op].trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '[' | '{')).len();
    text[before..op].find(['[', '{']).map(|i| before + i).or_else(|| text[..op].find(['[', '{']))
}

/// The commands of one or several arrays or objects in a row. Words after them are left out, unless they hold a command.
fn values(text: &str) -> Result<Vec<Value>, String> {
    let mut out = Vec::new();
    let mut rest = text;
    while rest.starts_with(['[', '{']) {
        let mut stream = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        match stream.next() {
            Some(Ok(Value::Array(items))) => out.extend(items),
            Some(Ok(value)) => out.push(value),
            Some(Err(e)) => return Err(format!("It isn't valid JSON: {}, near `{}`.", reason(&e), snippet(rest, offset(rest, &e)))),
            None => break,
        }
        rest = rest[stream.byte_offset()..].trim_start_matches(|c: char| c.is_whitespace() || c == ',');
    }
    match rest.contains("\"op\"") {
        true => Err(format!("It isn't valid JSON near `{}`.", snippet(rest, 0))),
        false => Ok(out),
    }
}

fn reason(e: &serde_json::Error) -> String {
    let text = e.to_string();
    text.split(" at line ").next().unwrap_or(&text).to_string()
}

fn offset(text: &str, e: &serde_json::Error) -> usize {
    let line: usize = text.split_inclusive('\n').take(e.line().saturating_sub(1)).map(str::len).sum();
    (line + e.column()).min(text.len())
}

/// A few words of the text around a place in it.
fn snippet(text: &str, at: usize) -> String {
    let from = text.char_indices().map(|(i, _)| i).take_while(|i| *i + 30 <= at).last().unwrap_or(0);
    text[from..].chars().take(60).collect()
}

/// Whether the text that starts here, at its quote, is the name of a field.
fn names_a_field(text: &str) -> bool {
    let mut escaped = false;
    let end = text.char_indices().skip(1).find(|(_, c)| {
        let ends = *c == '"' && !escaped;
        escaped = *c == '\\' && !escaped;
        ends
    });
    end.is_some_and(|(i, _)| text[i + 1..].trim_start().starts_with(':'))
}

/// Closes what was left open and drops what closes nothing. Only brackets and the quotes of a field's name change, and
/// never inside a text. `missing` says what to do with a bracket that doesn't close the last one: put the ones that it
/// skips, or drop it.
fn mend(text: &str, whole: bool, missing: bool) -> Option<String> {
    let mut out = String::with_capacity(text.len() + 4);
    let mut open: Vec<char> = Vec::new();
    let (mut in_text, mut escaped) = (false, false);
    let mut bare = 0;
    for (i, c) in text.char_indices() {
        if bare > 0 {
            bare -= 1;
            if bare == 0 {
                out.push(c);
                out.push('"');
                continue;
            }
        } else if !in_text {
            // {x: 1} for {"x": 1}
            let name = text[i..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').count();
            let starts = c.is_ascii_alphabetic() && open.last() == Some(&'}') && out.trim_end().ends_with(['{', ',']);
            if starts && text[i + name..].trim_start().starts_with(':') {
                out.push('"');
                out.push(c);
                bare = name - 1;
                if bare == 0 {
                    out.push('"');
                }
                continue;
            }
        }
        if in_text {
            in_text = escaped || c != '"';
            escaped = c == '\\' && !escaped;
            out.push(c);
            continue;
        }
        match c {
            '"' => {
                in_text = true;
                // A list has no named fields, so the object that they belong to was not opened.
                if open.last() == Some(&']') && names_a_field(&text[i..]) {
                    out.push('{');
                    open.push('}');
                }
            }
            '[' => open.push(']'),
            '{' => open.push('}'),
            ']' | '}' => {
                if !open.contains(&c) || (!missing && open.last() != Some(&c)) {
                    continue;
                }
                while let Some(closing) = open.pop().filter(|o| *o != c) {
                    out.push(closing);
                }
            }
            _ => {}
        }
        out.push(c);
    }
    if in_text || (!whole && !open.is_empty()) {
        return None;
    }
    out.extend(open.into_iter().rev());
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ops(text: &str) -> Result<(Vec<String>, bool), String> {
        read(text, true).map(|w| (w.commands.iter().map(|c| c["op"].as_str().unwrap().to_string()).collect(), w.mended))
    }

    #[test]
    fn what_can_only_mean_one_thing_is_read() {
        let one = |s: &str, mended| assert_eq!(ops(s), Ok((vec!["eval".to_string()], mended)), "{s}");
        one(r#"[{"op":"eval","code":"1"}]"#, false);
        one("```json\n[{\"op\":\"eval\",\"code\":\"1\"}]\n```", false);
        one(r#"Here it is [1]: {"op":"eval","code":"a[0]"} and that's all."#, false);
        one(r#"[{"code":"1","op":"eval"}]"#, false);
        one(r#"[{"op":"eval","code":"1""#, true);
        one(r#"{"op":"eval","code":"1"}]"#, false);
        assert_eq!(ops(r#"[{"op":"a"}],{"op":"b"} [{"op":"c"}]"#).unwrap().0, ["a", "b", "c"]);
        assert_eq!(ops("[]"), Ok((vec![], false)));
        assert_eq!(ops("```json\n[]\n```"), Ok((vec![], false)));
    }

    #[test]
    fn a_missing_bracket_is_put_where_the_next_one_needs_it() {
        // As a 7B model wrote it: the children of the subtraction are not closed.
        let text = r#"[{"op":"solid","root":{"op":"subtract","children":[{"op":"box"},{"op":"union","children":[{"op":"cylinder"}]}}]{"op":"state"}]"#;
        let read = read(text, true).unwrap();
        assert!(read.mended);
        assert_eq!(
            read.commands,
            [json!({"op":"solid","root":{"op":"subtract","children":[{"op":"box"},{"op":"union","children":[{"op":"cylinder"}]}]}}), json!({"op":"state"})]
        );
    }

    #[test]
    fn a_bracket_too_many_is_dropped() {
        // The first part closes the whole command, and the second one would be left outside.
        let text = r#"[{"op":"solid","parts":[{"name":"a","root":{"op":"box"}}},{"name":"b","root":{"op":"sphere"}}]}]"#;
        let read = read(text, true).unwrap();
        assert_eq!(read.commands, [json!({"op":"solid","parts":[{"name":"a","root":{"op":"box"}},{"name":"b","root":{"op":"sphere"}}]})]);
    }

    #[test]
    fn an_object_that_was_not_opened_is_opened() {
        let text = r#"[{"op":"solid","parts":[{"name":"a","root":{"op":"box"}},"name":"b","root":{"op":"sphere"}}]}]}]"#;
        let read = read(text, true).unwrap();
        assert_eq!(read.commands, [json!({"op":"solid","parts":[{"name":"a","root":{"op":"box"}},{"name":"b","root":{"op":"sphere"}}]})]);
    }

    #[test]
    fn a_name_without_quotes_gets_them() {
        let text = r##"[{"op":"canvas","code":"r=1, g:2","labels":[{"text":"A, b:","x":0.1,y:0.05,color:"#FF0000", scale : 1.0}]}]"##;
        let read = read(text, true).unwrap();
        assert_eq!(read.commands, [json!({"op":"canvas","code":"r=1, g:2","labels":[{"text":"A, b:","x":0.1,"y":0.05,"color":"#FF0000","scale":1.0}]})]);
    }

    #[test]
    fn the_rest_has_a_reason() {
        let error = |s: &str| ops(s).unwrap_err();
        assert!(error("[A is a knave and B is a knight.]").contains("no command"));
        assert!(error(r#"[{"op":"solid","root":{"op":"cylinder","radius":d/2,"height":4}}]"#).contains("d/2"));
        assert!(error(r#"[{"op":"figure","code":"show(y)}]"#).contains("JSON"), "a text that never ends");
        assert!(error(r#"[{"op":"eval","code":"1"}, 5]"#).contains("this one isn't: 5"));
        assert!(error(r#"[{"op":"eval","code":"1"}] or {"op":"eval","code":2+}"#).contains("JSON"), "no command is dropped without a word");
        assert!(read(r#"[{"op":"eval","code":"1"},{"op":"eval""#, false).unwrap_err().contains("token limit"));
        ops(&format!("[{{\"op\":\"é{}\",", "ñ".repeat(50))).unwrap_err();
    }
}
