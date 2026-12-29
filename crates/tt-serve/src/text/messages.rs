//! A request's messages made ready for a template: their text kept from being read as control tokens,
//! and what a template would take wrongly refused.

use serde_json::{Map, Value as Json};

use super::{err, TextError};

/// What Python's `str.strip` removes, which Qwen4's encoder calls: Unicode's whitespace, and the four
/// ASCII separators Rust does not count.
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// Each message's text between two marks, for a template to carry through to
/// [`Text::chat_ids`](super::Text::chat_ids):
/// its `content`, and an assistant's reasoning. An assistant's are stripped first, as the template
/// would have stripped them. A tool's result is a text of its own even where it is empty.
pub(super) fn marked(messages: &[Json], [open, close]: [char; 2]) -> Result<Vec<Json>, TextError> {
    let mark = |s: &str, role: &str| {
        let s = if role == "assistant" { py_strip(s) } else { s };
        match s {
            "" if role != "tool" => String::new(),
            _ => format!("{open}{s}{close}"),
        }
    };
    let mut out = messages.to_vec();
    for m in &mut out {
        let Some(m) = m.as_object_mut() else {
            return Err(err("a message is an object"));
        };
        let role = m
            .get("role")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned();
        for key in ["content", "reasoning_content", "reasoning"] {
            match m.get_mut(key) {
                None | Some(Json::Null) => {}
                Some(Json::String(s)) => *s = mark(s, &role),
                Some(_) => return Err(err(format!("a message's {key} is a string"))),
            }
        }
    }
    Ok(out)
}

/// The variables of a request that a [`Family::Recipients`](super::Family::Recipients) template is given.
const RECIPIENTS_VARS: [&str; 3] = ["reasoning_effort", "current_date", "cutoff_date"];

/// What a [`Family::Recipients`](super::Family::Recipients) template would take wrongly,
/// refused by name: it drops a message
/// of a role it does not know, writes its variables as they come (a date could hold a control token),
/// and breaks up control tokens within a content part but not across two.
pub(super) fn check_recipients(
    messages: &[Json],
    vars: &Map<String, Json>,
) -> Result<(), TextError> {
    for m in messages {
        let Some(m) = m.as_object() else {
            return Err(err("a message is an object"));
        };
        match m.get("role").and_then(Json::as_str) {
            Some("system" | "developer" | "user" | "assistant" | "tool") => {}
            role => {
                return Err(err(format!(
                    "a message's role is system, developer, user, assistant or tool, not {}",
                    role.unwrap_or("(none)")
                )))
            }
        }
        for key in ["content", "reasoning_content", "reasoning"] {
            if !matches!(m.get(key), None | Some(Json::Null | Json::String(_))) {
                return Err(err(format!("a message's {key} is a string")));
            }
        }
    }
    for (name, v) in vars {
        if !RECIPIENTS_VARS.contains(&name.as_str()) {
            return Err(err(format!(
                "the template variable {name}: this model takes {}",
                RECIPIENTS_VARS.join(", ")
            )));
        }
        if !v.is_null() && v.as_str().is_none_or(|v| v.contains("<|")) {
            return Err(err(format!("{name} is a string with no `<|` in it")));
        }
    }
    Ok(())
}

/// Every one of `tokens` in the strings of `v`, but in its keys, with `mark` for its first character.
pub(super) fn hide(v: &mut Json, tokens: &[&str], mark: char) {
    match v {
        Json::String(s) => {
            for t in tokens.iter().filter(|t| t.starts_with('<')) {
                if s.contains(t) {
                    *s = s.replace(t, &format!("{mark}{}", &t[1..]));
                }
            }
        }
        Json::Array(a) => a.iter_mut().for_each(|v| hide(v, tokens, mark)),
        Json::Object(o) => o.values_mut().for_each(|v| hide(v, tokens, mark)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_s_text_is_marked_and_nothing_else() {
        let m = |v: Json| marked(&[v], ['<', '>']).map(|m| m[0].clone());
        assert_eq!(
            m(serde_json::json!({"role": "user", "content": " a\n"})).unwrap(),
            serde_json::json!({"role": "user", "content": "< a\n>"})
        );
        assert_eq!(
            m(
                serde_json::json!({"role": "assistant", "content": "\u{1f} a\n",
                "reasoning_content": " \n", "tool_calls": []})
            )
            .unwrap(),
            serde_json::json!({"role": "assistant", "content": "<a>", "reasoning_content": "",
                "tool_calls": []})
        );
        assert!(m(serde_json::json!({"role": "user", "content": ["a"]})).is_err());
    }
}
