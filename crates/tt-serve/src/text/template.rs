//! What `transformers` gives a chat template beside Jinja itself, written as Python writes it.

use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::ErrorKind;
use serde_json::Value as Json;

use super::{err, TextError};

/// `transformers`' template tags that render nothing at inference (`{% generation %}` marks the
/// assistant's tokens for training masks), removed so a standard Jinja engine parses the rest.
pub(super) fn strip_generation_tags(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        let Some(len) = rest[start..].find("%}") else {
            break;
        };
        let tag = &rest[start + 2..start + len];
        let name = tag.trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..start]);
        if name != "generation" && name != "endgeneration" {
            out.push_str(&rest[start..start + len + 2]);
        }
        rest = &rest[start + len + 2..];
    }
    out.push_str(rest);
    out
}

/// Python's `json.dumps(value, ensure_ascii=False, sort_keys=.., separators=.., indent=..)`, which
/// `transformers` registers as Jinja's `tojson`: maps in their own order unless sorted, Python's
/// separators (`", "` and `": "`, or `","` and `": "` with an indent).
fn py_json(
    v: &Value,
    sort_keys: bool,
    item: &str,
    key: &str,
    indent: Option<usize>,
    depth: usize,
    out: &mut String,
) -> Result<(), minijinja::Error> {
    let newline = |out: &mut String, depth: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * depth));
        }
    };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            let j = serde_json::to_value(v).map_err(|e| {
                minijinja::Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}"))
            })?;
            match j.as_f64() {
                // Python writes a float's integral value with its `.0`.
                Some(f) if j.is_f64() && f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 => {
                    out.push_str(&format!("{f:.1}"))
                }
                _ => out.push_str(&j.to_string()),
            }
        }
        ValueKind::String => {
            out.push_str(&Json::String(v.as_str().unwrap_or("").into()).to_string())
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = v.try_iter()?.collect();
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                newline(out, depth + 1);
                py_json(x, sort_keys, item, key, indent, depth + 1, out)?;
            }
            if !items.is_empty() {
                newline(out, depth);
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Value> = v.try_iter()?.collect();
            if sort_keys {
                keys.sort_by_key(|k| k.to_string());
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                newline(out, depth + 1);
                out.push_str(&Json::String(k.to_string()).to_string());
                out.push_str(key);
                py_json(
                    &v.get_item(k)?,
                    sort_keys,
                    item,
                    key,
                    indent,
                    depth + 1,
                    out,
                )?;
            }
            if !keys.is_empty() {
                newline(out, depth);
            }
            out.push('}');
        }
        _ => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson: a {} has no JSON form", v.kind()),
            ))
        }
    }
    Ok(())
}

/// Python's `json.dumps(v, ensure_ascii=False)`.
pub(crate) fn python_json(v: &Json) -> Result<String, TextError> {
    let mut out = String::new();
    py_json(
        &Value::from_serialize(v),
        false,
        ", ",
        ": ",
        None,
        0,
        &mut out,
    )
    .map_err(|e| err(format!("{e:#}")))?;
    Ok(out)
}

pub(super) fn tojson(v: Value, kwargs: Kwargs) -> Result<Value, minijinja::Error> {
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let indent: Option<usize> = kwargs.get("indent")?;
    let _: Option<bool> = kwargs.get("ensure_ascii")?;
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    let (item, key) = match separators.as_deref() {
        Some([i, k]) => (i.clone(), k.clone()),
        Some(_) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "tojson: separators is a pair",
            ))
        }
        None if indent.is_some() => (",".into(), ": ".into()),
        None => (", ".into(), ": ".into()),
    };
    let mut out = String::new();
    py_json(
        &v,
        sort_keys.unwrap_or(false),
        &item,
        &key,
        indent,
        0,
        &mut out,
    )?;
    // Inserted as written: the template's output is a prompt, not HTML.
    Ok(Value::from_safe_string(out))
}

/// `transformers`' `strftime_now(format)` for templates, of the directives a date takes (others are
/// refused). UTC, where `transformers` writes the host's local date.
pub(super) fn strftime_now(format: String) -> Result<String, minijinja::Error> {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    let (y, m, d) = civil(now.map_or(0, |d| d.as_secs() / 86_400));
    let out = format
        .replace("%Y", &format!("{y:04}"))
        .replace("%m", &format!("{m:02}"))
        .replace("%d", &format!("{d:02}"));
    if out.contains('%') {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("strftime_now({format:?}): only %Y, %m and %d"),
        ));
    }
    Ok(out)
}

/// The Gregorian year, month and day that many days after 1970-01-01.
fn civil(days: u64) -> (u64, u64, u64) {
    // In years that begin on 1 March, counted in 400-year eras from 0000-03-01.
    let z = days + 719_468;
    let (era, doe) = (z / 146_097, z % 146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = era * 400 + yoe + u64::from(month <= 2);
    (year, month, doy - (153 * mp + 2) / 5 + 1)
}

pub(super) fn raise_exception(msg: String) -> Result<Value, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
}

#[cfg(test)]
mod tests {
    use minijinja::Environment;

    use super::*;

    #[test]
    fn generation_tags_are_removed_and_nothing_else() {
        let t = "{%- if x -%}{%- generation -%}{{- r -}}{%- endgeneration -%}{%- endif -%}{% generation %}a{% endgeneration %}";
        assert_eq!(
            strip_generation_tags(t),
            "{%- if x -%}{{- r -}}{%- endif -%}a"
        );
        assert_eq!(strip_generation_tags("{{ a }} {% b"), "{{ a }} {% b");
    }

    #[test]
    fn days_are_dates() {
        // `date -u -d @$((days * 86400)) +%F`.
        for (days, date) in [
            (0, (1970, 1, 1)),
            (59, (1970, 3, 1)),
            (11_016, (2000, 2, 29)),
            (11_017, (2000, 3, 1)),
            (20_806, (2026, 12, 19)),
            (20_819, (2027, 1, 1)),
            (47_541, (2100, 3, 1)),
        ] {
            assert_eq!(civil(days), date, "{days}");
        }
        let now = strftime_now("%Y-%m-%d".into()).unwrap();
        assert!(now.len() == 10 && now.as_str() > "2026-12-22", "{now}");
        assert!(strftime_now("%d %b %Y".into()).is_err());
    }

    fn render(template: &str, ctx: Json) -> String {
        let mut env = Environment::new();
        env.add_filter("tojson", tojson);
        env.add_template_owned("t", template.to_owned()).unwrap();
        env.get_template("t")
            .unwrap()
            .render(Value::from_serialize(&ctx))
            .unwrap()
    }

    #[test]
    fn tojson_writes_what_python_writes() {
        let ctx = serde_json::json!({"x": {"b": 1, "a": [1.0, "é\n", null, true]}});
        // json.dumps(x, ensure_ascii=False)
        assert_eq!(
            render("{{ x | tojson }}", ctx.clone()),
            r#"{"b": 1, "a": [1.0, "é\n", null, true]}"#
        );
        // json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        assert_eq!(
            render(
                r#"{{ x | tojson(sort_keys=true, separators=(",", ":")) }}"#,
                ctx.clone()
            ),
            r#"{"a":[1.0,"é\n",null,true],"b":1}"#
        );
        // json.dumps(x, ensure_ascii=False, indent=2)
        assert_eq!(
            render("{{ x | tojson(indent=2) }}", ctx),
            "{\n  \"b\": 1,\n  \"a\": [\n    1.0,\n    \"é\\n\",\n    null,\n    true\n  ]\n}"
        );
    }
}
