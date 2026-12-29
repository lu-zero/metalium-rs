//! What `cargo xtask plan` prints of a plan: each trace's totals and what its ops say.

use std::collections::BTreeMap;

use crate::json::Json;

/// Each trace's totals, as a Markdown table, and what its ops say (`whole`: the trace files, by
/// name, which alone hold the ops).
pub(super) fn summary(plan: &Json, whole: &BTreeMap<String, Json>) -> String {
    let mut s = String::from(
        "| trace | digest | ops | entries | max a unit | programs max | GDDR read MB | est us | notes |\n\
         |---|---|--:|--:|--:|--:|--:|--:|---|\n",
    );
    for t in plan.get("traces").arr() {
        let notes: Vec<&str> = t
            .get("notes")
            .arr()
            .iter()
            .map(|n| n.get("kind").str())
            .collect();
        s += &format!(
            "| {} | {} | {} | {} | {} | {} | {:.1} | {:.0} | {} |\n",
            t.get("trace").str(),
            t.get("digest").str(),
            t.get("ops").num(),
            t.get("entries").num(),
            t.get("entries_max").num(),
            t.get("programs_max").num(),
            t.get("gddr_read").num() / 1e6,
            t.get("est_us").num(),
            notes.join(", ")
        );
    }
    for t in plan.get("traces").arr() {
        s += &entry_path(t);
        s += &chunk_room(t);
        s += &traffic(t);
        s += &layers(t);
        let whole = whole.get(t.get("trace").str()).unwrap_or(t);
        s += &pairs(whole);
        s += &copies(whole);
        let mut by = std::collections::BTreeMap::<&str, usize>::new();
        for p in whole
            .get("op_rows")
            .arr()
            .iter()
            .flat_map(|o| o.get("products").arr())
        {
            *by.entry(p.get("by").str()).or_default() += 1;
        }
        if !by.is_empty() {
            let by: Vec<String> = by.iter().map(|(b, n)| format!("{b} {n}")).collect();
            s += &format!(
                "\n{}: who chose each product's block: {}.\n",
                t.get("trace").str(),
                by.join("; ")
            );
        }
        let missed = t.get("in_no_op").num();
        if missed != 0.0 {
            s += &format!(
                "\n{}: {missed:.0} of its {} entries are in no op's count.\n",
                t.get("trace").str(),
                t.get("entries").num()
            );
        }
    }
    s += &crate::plan_score::trust(plan);
    let q = plan.get("unanswered_questions").arr().len();
    s += &format!(
        "\nblock choices: {}; unanswered block questions: {q}\n",
        match plan.get("block_cache") {
            Json::Null => "none".to_string(),
            c => format!(
                "{} ({} read{})",
                c.get("path").str(),
                c.get("read").num(),
                if c.get("pinned") == &Json::Bool(true) {
                    ", pinned"
                } else {
                    ""
                }
            ),
        }
    );
    s
}

/// `tt_kernels::profile_mode::CARD_READ_GBPS`.
const CARD_GBPS: f64 = 512.0;

/// A chunk trace's rows, from its name (`Chunk { c: 256, len: 8704 }`, the generation drivers').
fn chunk_rows(name: &str) -> Option<f64> {
    let at = name.find("c: ")? + 3;
    let digits: String = name[at..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok().filter(|&c: &f64| c > 0.0)
}

/// What a chunk's streams are made of, a row at a time and by label, and the largest chunk the
/// GDDR left once it was stored would hold: its streams grow with the rows, all else stays. Scaled
/// to the whole model by its layers where the run marked them (`TT_SECTIONS=1`), as a stream a row
/// and the rows each GB of room holds: the room a whole model leaves is the card's, not this run's.
fn chunk_room(t: &Json) -> String {
    let name = t.get("trace").str();
    let Some(rows) = chunk_rows(name) else {
        return String::new();
    };
    let (entries, stream) = (t.get("entries").num(), t.get("gddr_bytes").num());
    if entries == 0.0 || stream == 0.0 {
        return String::new();
    }
    let labels = t.get("entries_by_label").arr();
    let sum = |k: &str| labels.iter().map(|l| l.get(k).num()).sum::<f64>();
    let (counted, whole, copies) = (sum("entries"), sum("whole_model"), sum("copies"));
    let free = t.get("gddr_free").num();
    let mut s = format!(
        "\n{name}: its streams take {:.1} MB, {:.0} entries and {:.0} KB a row. With {:.2} GB of GDDR \
         left once it was stored, the largest chunk at this context is about **{:.0} rows** with this \
         run's layers (the streams grow with the rows; the weights, caches and programs do not).",
        stream / 1e6,
        entries / rows,
        stream / rows / 1e3,
        free / 1e9,
        rows * (stream + free) / stream,
    );
    if counted > 0.0 && (whole - counted).abs() > 0.5 {
        let a_row = stream / rows * whole / counted;
        s += &format!(
            " Scaled to the whole model's layers, the streams take {:.2} MB a row: each GB of room \
             left after the whole model's weights and caches holds about {:.0} rows.",
            a_row / 1e6,
            1e9 / a_row
        );
    }
    s += "\n\n| label | entries a row | share | of them copies | whole model, a row |\n\
          |---|--:|--:|--:|--:|\n";
    for l in labels.iter().take(15) {
        let e = l.get("entries").num();
        s += &format!(
            "| {} | {:.0} | {:.1}% | {:.0} | {:.0} |\n",
            l.get("label").str(),
            e / rows,
            100.0 * e / entries,
            l.get("copies").num() / rows,
            l.get("whole_model").num() / rows
        );
    }
    s + &format!(
        "| all ({} labels) | {:.0} | | {:.0} | {:.0} |\n",
        labels.len(),
        entries / rows,
        copies / rows,
        whole / rows
    )
}

/// The trace's estimate and traffic scaled from this run's layers to the whole model's.
fn layers(t: &Json) -> String {
    let rows = t.get("layers").arr();
    if rows.is_empty() {
        return String::new();
    }
    let mut s = format!(
        "\n{}: scaled to the whole model (an op inside a layer runs once for each, any other once a \
         replay; all of it one card's time):\n\n| layer | here | whole model | ops | est ms here | est ms, whole model | traffic at \
         full speed, ms here | whole model |\n|---|--:|--:|--:|--:|--:|--:|--:|\n",
        t.get("trace").str()
    );
    let mut all = [0.0; 4];
    for r in rows {
        let (here, of) = (r.get("here").num(), r.get("of").num());
        let est = r.get("est_us").num() / 1e3;
        let moved = r.get("gddr").num() / CARD_GBPS / 1e6;
        let row = [est, est * of / here, moved, moved * of / here];
        for (a, x) in all.iter_mut().zip(row) {
            *a += x;
        }
        s += &format!(
            "| {} | {here} | {of} | {} | {:.1} | {:.1} | {:.1} | {:.1} |\n",
            r.get("kind").str(),
            r.get("ops").num(),
            row[0],
            row[1],
            row[2],
            row[3]
        );
    }
    s + &format!(
        "| all | | | | {:.1} | {:.1} | {:.1} | {:.1} |\n",
        all[0], all[1], all[2], all[3]
    )
}

/// Which op reads back what which other wrote (`tt_kernels::profile_mode::pairs`), the largest
/// over the whole model first.
fn pairs(t: &Json) -> String {
    let ops: BTreeMap<u64, &Json> = t
        .get("op_rows")
        .arr()
        .iter()
        .map(|o| (o.get("index").num() as u64, o))
        .collect();
    // As `tt_kernels::profile_mode::pairs::name`: without the layer, a long joined op cut short.
    let name = |o: &Json| {
        let (section, label) = (o.get("section").str(), o.get("label").str());
        let part = match section.split_once("].") {
            Some((layer, part)) if layer.contains('[') => part,
            _ => section.split('[').next().unwrap_or(section),
        };
        let parts: Vec<&str> = label.split(" + ").collect();
        let label = match parts[..] {
            [first, _, _, .., last] => format!("{first} + ... + {last} ({} parts)", parts.len()),
            _ => label.to_string(),
        };
        match part {
            "" => label,
            part => format!("{part}: {label}"),
        }
    };
    // How many, bytes once, bytes again, bytes over the whole model's layers.
    let mut by: BTreeMap<(String, String), [f64; 4]> = BTreeMap::new();
    for reader in ops.values() {
        let times = t
            .get("layers")
            .arr()
            .iter()
            .find(|l| {
                let layer = format!("{}[", l.get("kind").str());
                reader.get("section").str().starts_with(&layer)
            })
            .map_or(1.0, |l| l.get("of").num() / l.get("here").num());
        for p in reader.get("made_by").arr() {
            let [writer, once, again] = p.arr() else {
                continue;
            };
            let Some(writer) = ops.get(&(writer.num() as u64)) else {
                continue;
            };
            let s = by.entry((name(writer), name(reader))).or_default();
            let bytes = once.num() + again.num();
            // What exceeds all the writer wrote was read before, wherever an index points.
            let most = match writer.get("gddr_write").num() {
                wrote if wrote > 0.0 => once.num().min(wrote),
                _ => once.num(),
            };
            for (s, x) in s.iter_mut().zip([1.0, most, bytes - most, bytes * times]) {
                *s += x;
            }
        }
    }
    if by.is_empty() {
        return String::new();
    }
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by(|a, b| b.1[3].total_cmp(&a.1[3]));
    let mut s = format!(
        "\n{}: who reads back what who wrote, the largest first. A value with several readers is in several \
         rows. What an index on the card may skip is counted as read, so such a row is the most it can be.\n\n| written by | read by | pairs | MB read | of it again | whole model, MB |\n\
         |---|---|--:|--:|--:|--:|\n",
        t.get("trace").str()
    );
    for ((writer, reader), [n, once, again, model]) in rows.iter().take(20) {
        s += &format!(
            "| {writer} | {reader} | {n} | {:.1} | {:.1} | {:.1} |\n",
            (once + again) / 1e6,
            again / 1e6,
            model / 1e6
        );
    }
    s
}

/// The ops that only move data and read it more than four times over
/// (`tt_kernels::profile_mode::copies`), and how many moves cannot be judged.
fn copies(t: &Json) -> String {
    let ops = t.get("op_rows").arr();
    // `launches`: on every unit, and on the busiest.
    let launches = |o: &Json| o.get("launches").arr().first().map_or(0.0, Json::num);
    let moves = || ops.iter().filter(|o| launches(o) == 0.0);
    let hidden = |o: &Json| o.get("addresses_not_known").get("read").num();
    let placed =
        |o: &Json| o.get("gddr_read").num() - o.get("program_read_bytes").num() - hidden(o);
    let distinct = |o: &Json| o.get("gddr_read_distinct").num();
    let mut rows: Vec<&Json> = moves()
        .filter(|o| distinct(o) > 0.0 && placed(o) > 4.0 * distinct(o))
        .collect();
    let mut s = String::new();
    if !rows.is_empty() {
        rows.sort_by(|a, b| (placed(b) - distinct(b)).total_cmp(&(placed(a) - distinct(a))));
        s += &format!(
            "\n**Warning: {}: {} ops only move data and read it more than 4 times over, {:.1} MB more than \
             they need.**\n\n| op | label | what | section | read MB | distinct MB | times over |\n\
             |--:|---|---|---|--:|--:|--:|\n",
            t.get("trace").str(),
            rows.len(),
            rows.iter().map(|o| placed(o) - distinct(o)).sum::<f64>() / 1e6
        );
        for o in rows.iter().take(20) {
            s += &format!(
                "| {} | {} | {} | {} | {:.2} | {:.2} | {:.1} |\n",
                o.get("index").num(),
                o.get("label").str(),
                o.get("what").str(),
                o.get("section").str(),
                placed(o) / 1e6,
                distinct(o) / 1e6,
                placed(o) / distinct(o)
            );
        }
    }
    let unknown = moves().filter(|o| hidden(o) > 0.0).count();
    if unknown > 0 {
        s += &format!(
            "\n{}: {unknown} more ops only move data and read rows that an index on the card chooses: how \
             often they read the same row is not known.\n",
            t.get("trace").str()
        );
    }
    s
}

/// The trace's GDDR traffic at the card's full rate, and where its bytes come from.
fn traffic(t: &Json) -> String {
    let bytes = t.get("gddr_read").num() + t.get("gddr_write").num();
    if bytes == 0.0 || t.get("traffic").get("read").arr().is_empty() {
        return String::new();
    }
    let ms = |b: f64| b / CARD_GBPS / 1e6;
    let w = t.get("traffic");
    let parts: Vec<String> = w
        .get("summary")
        .arr()
        .iter()
        .map(|p| (p.get("what").str(), p.get("bytes").num()))
        .filter(|p| p.1 > 0.0)
        .map(|(what, b)| format!("{what} {:.2} GB ({:.0}%)", b / 1e9, 100.0 * b / bytes))
        .collect();
    let mut s = format!(
        "\n{}: traffic at full speed {:.1} ms ({:.1} MB read, {:.1} MB written, at {CARD_GBPS} GB/s, counted \
         and not measured): {}.\n\n| bytes | MB | read again, MB | ms at full speed |\n\
         |---|--:|--:|--:|\n",
        t.get("trace").str(),
        ms(bytes),
        t.get("gddr_read").num() / 1e6,
        t.get("gddr_write").num() / 1e6,
        parts.join(", "),
    );
    for r in w.get("read").arr() {
        let b: Vec<f64> = r.get("bytes").arr().iter().map(|b| b.num()).collect();
        let (first, again) = (b.first().unwrap_or(&0.0), b.get(1).unwrap_or(&0.0));
        if first + again > 0.0 {
            s += &format!(
                "| read: {} | {:.1} | {:.1} | {:.1} |\n",
                r.get("from").str(),
                (first + again) / 1e6,
                again / 1e6,
                ms(first + again)
            );
        }
    }
    for (what, key) in [
        ("of values the trace made", "picked_made"),
        ("of weights and inputs", "picked_constant"),
    ] {
        let b = w.get(key).num();
        if b > 0.0 {
            s += &format!(
                "| address not known: rows {what} | {:.1} | | {:.1} |\n",
                b / 1e6,
                ms(b)
            );
        }
    }
    for (how, key) in [("read again", "again"), ("written", "written")] {
        for p in w.get(key).arr() {
            let b = p.get("bytes").num();
            if b > 0.0 {
                s += &format!(
                    "| {how}: {} | {:.1} | | {:.1} |\n",
                    p.get("what").str(),
                    b / 1e6,
                    ms(b)
                );
            }
        }
    }
    s
}

/// A trace's path through its movers' entries, as Markdown; empty for a plan without it.
fn entry_path(t: &Json) -> String {
    let path = t.get("entry_path");
    let of = |k: &str| {
        let v = path.get(k).arr();
        (
            v.first().map_or(0.0, Json::num),
            v.get(1).map_or(0.0, Json::num),
        )
    };
    let (busiest, mean) = of("all");
    if busiest == 0.0 {
        return String::new();
    }
    let mut s = format!(
        "\n{}: every op waits for its slowest unit, so its entries' path is each op's busiest unit \
         summed, {busiest:.0}; dealt evenly it would be {mean:.0}, so {:.1}% of it is uneven work.\n\n\
         | entries | path | even | uneven |\n|---|--:|--:|--:|\n",
        t.get("trace").str(),
        100.0 * (busiest - mean) / busiest,
    );
    for (k, name) in [
        ("b", "core B holds"),
        ("nc", "core NC holds"),
        ("b_run", "core B runs, records expanded"),
        ("nc_run", "core NC runs, records expanded"),
    ] {
        let (b, m) = of(k);
        s += &format!("| {name} | {b:.0} | {m:.0} | {:.0} |\n", b - m);
    }
    s += "\n| most uneven ops | kernels | ops | busiest, summed | mean, summed | uneven |\n\
          |---|---|--:|--:|--:|--:|\n";
    for o in path.get("uneven").arr().iter().take(10) {
        let (b, m) = (o.get("busiest").num(), o.get("mean").num());
        s += &format!(
            "| {} | {} | {} | {b:.0} | {m:.0} | {:.0} |\n",
            o.get("label").str(),
            o.get("what").str(),
            o.get("ops").num(),
            b - m
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    /// A chunk trace says how many rows its streams cost and where they come from; the largest
    /// chunk is the rows the free GDDR and its own streams would hold. A trace that is not a
    /// chunk, or has no streams, says nothing.
    #[test]
    fn a_chunk_trace_names_its_entries_a_row_and_the_largest_chunk() {
        assert_eq!(chunk_rows("Chunk { c: 256, len: 8704 }"), Some(256.0));
        assert_eq!(chunk_rows("Step(8704)"), None);
        let t = crate::json::parse(
            r#"{"trace": "Chunk { c: 256, len: 8704 }", "entries": 2560, "gddr_bytes": 1000000,
                "gddr_free": 3000000, "entries_by_label": [
                  {"label": "float_reshape", "entries": 1536, "whole_model": 15360, "copies": 1280},
                  {"label": "matmul", "entries": 1024, "whole_model": 1024, "copies": 0}]}"#,
        )
        .unwrap();
        let s = chunk_room(&t);
        assert!(s.contains("10 entries and 4 KB a row"), "{s}");
        assert!(s.contains("about **1024 rows**"), "{s}");
        assert!(s.contains("| float_reshape | 6 | 60.0% | 5 | 60 |"), "{s}");
        assert!(s.contains("| all (2 labels) | 10 | | 5 | 64 |"), "{s}");
        // 16,384 counted whole-model entries of 2,560: 6.4 times 3,906 B a row, 25 KB; 40,000 rows a GB.
        assert!(s.contains("the streams take 0.03 MB a row"), "{s}");
        assert!(s.contains("holds about 40000 rows"), "{s}");
        let step = crate::json::parse(r#"{"trace": "Step(8704)", "entries": 10}"#).unwrap();
        assert_eq!(chunk_room(&step), "");
    }

    /// What the summary says of a trace's ops comes from the trace's own file: `plan.json` has
    /// none. An op with kernels is not warned about, nor rows an index on the card picks.
    #[test]
    fn the_summary_reads_the_ops_from_the_trace_files() {
        let op = |index: u32, launches: u32, read: u32, hidden: u32| {
            format!(
                r#"{{"index": {index}, "label": "float_reshape", "what": "native repack",
                    "launches": [{launches}, {launches}], "gddr_read": {read},
                    "program_read_bytes": 0, "gddr_read_distinct": 1000000,
                    "addresses_not_known": {{"read": {hidden}}},
                    "products": [{{"by": "planner"}}]}}"#
            )
        };
        let ops = [
            op(1, 0, 9_000_000, 0),
            op(2, 5, 9_000_000, 0),
            op(3, 0, 9_000_000, 8_500_000),
            op(4, 0, 4_000_000, 0),
        ];
        let plan = json::parse(r#"{"traces": [{"trace": "Chunk"}]}"#).unwrap();
        let file = format!(r#"{{"trace": "Chunk", "op_rows": [{}]}}"#, ops.join(","));
        let whole = [("Chunk".to_string(), json::parse(&file).unwrap())].into();
        let out = summary(&plan, &whole);
        assert!(
            out.contains("Chunk: 1 ops only move data and read it more than 4 times over, 8.0 MB"),
            "{out}"
        );
        assert!(
            out.contains("| 1 | float_reshape |") && !out.contains("| 2 | float"),
            "{out}"
        );
        assert!(out.contains("Chunk: 1 more ops only move data"), "{out}");
        assert!(
            out.contains("who chose each product's block: planner 4"),
            "{out}"
        );
        // The negative control: without the files there is nothing to say of the ops.
        assert!(!summary(&plan, &BTreeMap::new()).contains("only move data"));
    }

    /// The budget file parses; a limit holds or names what is over; a missing metric fails; the
    /// notes that refuse a capture are counted; a growth rule compares two configurations.
    /// A pair is named by its part of the layer, whatever the kind of layer, and scaled by the
    /// reader's. **Control:** ops that read nobody's values give no table.
    #[test]
    fn pairs_are_summed_over_the_kinds_of_layer() {
        let op = |index: u32, label: &str, section: &str, made_by: &str| {
            format!(
                r#"{{"index": {index}, "label": "{label}", "section": "{section}", "gddr_write": 800000,
                    "made_by": [{made_by}]}}"#
            )
        };
        let table = |first: &str, second: &str| {
            let ops = [
                op(0, "w + x + y + z", "a[1/10].in", ""),
                op(1, "r", "a[1/10].in", first),
                op(2, "w + x + y + z", "b[3/6].in", ""),
                op(3, "r", "b[3/6].in", second),
            ];
            let t = format!(
                r#"{{"trace": "T", "layers": [{{"kind": "a", "here": 1, "of": 10}},
                    {{"kind": "b", "here": 3, "of": 6}}], "op_rows": [{}]}}"#,
                ops.join(",")
            );
            pairs(&json::parse(&t).unwrap())
        };
        let s = table("[0, 1000000, 0]", "[2, 1000000, 500000]");
        assert!(
            s.contains("| in: w + ... + z (4 parts) | in: r | 2 | 2.5 | 0.9 | 13.0 |"),
            "{s}"
        );
        assert_eq!(table("", ""), "");
    }
}
