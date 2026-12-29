//! A graph as text: what a development probe writes and a host-only bench replays.

use std::collections::{BTreeMap, BTreeSet};

use super::{Graph, Op, Rows, Tensor, Use};

/// A development probe (`docs/guide/l1-residency.md`): `TT_PROBE_RESIDENCY_GRAPHS=<dir>` writes
/// every graph [`Plan::make_rows`] plans, with its budget and row delivery, to `<dir>` as it starts
/// ([`Graph::write_text`]), and prints how long the plan took; a host-only bench replays them
/// ([`Graph::read_text`]).
///
/// [`Plan::make_rows`]: super::Plan::make_rows
pub(super) fn graphs_dir() -> Option<&'static std::path::PathBuf> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("TT_PROBE_RESIDENCY_GRAPHS").map(Into::into))
        .as_ref()
}

fn rows_text(rows: Rows) -> String {
    match rows {
        Rows::Gddr => "gddr".into(),
        Rows::Multicast => "mcast".into(),
        Rows::Held(h) => format!("held:{h}"),
    }
}

fn rows_parse(s: &str) -> Option<Rows> {
    match s {
        "gddr" => Some(Rows::Gddr),
        "mcast" => Some(Rows::Multicast),
        _ => s.strip_prefix("held:")?.parse().ok().map(Rows::Held),
    }
}

impl Graph {
    /// `self`, and what it is planned with (`budget`, `rows`), as text: a line a op, a tensor and a
    /// use, tab-separated. [`Graph::read_text`] reads it back. Development only.
    #[doc(hidden)]
    pub fn write_text(
        &self,
        budget: u64,
        rows: Rows,
        w: &mut impl std::io::Write,
    ) -> std::io::Result<()> {
        let tiles = |m: &BTreeMap<usize, BTreeSet<u32>>| -> String {
            m.iter()
                .map(|(u, t)| {
                    let list: Vec<String> = t.iter().map(|x| x.to_string()).collect();
                    format!("{u}:{}", list.join(","))
                })
                .collect::<Vec<_>>()
                .join(";")
        };
        writeln!(
            w,
            "graph\t{}\t{budget}\t{}",
            self.unattributed,
            rows_text(rows)
        )?;
        for o in &self.ops {
            let ts: Vec<String> = o.tensors.iter().map(|t| t.to_string()).collect();
            writeln!(
                w,
                "op\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                o.label,
                o.what,
                o.signature,
                o.l1_top,
                o.l1_need,
                o.external[0],
                o.external[1],
                ts.join(",")
            )?;
        }
        for t in &self.tensors {
            writeln!(
                w,
                "tensor\t{}\t{}\t{}\t{}",
                t.tiles,
                t.slot_bytes,
                u8::from(t.internal),
                u8::from(t.agent)
            )?;
            for u in &t.uses {
                writeln!(
                    w,
                    "use\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    u.op,
                    u.bytes[0],
                    u.bytes[1],
                    u8::from(u.plain),
                    tiles(&u.reads),
                    tiles(&u.writes),
                    u.kinds
                )?;
            }
        }
        Ok(())
    }

    /// A graph [`Graph::write_text`] wrote, with its budget and row delivery. Its labels are
    /// leaked (`&'static str`): development only.
    #[doc(hidden)]
    pub fn read_text(r: impl std::io::BufRead) -> Result<(Graph, u64, Rows), String> {
        let mut g = Graph::default();
        let mut head = None;
        let num = |s: &str| -> Result<u64, String> { s.parse().map_err(|e| format!("{s:?}: {e}")) };
        let tiles = |s: &str| -> Result<BTreeMap<usize, BTreeSet<u32>>, String> {
            let mut m = BTreeMap::new();
            for part in s.split(';').filter(|p| !p.is_empty()) {
                let (u, list) = part.split_once(':').ok_or_else(|| format!("{part:?}"))?;
                let set: BTreeSet<u32> = list
                    .split(',')
                    .filter(|x| !x.is_empty())
                    .map(|x| x.parse().map_err(|e| format!("{x:?}: {e}")))
                    .collect::<Result<_, _>>()?;
                m.insert(u.parse().map_err(|e| format!("{u:?}: {e}"))?, set);
            }
            Ok(m)
        };
        let leak = |s: &str| -> &'static str { Box::leak(s.to_string().into_boxed_str()) };
        for line in r.lines() {
            let line = line.map_err(|e| e.to_string())?;
            let f: Vec<&str> = line.split('\t').collect();
            match f[0] {
                "graph" => {
                    g.unattributed = num(f[1])?;
                    head = Some((num(f[2])?, rows_parse(f[3]).ok_or("rows")?));
                }
                "op" => g.ops.push(Op {
                    label: leak(f[1]),
                    what: leak(f[2]),
                    signature: f[3].to_string(),
                    l1_top: num(f[4])?,
                    l1_need: num(f[5])?,
                    external: [num(f[6])?, num(f[7])?],
                    tensors: f[8]
                        .split(',')
                        .filter(|x| !x.is_empty())
                        .map(|x| x.parse().map_err(|e| format!("{x:?}: {e}")))
                        .collect::<Result<_, _>>()?,
                }),
                "tensor" => g.tensors.push(Tensor {
                    tiles: num(f[1])? as usize,
                    slot_bytes: num(f[2])?,
                    internal: f[3] == "1",
                    agent: f.get(4) == Some(&"1"),
                    uses: Vec::new(),
                }),
                "use" => {
                    let u = Use {
                        op: num(f[1])? as usize,
                        bytes: [num(f[2])?, num(f[3])?],
                        plain: f[4] == "1",
                        reads: tiles(f[5])?,
                        writes: tiles(f.get(6).copied().unwrap_or(""))?,
                        kinds: f.get(7).map_or(Ok(0), |k| num(k))? as u16,
                    };
                    g.tensors
                        .last_mut()
                        .ok_or("a use before its tensor")?
                        .uses
                        .push(u);
                }
                other => return Err(format!("a line of {other:?}")),
            }
        }
        let (budget, rows) = head.ok_or("no graph line")?;
        Ok((g, budget, rows))
    }
}
