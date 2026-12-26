//! A role program with its block repeats: the instructions as the program
//! slot holds them, and `(start, len, count)` loops the role runner expands
//! as it pushes (`tt_isa::mailbox::loops`: a header stored with the program).
//!
//! How a body too long for the 32-entry replay buffer (`frontend::REPLAY`)
//! runs without being unrolled into the 8192-word program slot: an SFPU row
//! loop of 300 instructions is stored once and pushed 32 times. Nothing here
//! is an instruction of its own -- the loops are a header stored with the
//! program, flagged in its length -- and what reaches the coprocessor is exactly
//! [`Code::expand`]'s stream, which is what every model and gate runs.

use tt_isa::isa::Instruction;
use tt_isa::mailbox::loops;

/// `ins[start..start + len]` pushed `count` times where it is stored once.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Loop {
    pub start: u32,
    pub len: u32,
    pub count: u32,
}

impl Loop {
    fn end(self) -> u32 {
        self.start + self.len
    }
}

/// Three role programs and each one's block repeats, as a looped builder returns them.
pub type LoopedRoles = ([Vec<Instruction>; 3], [Vec<Loop>; 3]);

/// Why a program's loops cannot be handed to the runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopError {
    /// More than `mailbox::loops::MAX`.
    TooMany(usize),
    /// A field does not fit `mailbox::loops::entry`, or a loop runs past the
    /// program.
    Field(Loop),
    /// Two loops overlap without one holding the other, or one is three deep.
    Nesting(Loop, Loop),
}

impl std::fmt::Display for LoopError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoopError::TooMany(n) => {
                write!(f, "{n} block repeats, past the runner's {}", loops::MAX)
            }
            LoopError::Field(l) => write!(f, "block repeat {l:?} does not fit the runner's table"),
            LoopError::Nesting(a, b) => write!(
                f,
                "block repeats {a:?} and {b:?} neither disjoint nor nested once"
            ),
        }
    }
}

impl std::error::Error for LoopError {}

/// Instructions and the loops over them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Code {
    pub ins: Vec<Instruction>,
    pub loops: Vec<Loop>,
}

impl Code {
    /// The plain program: no loops.
    pub fn plain(ins: Vec<Instruction>) -> Self {
        Code {
            ins,
            loops: Vec::new(),
        }
    }

    /// `self`, then `next`: `next`'s loops moved past `self`'s instructions.
    pub fn then(mut self, next: Code) -> Code {
        let shift = self.ins.len() as u32;
        self.ins.extend(next.ins);
        self.loops.extend(next.loops.into_iter().map(|l| Loop {
            start: l.start + shift,
            ..l
        }));
        self
    }

    /// The stream the runner pushes: each loop's range `count` times, as
    /// `tt_firmware::corpus::Pusher::span` walks it.
    pub fn expand(&self) -> Vec<Instruction> {
        let mut out = Vec::new();
        span(&self.ins, &self.loops, 0, self.ins.len() as u32, &mut out);
        out
    }

    /// The first instruction, in the stream the backend receives, that makes the Configuration Unit
    /// read a GPR the Scalar Unit may still be writing (`tt_isa::hazard::Settling`): silicon then
    /// takes the old value, now and then, where ttsim never does. Each loop's body is walked twice,
    /// so what its end leaves unsettled for its start is seen. `MOP`s are left out: no template of
    /// ours writes a GPR or the configuration.
    pub fn unsettled(&self) -> Option<Instruction> {
        use tt_isa::isa::generated::defs;
        let twice = Code {
            ins: self.ins.clone(),
            loops: self
                .loops
                .iter()
                .map(|l| Loop {
                    count: l.count.min(2),
                    ..*l
                })
                .collect(),
        };
        let mut words = twice.expand();
        words.retain(|i| ![defs::MOP.opcode(), defs::MOP_CFG.opcode()].contains(&i.def().opcode()));
        // A replay of slots an earlier program recorded expands to nothing the model knows: the
        // words themselves are walked then.
        let stream = crate::loops::frontend_stream(&words, None).unwrap_or(words);
        let mut settling = tt_isa::hazard::Settling::default();
        stream.into_iter().find(|&i| settling.next(i))
    }

    /// The program as its slot stores it and the length word that names it
    /// (`mailbox::loops`): with loops, a header -- their count, their entries
    /// -- before the code, and `LOOPED` set in the length; without, the code
    /// alone. Checked as the runner checks it.
    pub fn stored(&self) -> Result<(Vec<u32>, u32), LoopError> {
        let code = self.ins.iter().map(|i| i.word());
        if self.loops.is_empty() {
            let words: Vec<u32> = code.collect();
            let n = words.len() as u32;
            return Ok((words, n));
        }
        check(&self.loops, self.ins.len() as u32)?;
        let mut words = vec![self.loops.len() as u32];
        for l in &self.loops {
            words.push(loops::entry(l.start, l.len, l.count).ok_or(LoopError::Field(*l))?);
        }
        words.extend(code);
        let n = words.len() as u32;
        Ok((words, n | loops::LOOPED))
    }

    /// Prepend a `mailbox::params` header to an encoded `(words, len_word)` program, returning
    /// `(words, len_word | PARAMED)`. Validates `1 <= entries.len() <= params::MAX`.
    pub fn pack_params(
        params: &[(tt_isa::mailbox::params::Kind, u32, bool, u32)],
        (body, len_word): (Vec<u32>, u32),
    ) -> Result<(Vec<u32>, u32), &'static str> {
        use tt_isa::mailbox::params;
        if params.is_empty() || params.len() > params::MAX {
            return Err("param count must be in 1..=mailbox::params::MAX");
        }
        if len_word & (tt_isa::ttinsn::FUSED | tt_isa::dataflow::STREAMED) != 0 {
            return Err("PARAMED cannot combine with FUSED or STREAMED");
        }
        let mut out = Vec::with_capacity(1 + params.len() + body.len());
        out.push(params.len() as u32);
        for &(kind, arg_idx, shift16, target) in params {
            out.push(params::entry(kind, arg_idx, shift16, target).ok_or("invalid param entry")?);
        }
        out.extend_from_slice(&body);
        let total_len = out.len() as u32;
        Ok((
            out,
            total_len | (len_word & loops::LOOPED) | params::PARAMED,
        ))
    }

    /// The program as fused `.ttinsn` code (`tt_isa::ttinsn`): RISC-V code that pushes
    /// [`Code::expand`]'s stream by executing it, its loops counted loops. Checked three ways
    /// before it is returned: the loops as the runner checks them, the code by
    /// `tt_isa::ttinsn::validate` (the gate for code written at run time), and its pushes, run
    /// on the host, against [`Code::expand`] word for word. `Err` for a program with no fused
    /// form (a seed directive, a body past a branch's reach), which the runner pushes instead.
    pub fn fused(&self) -> Result<Vec<u32>, FuseError> {
        use tt_isa::ttinsn;
        check(&self.loops, self.ins.len() as u32).map_err(FuseError::Loops)?;
        let code: Vec<u32> = self.ins.iter().map(|i| i.word()).collect();
        let ls: Vec<(u32, u32, u32)> = self
            .loops
            .iter()
            .map(|l| (l.start, l.len, l.count))
            .collect();
        let mut out = vec![0; code.len() + 4 * ls.len() + 1];
        let n = ttinsn::emit(&code, &ls, &mut out).map_err(FuseError::Refused)?;
        out.truncate(n);
        let want = self.expand();
        let mut at = 0;
        let mut same = true;
        ttinsn::execute(&out, |w| {
            same &= want.get(at).is_some_and(|i| i.word() == w);
            at += 1;
        })
        .map_err(FuseError::Refused)?;
        if !same || at != want.len() {
            return Err(FuseError::Differs);
        }
        Ok(out)
    }
}

/// Why a program has no fused form ([`Code::fused`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FuseError {
    Loops(LoopError),
    Refused(tt_isa::ttinsn::Refusal),
    /// The fused code would push other words than the runner: never expected, and refused.
    Differs,
}

/// The runner's rules: at most `MAX` loops, inside the program, any two
/// disjoint or one inside the other, at most two deep.
pub fn check(ls: &[Loop], len: u32) -> Result<(), LoopError> {
    if ls.len() > loops::MAX {
        return Err(LoopError::TooMany(ls.len()));
    }
    for &l in ls {
        if l.end() > len || loops::entry(l.start, l.len, l.count).is_none() {
            return Err(LoopError::Field(l));
        }
    }
    for &a in ls {
        let mut depth = 0;
        for &b in ls {
            if a == b {
                continue;
            }
            let disjoint = a.end() <= b.start || b.end() <= a.start;
            let inside =
                b.start <= a.start && a.end() <= b.end() && (a.start, a.len) != (b.start, b.len);
            let around =
                a.start <= b.start && b.end() <= a.end() && (a.start, a.len) != (b.start, b.len);
            if !(disjoint || inside || around) {
                return Err(LoopError::Nesting(a, b));
            }
            depth += usize::from(inside);
        }
        if depth > 1 {
            return Err(LoopError::Nesting(a, a));
        }
    }
    Ok(())
}

fn span(ins: &[Instruction], ls: &[Loop], lo: u32, hi: u32, out: &mut Vec<Instruction>) {
    let mut at = lo;
    loop {
        let next = ls
            .iter()
            .filter(|l| l.start >= at && l.end() <= hi && (l.start, l.end()) != (lo, hi))
            .min_by_key(|l| (l.start, std::cmp::Reverse(l.len)))
            .copied();
        let Some(l) = next else {
            out.extend_from_slice(&ins[at as usize..hi as usize]);
            return;
        };
        out.extend_from_slice(&ins[at as usize..l.start as usize]);
        for _ in 0..l.count {
            span(ins, ls, l.start, l.end(), out);
        }
        at = l.end();
    }
}

/// What a role's stream does to the unpackers and packer, run on the host: the
/// `Config` words every `UNPACR` and `PACR` reads, and the stream with the
/// address plumbing (`SETDMAREG`, `ADDDMAREG`, `WRCFG`, `NOP`) left out. The
/// oracle of a looped role against its unrolled form.
#[cfg(test)]
pub(crate) fn transfers(
    stream: &[Instruction],
) -> (Vec<std::collections::BTreeMap<u32, u32>>, Vec<u32>) {
    let mut gpr = [0u32; 64];
    let mut config = std::collections::BTreeMap::new();
    let (mut seen, mut rest) = (Vec::new(), Vec::new());
    for &i in stream {
        let op = |name: &str| i.operand(name).expect(name);
        match i.def().key() {
            "SETDMAREG_Immediate" => {
                let (half, v) = (op("ResultHalfReg"), op("NewValue"));
                let (r, shift) = ((half / 2) as usize, 16 * (half % 2));
                gpr[r] = gpr[r] & !(0xFFFF << shift) | v << shift;
            }
            "ADDDMAREG" => {
                let (l, r) = (op("LeftReg") as usize, op("RightReg") as usize);
                gpr[op("ResultReg") as usize] = gpr[l].wrapping_add(gpr[r]);
            }
            "WRCFG" => {
                assert_eq!(op("Is128Bit"), 0);
                config.insert(op("CfgIndex"), gpr[op("InputReg") as usize]);
            }
            "NOP" | "SFPNOP" => {}
            _ if i == crate::datapath::gpr_settled() => {}
            _ => {
                if matches!(i.def().mnemonic(), "UNPACR" | "PACR") {
                    seen.push(config.clone());
                }
                rest.push(i.word());
            }
        }
    }
    (seen, rest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loops::Item;
    use tt_isa::isa::generated::encode;

    fn ins(n: u32) -> Vec<Instruction> {
        (0..n).map(|k| encode::sfploadi(0, 2, k).unwrap()).collect()
    }

    fn imm(v: &[Instruction]) -> Vec<u32> {
        v.iter().map(|i| i.operand("Imm16").unwrap()).collect()
    }

    #[test]
    fn nested_loops_expand_as_the_runner_pushes() {
        let c = Code {
            ins: ins(8),
            loops: vec![
                Loop {
                    start: 1,
                    len: 5,
                    count: 2,
                },
                Loop {
                    start: 2,
                    len: 2,
                    count: 3,
                },
            ],
        };
        assert_eq!(
            imm(&c.expand()),
            [0, 1, 2, 3, 2, 3, 2, 3, 4, 5, 1, 2, 3, 2, 3, 2, 3, 4, 5, 6, 7]
        );
        let (words, len) = c.stored().unwrap();
        assert_eq!(
            len,
            11 | loops::LOOPED,
            "two entries, their count, eight words"
        );
        assert_eq!(words[0], 2);
    }

    /// A GPR stepped at a loop's end and written to the configuration at its start is seen where
    /// the loop runs twice, and in a body that is recorded and replayed.
    #[test]
    fn a_loop_that_ends_on_a_stepped_gpr_is_unsettled() {
        let step = encode::adddmareg(10, 11, 10).unwrap();
        let write = tt_isa::backend::write_word(10, 72).unwrap();
        let of = |body: Vec<Instruction>, count| {
            let len = body.len() as u32;
            let loops = vec![Loop {
                start: 1,
                len,
                count,
            }];
            let ins = [ins(1), body].concat();
            Code { ins, loops }.unsettled()
        };
        assert_eq!(of(vec![write, step], 1), None);
        assert_eq!(of(vec![write, step], 9), Some(write));
        let settled = vec![write, step, crate::datapath::gpr_settled()];
        assert_eq!(of(settled, 9), None);
        let body: Vec<Item> = [step, write].map(Item::I).to_vec();
        let replayed = crate::loops::lower_with(&[Item::Repeat { times: 40, body }], false).words;
        assert!(replayed.iter().any(|i| i.def().mnemonic() == "REPLAY"));
        assert_eq!(Code::plain(replayed).unsettled(), Some(write));
    }

    #[test]
    fn fused_code_pushes_the_expansion() {
        let c = Code {
            ins: ins(8),
            loops: vec![
                Loop {
                    start: 1,
                    len: 5,
                    count: 2,
                },
                Loop {
                    start: 2,
                    len: 2,
                    count: 3,
                },
            ],
        };
        let fused = c.fused().unwrap();
        assert_eq!(fused.len(), 8 + 2 * 3 + 1);
        let mut pushed = Vec::new();
        tt_isa::ttinsn::execute(&fused, |w| pushed.push(w)).unwrap();
        let want: Vec<u32> = c.expand().iter().map(|i| i.word()).collect();
        assert_eq!(pushed, want);
    }

    /// Every SFPU kind's three-role kernel, in each broadcast form and the decode form, over one
    /// tile and three: the math role's program fuses, and its fused code pushes its expansion
    /// word for word (checked inside `fused`). The others too, where they have a fused form.
    #[test]
    fn every_sfpu_kernel_fuses() {
        use crate::sfpu::{kernel, ops, ops::Broadcast};
        let mut fused = 0;
        for kind in (1..=crate::kind::LAST).chain(0x100..=0x1ff) {
            for (bcast, rows) in [
                (Broadcast::None, 32),
                (Broadcast::Row, 32),
                (Broadcast::Col, 32),
                (Broadcast::None, 1),
            ] {
                let Some((operands, math)) = ops::code_for_rows(kind, [0.5, 2.0], bcast, rows)
                else {
                    continue;
                };
                for tiles in [1usize, 3] {
                    let layout = kernel::plan_layout(tiles, operands).unwrap();
                    let (ins, loops) = kernel::roles_code(&layout, operands, &math);
                    let code = Code {
                        ins: ins[1].clone(),
                        loops: loops[1].clone(),
                    };
                    // What the runner cannot hold looped is built unrolled (`roles_unrolled`).
                    if code.stored().is_err() {
                        continue;
                    }
                    match code.fused() {
                        Ok(_) => fused += 1,
                        Err(e) => {
                            panic!("kind {kind:#x} {bcast:?} rows {rows} tiles {tiles}: {e:?}")
                        }
                    }
                }
            }
        }
        assert!(fused > 400, "{fused}");
    }

    #[test]
    fn what_the_runner_would_refuse_is_refused() {
        let over = Loop {
            start: 2,
            len: 4,
            count: 2,
        };
        let bad = [
            vec![
                Loop {
                    start: 0,
                    len: 3,
                    count: 2,
                },
                Loop {
                    start: 2,
                    len: 3,
                    count: 2,
                },
            ],
            vec![Loop {
                start: 0,
                len: 9,
                count: 2,
            }],
            vec![
                Loop {
                    start: 0,
                    len: 6,
                    count: 2,
                },
                over,
                Loop {
                    start: 3,
                    len: 1,
                    count: 2,
                },
            ],
            vec![Loop {
                start: 0,
                len: 1,
                count: 129,
            }],
        ];
        for ls in bad {
            assert!(check(&ls, 8).is_err(), "{ls:?}");
        }
    }
}
