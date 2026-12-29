//! A row-parallel weight held as two halves (`TT_ROW_PARALLEL=halves`).

use crate::error::TtError;
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{BufferId, DramBuffers};
use tt_kernels::session::Session;
use tt_kernels::tensor::BlockMove;

impl DramBuffers {
    /// [`Engine::place_split`] on one card: nothing, unless `TT_ROW_PARALLEL=halves`
    /// (`crate::tp::set_row_parallel_halves`) and `dim` is 0 (a row-parallel projection, `o` or
    /// `down`): then the weight is held as two `K` row blocks split where two cards in the
    /// Megatron layout split it (`crate::tp::row_split`), and every product over it is the halves'
    /// arithmetic (`Session::matmul_dram_halves_as`), bit for bit the two cards'. The
    /// halves are read only as a product's `B`, cast (stored) half by half, and freed together;
    /// anything else is refused by name.
    pub fn place_split<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        dim: usize,
        segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        if dim != 0 || !crate::tp::row_parallel_halves()? {
            return Ok(());
        }
        let [rows, cols] = {
            let t = self.operand(id)?;
            [t.rows, t.cols]
        };
        if segments.iter().map(|s| s.0).sum::<usize>() != rows {
            return Err(TtError::Device(format!(
                "row-parallel halves: segments {segments:?} do not make the weight's {rows} rows"
            )));
        }
        let Some(h) = crate::tp::row_split(segments)? else {
            return Ok(());
        };
        let mut halves = [BufferId::MAX; 2];
        for (c, (k0, kc)) in [(0, h), (h, rows - h)].into_iter().enumerate() {
            let moves = [BlockMove {
                from: [k0, 0],
                to: [0, 0],
                extent: [kc, cols],
                transposed: false,
            }];
            match self.copy_blocks(s, id, &moves, [kc, cols]) {
                Ok((half, _)) => halves[c] = half,
                Err(e) => {
                    if c == 1 {
                        self.free(s, halves[0]);
                    }
                    return Err(e);
                }
            }
        }
        self.free(s, id);
        self.halves.insert(id, halves);
        Ok(())
    }

    /// A weight held as halves read by anything but a product with it as `B`.
    pub(super) fn halves_refused(&self, id: BufferId) -> TtError {
        let dims = |i: BufferId| {
            self.operand(i)
                .map(|t| [t.rows, t.cols])
                .unwrap_or_default()
        };
        let h = self.halves[&id];
        TtError::unsupported(format!(
            "row-parallel halves (TT_ROW_PARALLEL=halves): buffer {id}, a weight held as two `K` \
             row blocks {:?} and {:?}, is read only as a product's `B`, untransposed, by at most \
             32 rows of `A`",
            dims(h[0]),
            dims(h[1])
        ))
    }

    /// `f` on each half of a weight held as halves, the results a weight held as halves.
    pub(super) fn per_half<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        mut f: impl FnMut(
            &mut Self,
            &mut Session<T>,
            BufferId,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Option<Result<(BufferId, [usize; 2]), TtError>> {
        let h = *self.halves.get(&id)?;
        let lo = match f(self, s, h[0]) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        let hi = match f(self, s, h[1]) {
            Ok(r) => r,
            Err(e) => {
                self.free(s, lo.0);
                return Some(Err(e));
            }
        };
        self.next += 1;
        self.halves.insert(self.next, [lo.0, hi.0]);
        Some(Ok((self.next, [lo.1[0] + hi.1[0], lo.1[1]])))
    }
}
