//! The host-staged path: both operands tiled into one L1 image, and a product run from it.

use super::host_tilize::{detilize_packed, tilize_f32};
use super::layout::{plan_layout, tile_image_bytes, Layout, Staging};
use super::live_rows::LiveRows;
use super::src_route::SrcRoute;
use super::{matmul_roles_with, programs, Fidelity, MatmulSemaphores, OutputTile};
use tt_isa::format::TileFormat;
use tt_isa::tile::L1Format;

/// Where [`stage_matmul`] puts things in L1 on the host-staged path: `A`'s
/// tiles from here, then `B`'s, then the packed output tiles from
/// [`MATMUL_OUT`]. The start of the data arena (`tt_isa::l1::DATA`); the
/// GDDR path's layout is planned there instead ([`plan_layout_in`] with
/// [`Staging::Slots`], through `crate::l1`).
pub const MATMUL_STAGE: u64 = tt_isa::l1::DATA.base;
/// Where the packed output tiles go on the host-staged path.
pub const MATMUL_OUT: u64 = 0x8_0000;
const _: () = assert!(MATMUL_OUT > MATMUL_STAGE && MATMUL_OUT < tt_isa::l1::DATA.end);

/// A matmul `C[m, n] = A[m, k] @ B[k, n]` laid out for the device: both
/// operands tiled and padded by `tt_layout`, and the output tiles planned.
pub struct StagedMatmul {
    pub m: usize,
    pub n: usize,
    pub a: Vec<u8>,
    pub b: Vec<u8>,
    pub b_at: u64,
    pub outputs: Vec<OutputTile>,
    pub sems: MatmulSemaphores,
    pub init: Vec<crate::runtime::SemaphoreInit>,
}

impl StagedMatmul {
    /// Bytes of packed output: one 1024-datum FP32 tile per output tile.
    pub fn out_bytes(&self) -> usize {
        self.outputs.len() * 1024 * 4
    }
}

/// Tile `a` and `b` (row-major) in `in_fmt` and plan one [`OutputTile`] per
/// output tile, row-major, each accumulating its `k / 32` tile pairs in order
/// ([`plan_layout`]).
///
/// Padding is `tt_layout`'s zero, which is the identity for the accumulation.
pub fn stage_matmul(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    in_fmt: L1Format,
) -> Result<StagedMatmul, crate::runtime::RunError> {
    stage_matmul_with(a, b, [m, k, n], (in_fmt, in_fmt))
}

/// [`stage_matmul`] with `A` tiled in `formats.0` and `B` in `formats.1`, each `B` tile at the
/// stride of an `A` one (`formats.1`'s image no larger), as [`plan_layout`] places them.
pub fn stage_matmul_with(
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
    (a_fmt, b_fmt): (L1Format, L1Format),
) -> Result<StagedMatmul, crate::runtime::RunError> {
    let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    let Layout {
        b_at,
        outputs,
        a_at: _,
        sems,
        init,
    } = plan_layout(tiles, a_fmt)?;
    let (mut ta, la) = tilize_f32(a, m, k, a_fmt);
    let (mut tb, lb) = tilize_f32(b, k, n, b_fmt);
    assert_eq!(la.tiles_per_matrix(), tiles[0] * tiles[1]);
    assert_eq!(lb.tiles_per_matrix(), tiles[1] * tiles[2]);
    assert_eq!(la.image().total_bytes() as u64, tile_image_bytes(a_fmt));
    let (img_a, img_b) = (
        tile_image_bytes(a_fmt) as usize,
        tile_image_bytes(b_fmt) as usize,
    );
    assert!(img_b <= img_a, "B's tile image fits A's stride");
    if img_b < img_a {
        let mut spread = vec![0u8; tb.len() / img_b * img_a];
        for (t, image) in tb.chunks_exact(img_b).enumerate() {
            spread[t * img_a..t * img_a + img_b].copy_from_slice(image);
        }
        tb = spread;
    }
    // Each tile's values where its slot has them ([`TileFormat::data_offset`]): the host's image has
    // a header, a block-float slot none.
    for (tiles, format) in [(&mut ta, a_fmt), (&mut tb, b_fmt)] {
        let format = TileFormat::new(format);
        let (to, data) = (format.data_offset() as usize, format.data_bytes());
        let from = format.image().header_bytes();
        for tile in tiles.chunks_exact_mut(img_a) {
            tile.copy_within(from..from + data, to);
        }
    }
    debug_assert_eq!(b_at, (MATMUL_STAGE + ta.len() as u64).next_multiple_of(16));
    Ok(StagedMatmul {
        m,
        n,
        a: ta,
        b: tb,
        b_at,
        outputs,
        sems,
        init,
    })
}

/// `C[m, n] = A[m, k] @ B[k, n]` for row-major `f32` operands, on the Tensix
/// tile at `tile`, in one run: tiled and zero-padded by `tt_layout`, multiplied
/// through `route` at `fidelity`, accumulated in FP32 `Dst`, packed as FP32 and
/// de-tiled.
///
/// A shape too large for one run is refused ([`RunError::DoesNotFit`],
/// [`RunError::ProgramTooLong`]); [`plan`] and [`matmul_chunked`] split one.
///
/// [`RunError::DoesNotFit`]: crate::runtime::RunError::DoesNotFit
/// [`RunError::ProgramTooLong`]: crate::runtime::RunError::ProgramTooLong
#[allow(clippy::too_many_arguments)]
pub fn matmul<T: tt_device::Transport, N: tt_isa::noc::NocId>(
    dev: &mut tt_device::Device<T>,
    tile: tt_isa::noc::NocCoord<N>,
    images: &crate::runtime::RoleImages<'_>,
    a: &[f32],
    b: &[f32],
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    budget: u64,
) -> Result<Vec<f32>, crate::runtime::RunError> {
    matmul_with(a, b, mkn, route, fidelity, |kernel| {
        crate::runtime::run(dev, tile, images, kernel, budget)
    })
}

/// [`matmul`], with the kernel handed to `run` -- [`crate::runtime::run`], or a
/// [`crate::runtime::Resident`]'s `run` -- instead of a fixed runner.
pub fn matmul_with(
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    run: impl FnOnce(
        &crate::runtime::Kernel<'_>,
    ) -> Result<crate::runtime::Outcome, crate::runtime::RunError>,
) -> Result<Vec<f32>, crate::runtime::RunError> {
    use crate::runtime::{Kernel, Schedule};
    let fmts = route.src_formats();
    let staged = stage_matmul_with(a, b, [m, k, n], (fmts.a, fmts.b))?;
    let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    let roles = programs(
        (tiles, Staging::Host),
        route,
        fidelity,
        staged.sems,
        LiveRows::All,
        || matmul_roles_with(&staged.outputs, staged.sems, fmts, fidelity),
    );
    let [unpack, math, pack] = &*roles;
    let stage = [
        (MATMUL_STAGE, staged.a.as_slice()),
        (staged.b_at, staged.b.as_slice()),
    ];
    let read_back = [(MATMUL_OUT, staged.out_bytes())];
    let kernel = Kernel {
        stage: &stage,
        read_back: &read_back,
        // Every run leaves its semaphores as it found them (`MatmulSemaphores`).
        restores_semaphores: true,
        ..Kernel::new([unpack, math, pack], Schedule::Concurrent(&staged.init))
    };
    let out = run(&kernel)?;
    Ok(detilize_packed(&out.l1[0], m, n))
}
