//! Tilize and detilize on the host for the matmul paths, over the host's threads.

use tt_isa::tile::L1Format;

/// A row-major `[rows, cols]` matrix as `tt_metal_32x32` tile images in
/// `format`, and the layout that describes them.
pub fn tilize_f32(
    values: &[f32],
    rows: usize,
    cols: usize,
    format: L1Format,
) -> (Vec<u8>, tt_layout::Layout) {
    use tt_layout::{tilize, HostDtype, Layout, TensorView};
    assert_eq!(values.len(), rows * cols);
    let layout = Layout::tt_metal_32x32(format, HostDtype::F32, [1, rows, cols]).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::contiguous(&bytes, HostDtype::F32, [1, rows, cols]);
    (tilize(&view, &layout).unwrap(), layout)
}

/// Bytes in one FP32 `tt_metal_32x32` tile image: the 16-byte header, then
/// 1024 datums.
pub const TILE_IMAGE_BYTES: usize = 16 + 1024 * 4;

/// [`tilize_f32`] for FP32 tiles, as one copy pattern: each 32x32 tile, in
/// row-major tile order, its 16-byte header then four 16x16 faces (top left,
/// top right, bottom left, bottom right), each row-major; zeros past `rows`
/// and `cols`. `tt_layout`'s tilizer handles every format element by element,
/// ~18 us a tile on the host -- more than the card's DMA takes to move it
/// (`silicon_bench_host_dma::session_transfers`). Checked against it
/// (`fast_tilize_is_tt_layouts`).
pub fn tilize_f32_fp32(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(values.len(), rows * cols);
    let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
    let mut out = vec![0u8; tiles * TILE_IMAGE_BYTES];
    tilize_into(
        |i| values[i].to_bits(),
        rows,
        cols,
        0..tiles,
        &mut out,
        TILE_IMAGE_BYTES,
    );
    out
}

/// Tiles `tiles` of a row-major `[rows, cols]` matrix of 32-bit datums
/// (`get(i)` is datum `i`'s bits), as [`tilize_f32_fp32`] lays each out, into
/// `out` one every `stride` bytes from its start: straight into the pinned
/// buffer a DMA upload sends from, with no copy of its own.
pub fn tilize_into(
    get: impl Fn(usize) -> u32 + Sync,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
) {
    let n = tiles.len();
    let threads = host_threads(n);
    if threads <= 1 {
        return tilize_serial(&get, rows, cols, tiles, out, stride);
    }
    // Contiguous runs of tiles, each thread its own run of `out`.
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        let get = &get;
        for (k, chunk) in out[..n * stride].chunks_mut(per * stride).enumerate() {
            let first = tiles.start + k * per;
            let run = first..(first + per).min(tiles.end);
            scope.spawn(move || tilize_serial(get, rows, cols, run, chunk, stride));
        }
    });
}

/// Tiles `tiles` of a row-major `[rows, cols]` matrix of F32 values (`get(i)` is value `i`'s
/// bits) packed in `format` as the card's packer packs them (`tt_layout::bfp::pack_tiles`) into
/// `out`, one every `stride` bytes:
/// [`tilize_into`]'s threads, straight into the pinned buffer a packed upload sends from.
pub fn pack_bfp_into<'a>(
    row: &(impl Fn(usize) -> &'a [f32] + Sync),
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    format: tt_layout::bfp::BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    over_tiles(tiles, out, stride, &|run, out| {
        tt_layout::bfp::pack_tiles(row, rows, cols, run, format, out, stride)
    })
}

/// [`pack_bfp_into`] of a matrix given by the block, decoded by the threads that pack it.
pub fn pack_source_into(
    source: &dyn tt_layout::source::RowSource,
    tiles: std::ops::Range<usize>,
    format: tt_layout::bfp::BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    over_tiles(tiles, out, stride, &|run, out| {
        tt_layout::bfp::pack_source(source, run, format, out, stride)
    })
}

/// `pack` over `tiles`, each `stride` bytes of `out`, in runs over the host's threads.
fn over_tiles(
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
    pack: &(impl Fn(std::ops::Range<usize>, &mut [u8]) + Sync),
) {
    let n = tiles.len();
    let threads = host_threads(n);
    if threads <= 1 {
        return pack(tiles, out);
    }
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut rest = out;
        let mut first = tiles.start;
        while first < tiles.end {
            let run = first..(first + per).min(tiles.end);
            // A run's last tile ends its data, not its slot: the next run starts a slot on.
            let take = (run.len() * stride).min(rest.len());
            let (chunk, tail) = std::mem::take(&mut rest).split_at_mut(take);
            rest = tail;
            scope.spawn(move || pack(run, chunk));
            first += per;
        }
    });
}

/// Threads to split `tiles` tiles of host tile conversion over: one per
/// [`HOST_TILES_PER_THREAD`], up to the host's cores. A tile is ~0.5 us of
/// conversion, a thread ~20 to spawn: on card 0's host, 64 tiles a thread
/// left a 1024-tile upload's tilize at 0.51 ms, 256 took it to 0.28.
fn host_threads(tiles: usize) -> usize {
    if tiles < 2 * HOST_TILES_PER_THREAD {
        return 1;
    }
    // Asked once: `available_parallelism` reads the cgroup's CPU quota
    // files on every call, ~40 us -- more than a small transfer's DMA.
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cores = *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    (tiles / HOST_TILES_PER_THREAD).clamp(1, cores.min(16))
}

/// Fewest tiles a thread of host tile conversion is given.
const HOST_TILES_PER_THREAD: usize = 256;

fn tilize_serial(
    get: &impl Fn(usize) -> u32,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
) {
    let ct = cols.div_ceil(32).max(1);
    let header = fp32_tile_header();
    for (n, t) in tiles.enumerate() {
        let image = &mut out[n * stride..][..TILE_IMAGE_BYTES];
        let (i, j) = (t / ct, t % ct);
        image[..16].copy_from_slice(&header);
        for face in 0..4 {
            let (fr, fc) = (face / 2, face % 2);
            let col0 = 32 * j + 16 * fc;
            let n = cols.saturating_sub(col0).min(16);
            for r in 0..16 {
                let row = 32 * i + 16 * fr + r;
                let at = 16 + (face * 256 + r * 16) * 4;
                let dst = &mut image[at..at + 64];
                if row >= rows || n == 0 {
                    dst.fill(0);
                    continue;
                }
                let base = row * cols + col0;
                for k in 0..16 {
                    let v = if k < n { get(base + k) } else { 0 };
                    dst[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
}

/// The header `tt_layout` gives every FP32 tile.
fn fp32_tile_header() -> [u8; 16] {
    use std::sync::OnceLock;
    static HEADER: OnceLock<[u8; 16]> = OnceLock::new();
    *HEADER.get_or_init(|| {
        let (image, _) = tilize_f32(&[0.0; 1024], 32, 32, L1Format::Fp32);
        image[..16].try_into().unwrap()
    })
}

/// Row-major `[rows, cols]` FP32 values from packed output tiles: each tile's
/// 1024 datums as [`tile_roles`] packs them, with no header, one after another
/// in row-major tile order -- [`tilize_f32_fp32`]'s faces, read back.
pub fn detilize_packed(packed: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
    assert!(packed.len() >= tiles * 4096, "not enough packed tiles");
    let mut out = vec![0f32; rows * cols];
    detilize_from(packed, 4096, 0, rows, cols, 0..tiles, &mut out);
    out
}

/// Tiles `tiles` of a `[rows, cols]` matrix into row-major `out`, from
/// `src`: tile `first + n`'s 1024 datums at `n * stride + skip` -- straight
/// out of the pinned buffer a DMA download lands in.
pub fn detilize_from(
    src: &[u8],
    stride: usize,
    skip: usize,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [f32],
) {
    let ct = cols.div_ceil(32).max(1);
    let threads = host_threads(tiles.len());
    // Split by whole tile rows, so each thread writes its own rows of `out`.
    let whole_rows = tiles.start % ct == 0 && tiles.end % ct == 0;
    if threads <= 1 || !whole_rows {
        return detilize_rows(src, stride, skip, rows, cols, tiles, out, 0);
    }
    let (r0, r1) = (tiles.start / ct, tiles.end / ct);
    let per = (r1 - r0).div_ceil(threads);
    let mine = &mut out[(32 * r0).min(rows) * cols..(32 * r1).min(rows) * cols];
    std::thread::scope(|scope| {
        for (k, chunk) in mine.chunks_mut(32 * per * cols).enumerate() {
            let (a, b) = (r0 + k * per, (r0 + (k + 1) * per).min(r1));
            let run = a * ct..b * ct;
            let src = &src[(run.start - tiles.start) * stride..];
            scope.spawn(move || detilize_rows(src, stride, skip, rows, cols, run, chunk, 32 * a));
        }
    });
}

/// [`detilize_from`] on one thread, into `out` holding rows from `row0`.
#[allow(clippy::too_many_arguments)]
fn detilize_rows(
    src: &[u8],
    stride: usize,
    skip: usize,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [f32],
    row0: usize,
) {
    let ct = cols.div_ceil(32).max(1);
    for (n, t) in tiles.enumerate() {
        let (i, j) = (t / ct, t % ct);
        let tile = &src[n * stride + skip..][..4096];
        for face in 0..4 {
            let (fr, fc) = (face / 2, face % 2);
            let col0 = 32 * j + 16 * fc;
            if col0 >= cols {
                continue;
            }
            let m = (cols - col0).min(16);
            for r in 0..16 {
                let row = 32 * i + 16 * fr + r;
                if row >= rows {
                    break;
                }
                let at = (face * 256 + r * 16) * 4;
                for (k, v) in out[(row - row0) * cols + col0..][..m]
                    .iter_mut()
                    .enumerate()
                {
                    let b = &tile[at + 4 * k..at + 4 * k + 4];
                    *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
        }
    }
}

/// [`detilize_packed`] through `tt_layout`'s detilizer: the oracle the fast
/// one is checked against.
#[cfg(test)]
fn detilize_packed_generic(packed: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    use tt_layout::{detilize, HostDtype, Layout, TensorViewMut};
    let layout = Layout::tt_metal_32x32(L1Format::Fp32, HostDtype::F32, [1, rows, cols]).unwrap();
    let mut images = Vec::with_capacity(layout.total_bytes());
    for tile in packed.chunks_exact(1024 * 4).take(layout.grid_tiles()) {
        images.extend_from_slice(&[0u8; 16]);
        images.extend_from_slice(tile);
    }
    assert_eq!(
        images.len(),
        layout.total_bytes(),
        "not enough packed tiles"
    );
    let mut out = vec![0u8; rows * cols * 4];
    let mut view = TensorViewMut::contiguous(&mut out, HostDtype::F32, [1, rows, cols]);
    detilize(&images, &layout, &mut view).unwrap();
    out.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod fast_layout {
    use super::*;

    fn values(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32) * 0.5 - 7.25).collect()
    }

    #[test]
    fn fast_tilize_is_tt_layouts() {
        for (rows, cols) in [
            (1usize, 1usize),
            (32, 32),
            (64, 784),
            (33, 17),
            (100, 70),
            (7, 129),
            // Enough tiles to split over threads, with ragged edges.
            (1000, 1000),
            (4096, 600),
        ] {
            let v = values(rows * cols);
            let (want, _) = tilize_f32(&v, rows, cols, L1Format::Fp32);
            assert!(tilize_f32_fp32(&v, rows, cols) == want, "[{rows}, {cols}]");
        }
    }

    /// `cargo test --release -p tt-kernels --lib tilize_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn tilize_speed() {
        let (rows, cols) = (1024, 1024);
        let v = values(rows * cols);
        let t = std::time::Instant::now();
        let bits: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
        let back: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
        println!("to_bits and back {:?}", t.elapsed());
        let t = std::time::Instant::now();
        let img = tilize_f32_fp32(&back, rows, cols);
        println!("tilize {:?} ({} B)", t.elapsed(), img.len());
    }

    #[test]
    fn fast_detilize_is_tt_layouts() {
        for (rows, cols) in [
            (1usize, 1usize),
            (32, 32),
            (64, 784),
            (33, 17),
            (100, 70),
            (7, 129),
            // Enough tiles to split over threads, with ragged edges.
            (1000, 1000),
            (4096, 600),
        ] {
            let (rt, ct) = (rows.div_ceil(32), cols.div_ceil(32));
            let packed: Vec<u8> = (0..rt * ct * 4096).map(|i| (i * 31 % 251) as u8).collect();
            let a = detilize_packed(&packed, rows, cols);
            let b = detilize_packed_generic(&packed, rows, cols);
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "[{rows}, {cols}]"
            );
        }
    }
}
