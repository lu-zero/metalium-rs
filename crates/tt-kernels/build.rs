//! The source identity of the code that builds a product's programs and lists (this crate's and
//! `tt-isa`'s sources), for the caches a process keeps for the next one (`crate::cache`): a
//! choice measured by one build is never read by another, whose programs or candidates may
//! differ without the firmware images changing. FNV-1a over each file's path (relative to its
//! crate) and bytes, in path order; `TT_KERNELS_SOURCE`. And the same of `tt-isa` and the files that make a
//! product's programs and jobs alone (`PRODUCT`), `TT_PRODUCT_SOURCE`: what a shortlist
//! (`crate::shortlist`) is kept under.

use std::path::{Path, PathBuf};

/// The files that make a product's programs and jobs, under `src`, each with the folder of its name: a
/// file's modules are the file's ([`is_product`]). The session's and the tensors' are
/// not among them: they change with most commits, and a shortlist's candidates are timed again to
/// tell whether they changed a product.
const PRODUCT: [&str; 14] = [
    "bf16.rs",
    "bfp.rs",
    "channel.rs",
    "code.rs",
    "datapath.rs",
    "dm.rs",
    "kind.rs",
    "loops.rs",
    "matmul.rs",
    "matmul_order.rs",
    "program_cache.rs",
    "runtime.rs",
    "source_banks.rs",
    "tile_op",
];

/// Whether `rel`, a path under `src`, is one of [`PRODUCT`]'s: `matmul.rs` itself, or anything in `matmul/`.
fn is_product(rel: &Path) -> bool {
    PRODUCT
        .iter()
        .any(|p| rel.starts_with(p) || rel.starts_with(p.trim_end_matches(".rs")))
}

/// FNV-1a over length-prefixed parts.
struct Hash(u64);

impl Hash {
    fn eat(&mut self, bytes: &[u8]) {
        for &b in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else {
            out.push(p);
        }
    }
}

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let roots = [here.join("src"), here.join("../tt-isa/src")];
    // A file renamed out of the list would leave a shortlist's key silently: refused here.
    for f in PRODUCT {
        assert!(roots[0].join(f).exists(), "build.rs: PRODUCT names no {f}");
    }
    let mut every = Hash(0xcbf2_9ce4_8422_2325);
    let mut product = Hash(0xcbf2_9ce4_8422_2325);
    for (i, root) in roots.iter().enumerate() {
        println!("cargo:rerun-if-changed={}", root.display());
        let mut all = Vec::new();
        files(root, &mut all);
        all.sort();
        for f in all {
            let rel = f.strip_prefix(root).unwrap_or(&f);
            let name = format!("{i}:{}", rel.display());
            let bytes = std::fs::read(&f).unwrap_or_default();
            every.eat(name.as_bytes());
            every.eat(&bytes);
            if i == 1 || is_product(rel) {
                product.eat(name.as_bytes());
                product.eat(&bytes);
            }
        }
    }
    println!("cargo:rustc-env=TT_KERNELS_SOURCE={:016x}", every.0);
    println!("cargo:rustc-env=TT_PRODUCT_SOURCE={:016x}", product.0);
}
