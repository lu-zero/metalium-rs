//! Tensor parallelism (`docs/guide/multi-card.md`) on silicon, cards 0 and 1: an
//! `N`-split product gathered into one whole-width tensor a card through column views and one
//! exchange (`tt_tests::tp`; the simulator's twin is `step291_mesh_gather`'s
//! `an_n_split_product_gathered_into_views_needs_no_join` and
//! `a_traced_chain_of_gathers_into_views_replays`), at a decode step's shapes, sessions on every
//! tile: the 1.7B's `o` (`[1, 2048] @ [2048, 2048]`) and a `gate|up`-wide product, under the
//! performance contract (BF16 `A`, BFP8 `B`, BF16 result) and with F32 operands.
//!
//! `cargo xtask silicon --release --device all --filter silicon_tp_gather`

#![cfg(feature = "silicon")]

use tt_device::tlb::WindowKind;
use tt_kernels::mesh::Mesh;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::Elem;
use tt_tests::tp::{
    self, a_traced_chain_of_gathers_replays, a_traced_chain_of_gathers_replays_lagged,
    split_gathered_is_the_whole_product, Split,
};
use tt_ttsim::fork_scope;

fn with_mesh(f: impl FnOnce(&mut Mesh<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut sessions = Vec::new();
        for card in [0u16, 1] {
            let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::All)
                .unwrap_or_else(|e| panic!("card {card}: {e}"));
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            sessions.push(s);
        }
        let links = {
            let [a, b] = &mut sessions[..] else {
                unreachable!()
            };
            let (da, db) = (a.device(), b.device());
            let wa = da.alloc_window(WindowKind::TwoMib).unwrap();
            let wb = db.alloc_window(WindowKind::TwoMib).unwrap();
            tt_tests::bench::wait_for_links(da, &wa, db, &wb, 2, std::time::Duration::from_secs(10))
        };
        let sessions: [Session<tt_kmd::Kmd>; 2] = sessions.try_into().ok().unwrap();
        let mut mesh =
            Mesh::new(sessions, [links[0], links[1]], tt_firmware_images::ETH_E1).unwrap();
        f(&mut mesh);
    }) {
        panic!("{e}");
    }
}

#[test]
fn split_products_gathered_into_views_are_the_whole_product() {
    with_mesh(|mesh| {
        for (m, k, n) in [(1, 2048, 2048), (1, 2048, 8192), (32, 512, 320)] {
            for (packed, out) in [(false, Elem::F32), (true, Elem::F32), (true, Elem::BF16)] {
                split_gathered_is_the_whole_product(
                    mesh,
                    Split {
                        m,
                        k,
                        n,
                        packed,
                        out,
                    },
                );
            }
        }
    });
}

#[test]
fn a_traced_chain_of_gathers_into_views_replays() {
    with_mesh(|mesh| {
        for (packed, out) in [(false, Elem::F32), (true, Elem::BF16)] {
            a_traced_chain_of_gathers_replays(
                mesh,
                Split {
                    m: 1,
                    k: 2048,
                    n: 2048,
                    packed,
                    out,
                },
            );
        }
    });
}

/// The chain with each card in turn held back before each replay (a long product on it): the
/// exchange's barriers kept (`tt_kernels::barriers`; run `1795981347` failed without them).
#[test]
fn a_traced_chain_with_a_card_behind_replays() {
    with_mesh(|mesh| {
        for lag in [0usize, 1] {
            for (packed, out) in [(false, Elem::F32), (true, Elem::BF16)] {
                a_traced_chain_of_gathers_replays_lagged(
                    mesh,
                    Split {
                        m: 1,
                        k: 2048,
                        n: 2048,
                        packed,
                        out,
                    },
                    Some(lag),
                );
            }
        }
    });
}

/// A link's window waits for its reads before it sends: firmware without that wait fails here. (One
/// that signals before its writes are acknowledged was not caught: they arrive before the reader.)
#[test]
fn exchanges_are_read_as_they_land() {
    with_mesh(|mesh| {
        let shapes = [(1, 32), (1, 512), (32, 480), (160, 1024)];
        tp::exchanges_are_read_as_they_land(mesh, &shapes, 20);
    });
}
