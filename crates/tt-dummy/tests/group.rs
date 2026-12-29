//! Four dummy cards in a ring as one group, a server thread a card, as real cards are served (the
//! simulator serves every chip on one thread): their links found and proved, a step of all four
//! captured, and jobs of all four run while each card also runs its own. The dummy models no replay
//! (`README.md`): `crates/tt-tests/tests/step478_mesh_group.rs` replays one on the simulator.

use burn_tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::mesh_group::{all_gather, attach_with_opener, GroupConfig, GroupStateTraces};
use burn_tt::{TileChoice, TtBackend, TtDevice, TtTensor};
use tt_dummy::fixture::Cable;
use tt_dummy::{DummyOpener, Fixture};

type T = Tensor<TtBackend, 2>;
const N: u16 = 4;

/// Four cards like the development fixture's, numbered from `first`, two cables between neighbours,
/// less `cut`.
fn ring(first: u16, cut: Option<usize>) -> Fixture {
    let mut f = Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap();
    let card = f.cards[0].clone();
    f.cards = (first..first + N)
        .map(|n| {
            let mut c = card.clone();
            c.card = n;
            c
        })
        .collect();
    // Ends the fixture's cards have (`ENABLED_ETH`), each on one cable.
    let of = |n: u16| {
        let (n, up) = (first + n, first + (n + 1) % N);
        let ends = [((n, 3), (up, 6)), ((n, 4), (up, 7))];
        ends.map(|(a, b)| Cable { a, b })
    };
    f.cables = (0..N).flat_map(of).collect();
    if let Some(i) = cut {
        f.cables.remove(i);
    }
    f
}

fn attach(f: Fixture, d: &[TtDevice]) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    let config = GroupConfig::default();
    attach_with_opener(DummyOpener::new(f), d, TileChoice::Count(4), config)
}

fn native(t: &T) -> TtTensor {
    let t = t.clone().into_primitive().tensor();
    t.ensure_resident();
    t
}

fn of(t: &TtTensor) -> T {
    T::from_primitive(TensorPrimitive::Float(t.clone()))
}

#[test]
fn four_cards_step_together_while_each_runs_its_own_jobs() {
    let d: Vec<TtDevice> = (0..N).map(TtDevice::new).collect();
    let _guards = attach(ring(0, None), &d).unwrap_or_else(|e| panic!("{e}"));
    let zeros = |d: &TtDevice| T::from_data(TensorData::new(vec![0.0f32; 32 * 64], [32, 64]), d);
    let x: Vec<[TtTensor; 1]> = d.iter().map(|d| [native(&zeros(d))]).collect();
    let state: Vec<Vec<TtTensor>> = d.iter().map(|d| vec![native(&zeros(d))]).collect();
    let mut set = GroupStateTraces::new(&d[..], state.clone()).unwrap();
    let step = || {
        let parts: Vec<&[TtTensor]> = x.iter().map(|x| &x[..]).collect();
        let got = all_gather(&parts).unwrap();
        let next = |(got, state): (&Vec<Vec<TtTensor>>, &Vec<TtTensor>)| {
            let sum = got.iter().fold(of(&state[0]), |a, p| a + of(&p[0]));
            vec![native(&sum)]
        };
        let new: Vec<Vec<TtTensor>> = got.iter().zip(&state).map(next).collect();
        let out = |n: &Vec<TtTensor>| vec![native(&of(&n[0]).mul_scalar(1.0))];
        (new.iter().map(out).collect::<Vec<_>>(), new)
    };
    set.capture(0, &x, step).unwrap_or_else(|e| panic!("{e}"));
    std::thread::scope(|s| {
        for d in &d {
            s.spawn(move || {
                for _ in 0..50 {
                    let _ = native(&(zeros(d) + zeros(d)));
                }
            });
        }
        for _ in 0..50 {
            let parts: Vec<&[TtTensor]> = x.iter().map(|x| &x[..]).collect();
            let got = all_gather(&parts).unwrap_or_else(|e| panic!("{e}"));
            assert!(got.len() == d.len() && got.iter().all(|g| g.len() == d.len()));
        }
    });
}

#[test]
fn a_ring_short_of_a_cable_is_refused_by_the_hop_it_lacks() {
    let d: Vec<TtDevice> = (N..2 * N).map(TtDevice::new).collect();
    // The last hop's second cable.
    let e = attach(ring(N, Some(7)), &d)
        .map(drop)
        .unwrap_err()
        .to_string();
    assert!(e.contains("cards 7 and 4 have 1 of the 2 links"), "{e}");
}
