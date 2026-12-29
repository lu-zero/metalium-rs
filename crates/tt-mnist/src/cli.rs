//! The command line.

use burn_tt::Topology;

use crate::model::Act;
use crate::BATCH;

pub(super) struct Args {
    pub(super) topology: Topology,
    pub(super) epochs: usize,
    pub(super) steps: usize,
    pub(super) host: bool,
    /// `--infer`: the forward pass alone, no training.
    pub(super) infer: bool,
    /// `--trace`: with `--infer`, each batch a replay of a captured trace.
    pub(super) trace: bool,
    pub(super) batch: usize,
    pub(super) passes: usize,
    pub(super) activation: Act,
    /// `--model transformer`: the general-model benchmark instead of MNIST.
    pub(super) transformer: bool,
    pub(super) cnn: bool,
    pub(super) bf16: bool,
    /// Train with a hardware trace (capture step 0 and replay the steps after it): the default on
    /// one card without `--fusion`, the fastest way on every tile (2026-11-09: MNIST 1.39 against
    /// 1.81 ms a step eager, the transformer 3.75 against 9.42); `--eager` turns it off.
    pub(super) train_trace: bool,
    /// `--fusion`: enable Burn kernel fusion on device.
    pub(super) fusion: bool,
    /// `--hidden H1,H2,...`: hidden layer sizes.
    pub(super) hidden: Vec<usize>,
    /// `--data-parallel 0,1`: one replica a card, each its own batch, gradients all-reduced.
    pub(super) data_parallel: Option<Vec<u16>>,
    /// `--ethernet`: with `--data-parallel`, the all-reduce over the cards' Ethernet
    /// (`burn_tt::mesh_pair`), and traced as one trace a card.
    pub(super) ethernet: bool,
    /// `--resident-data`: traced MNIST training reads its batches from the training set kept on
    /// the card (`burn_tt::resident`), a replay writing row indices instead of a batch.
    pub(super) resident: bool,
}

const USAGE: &str = "\
usage: tt-mnist [--card N | --cards 0,1 | --data-parallel 0,1] [--tiles T] [--epochs E] [--steps S] [--host] [--activation A]
       tt-mnist --infer [--trace] [--batch B] [--passes P] [--card N | --cards 0,1] [--tiles T] [--host]
       tt-mnist --model transformer [--steps S] [--card N] [--tiles T] [--eager]

  --card N      train on /dev/tenstorrent/N (default 0)
  --cards 0,1   several cabled cards, matmuls sharded over Ethernet
  --tiles T     compute on T Tensix tiles of the card, or `all` (the default)
  --epochs E    passes over the 60 000 training images (default 1)
  --steps S     stop after S steps
  --host        also train on the host CPU (burn-flex), for comparison
  --bf16        store MNIST weights and activations in BF16 (single card);
                matrix accumulation, loss and trace input/output remain F32
  --hidden H    hidden layer sizes, comma-separated (default 512,256: 784-512-256-10, 535k params)
  --eager       train op by op instead of with a hardware trace (the trace, capturing step 0 and
                replaying the steps after it, is the default on one card without --fusion)
  --train-trace train with a hardware trace (the default where it applies)
  --fusion      enable Burn kernel fusion on device
  --data-parallel 0,1
                data-parallel training: a model replica on each card, each training its own
                batch of 64, gradients averaged across the cards in card order (host-staged
                all-reduce, burn_tt::distributed); traced (two traces a card) unless --eager.
                With --host, the same data-parallel steps on burn-flex
  --resident-data
                traced MNIST training reads each batch from the training set kept on the card
                (uploaded once, ~200 MB a card, bounded by 512 MiB), a step writing row indices
                instead of the batch (burn_tt::resident)
  --ethernet    with --data-parallel on two cards: the all-reduce over the cards' Ethernet
                (each gradient copied card to card as its tiles, no host), and traced as one
                trace a card
  --infer       benchmark inference alone: no training, the forward pass over
                the test set (untrained weights), so it profiles on its own
                (`TT_PROFILE`)
  --trace       with --infer: capture the forward pass once as a trace and
                replay it for every batch, each batch written from the host
  --batch B     inference batch size (default 64)
  --passes P    rounds over the test set (default 3)
  --activation A  the hidden layer's activation: relu (default), leaky-relu,
                gelu, tanh, sigmoid, silu, hard-sigmoid
  --model M     mnist (default), cnn (Conv2D/ReLU/AvgPool/Linear), or transformer: a small Burn transformer
                (embedding, pre-norm encoder layer, Linear head) trained S
                steps (default 50) on the card and on burn-flex, with the
                time per step of each and burn-tt's per-op report";

pub(super) fn args() -> Result<Args, String> {
    let mut a = Args {
        topology: Topology::single(0),
        epochs: 1,
        steps: usize::MAX,
        host: false,
        infer: false,
        trace: false,
        batch: BATCH,
        passes: 3,
        activation: Act::Relu,
        transformer: false,
        cnn: false,
        bf16: false,
        train_trace: false,
        fusion: false,
        hidden: vec![512, 256],
        data_parallel: None,
        ethernet: false,
        resident: false,
    };
    let mut tiles = None;
    let mut train_trace = None;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or(format!("{arg} needs a value\n\n{USAGE}"));
        let number = |v: String| {
            v.parse::<usize>()
                .map_err(|_| format!("{arg} {v}: not a number"))
        };
        match arg.as_str() {
            "--card" => {
                let v = value()?;
                a.topology =
                    Topology::single(v.parse().map_err(|_| format!("--card {v}: not a number"))?);
            }
            "--cards" => a.topology = Topology::parse(&value()?).map_err(|e| e.to_string())?,
            "--tiles" => tiles = Some(burn_tt::parse_tiles(&value()?).map_err(|e| e.to_string())?),
            "--epochs" => a.epochs = number(value()?)?,
            "--steps" => a.steps = number(value()?)?,
            "--host" => a.host = true,
            "--bf16" => a.bf16 = true,
            "--hidden" => {
                let v = value()?;
                a.hidden = v
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("--hidden {s}: not a number\n\n{USAGE}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if a.hidden.is_empty() {
                    return Err(format!("--hidden needs at least one layer size\n\n{USAGE}"));
                }
            }
            "--data-parallel" => {
                let v = value()?;
                let cards = v
                    .split(',')
                    .map(|c| c.trim().parse::<u16>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| format!("--data-parallel {v}: expected card numbers, e.g. 0,1"))?;
                if cards.len() < 2 || (1..cards.len()).any(|i| cards[..i].contains(&cards[i])) {
                    return Err(format!("--data-parallel {v}: at least two distinct cards"));
                }
                a.data_parallel = Some(cards);
            }
            "--ethernet" => a.ethernet = true,
            "--resident-data" => a.resident = true,
            "--train-trace" => train_trace = Some(true),
            "--eager" => train_trace = Some(false),
            "--fusion" => a.fusion = true,
            "--infer" => a.infer = true,
            "--trace" => a.trace = true,
            "--batch" => a.batch = number(value()?)?,
            "--passes" => a.passes = number(value()?)?,
            "--activation" => {
                let v = value()?;
                a.activation = Act::ALL
                    .iter()
                    .find(|(n, _)| *n == v)
                    .map(|(_, act)| *act)
                    .ok_or(format!(
                        "--activation {v}: not one of the choices\n\n{USAGE}"
                    ))?;
            }
            "--model" => match value()?.as_str() {
                "mnist" => {
                    a.transformer = false;
                    a.cnn = false;
                }
                "cnn" => {
                    a.transformer = false;
                    a.cnn = true;
                }
                "transformer" => {
                    a.transformer = true;
                    a.cnn = false;
                }
                v => {
                    return Err(format!(
                        "--model {v}: not mnist, cnn or transformer\n\n{USAGE}"
                    ))
                }
            },
            "-h" | "--help" => return Err(USAGE.into()),
            other => return Err(format!("unknown argument {other}\n\n{USAGE}")),
        }
    }
    if a.batch == 0 || a.batch > 10_000 || a.passes == 0 {
        return Err(format!(
            "--batch must be 1..=10000 and --passes at least 1\n\n{USAGE}"
        ));
    }
    // After the loop, so `--tiles` applies whichever order it came in.
    if let Some(t) = tiles {
        a.topology = a.topology.on_tiles(t).map_err(|e| e.to_string())?;
    }
    // Traced unless asked not to, where traced training exists: one card, no fusion.
    a.train_trace =
        train_trace.unwrap_or(matches!(a.topology, Topology::Single { .. }) && !a.fusion);
    if a.bf16 && (a.transformer || matches!(a.topology, Topology::Cards { .. })) {
        return Err("--bf16 currently requires MNIST execution on one card".into());
    }
    if a.data_parallel.is_some() {
        if a.bf16 || a.infer || a.fusion || a.cnn {
            return Err(
                "--data-parallel trains the MLP or the transformer in F32 for now: no --bf16, \
                 --infer, --fusion or --model cnn"
                    .into(),
            );
        }
        if matches!(
            a.topology,
            Topology::Cards { .. } | Topology::TensorParallel { .. }
        ) {
            return Err("--data-parallel names its cards: no --cards".into());
        }
        // Traced unless `--eager`, as on one card.
        a.train_trace = train_trace.unwrap_or(true);
    }
    if a.resident && (a.transformer || a.infer || !a.train_trace) {
        return Err(
            "--resident-data is for traced MNIST training (one card or --data-parallel): no \
             --model transformer, --infer or --eager"
                .into(),
        );
    }
    if a.ethernet && a.data_parallel.as_ref().map(Vec::len) != Some(2) {
        return Err("--ethernet joins the two cards --data-parallel names (e.g. 0,1)".into());
    }
    Ok(a)
}
