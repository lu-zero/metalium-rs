//! A model's traces kept for the next process: a build that is the same as the last one is put back from
//! disk, not made again (`docs/guide/traced-execution.md`, "Trace snapshots").
//!
//! A build marks where it begins ([`Point::here`]: the weights are on the card, and nothing of the build
//! is). [`Point::restore`] gives back the tensors and traces the last build saved there, where this process
//! is as that one was: the same program, knobs, model files and state on the card
//! (`tt_kernels::trace_snapshot`, `Session::put_snapshot`). Otherwise the caller builds as it would have, and
//! [`Point::save`] keeps what it built, in the last one's place. Off unless `TT_TRACE_SNAPSHOTS=1`.
//!
//! What a restored build is not: the model's own tensors that the build's warm-ups made on the card (a
//! constant uploaded at its first use) are there, since the traces read them, but the model does not know
//! of them, and uploads its own again if it runs such an op outside a trace.
//!
//! A pair whose traces exchange ([`PairTrace`]) is one build on both cards, in one file: both halves are put
//! back or neither is.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use burn_backend::{BoolStore, DType, Shape, TensorMetadata};
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::trace_snapshot::{self, SnapshotFile, Stored};

use crate::mesh_pair::{on_pair, PairPart, PairTrace};
use crate::server::{self, BufferId, OutputKind};
use crate::storage::StorageFormat;
use crate::tensor::{Buffer, DramRef, TtTensor};
use crate::{Numerics, TracedInference, TtDevice, TtError};

/// What a model's snapshots are of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// The model and how it was set up, the same in every process: one snapshot is kept for each.
    pub model: String,
    /// What it was loaded from: a snapshot made of other files' weights is not used, since the build
    /// packs and derives tensors from them ([`files`]).
    pub files: String,
}

/// Each of `paths` with its size and the time it was last written: what tells a model's files changed,
/// without reading them. An error where one is not there.
pub fn files(paths: &[std::path::PathBuf]) -> std::io::Result<String> {
    let mut out = String::new();
    for p in paths {
        let (path, meta) = (p.canonicalize()?, std::fs::metadata(p)?);
        let at = meta.modified()?;
        let at = at.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        out += &format!("{} {} {}\n", path.display(), meta.len(), at.as_nanos());
    }
    Ok(out)
}

/// Where a build begins on a device, or on the two of a pair whose traces exchange.
#[derive(Debug)]
pub struct Point {
    devices: Vec<TtDevice>,
    file: SnapshotFile,
    key: String,
    /// The engine's state here (`Engine::snapshot_state`).
    start: Vec<u8>,
}

/// What a build made, put back.
pub struct Restored {
    /// The tensors [`Point::save`] was given, in order.
    pub tensors: Vec<TtTensor>,
    /// The traces, by the names it was given.
    pub traces: HashMap<String, TracedInference>,
    /// Those of both cards.
    pub pairs: HashMap<String, PairTrace>,
}

/// A trace to keep.
#[derive(Clone, Copy)]
pub enum Trace<'a> {
    One(&'a TracedInference),
    Pair(&'a PairTrace),
}

impl<'a> From<&'a TracedInference> for Trace<'a> {
    fn from(t: &'a TracedInference) -> Self {
        Trace::One(t)
    }
}

impl<'a> From<&'a PairTrace> for Trace<'a> {
    fn from(t: &'a PairTrace) -> Self {
        Trace::Pair(t)
    }
}

/// Both cards, where `devices` is two.
fn pair_of(devices: &[TtDevice]) -> Option<[TtDevice; 2]> {
    devices.try_into().ok()
}

/// The snapshots being written.
static WRITING: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

/// Wait for every snapshot being written: before a process that saved one exits, or it is lost.
pub fn wait() {
    loop {
        let next = WRITING.lock().unwrap_or_else(|p| p.into_inner()).pop();
        match next {
            Some(t) => drop(t.join()),
            None => return,
        }
    }
}

/// How many builds this process has put back ([`Point::restore`]).
static RESTORED: AtomicUsize = AtomicUsize::new(0);

/// How many builds this process has put back from a snapshot in place of making them.
pub fn restored() -> usize {
    RESTORED.load(Ordering::Relaxed)
}

/// Whether snapshots are made and used (`TT_TRACE_SNAPSHOTS`).
pub fn enabled() -> bool {
    trace_snapshot::enabled()
}

impl Point {
    /// Where the build called `build` of the model `of` begins on `devices`, one card or a pair: `None` where
    /// snapshots are off or these devices can hold none, which is said.
    pub fn here(devices: &[TtDevice], of: &Identity, build: &str) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let (program, numerics) = (
            trace_snapshot::program(),
            crate::numerics(*devices.first()?).ok()?,
        );
        let name = format!("{program} {devices:?} {numerics:?} {} {build}", of.model);
        let file = SnapshotFile::of(&name)?;
        let key = format!("{}\n{name}\n{}", trace_snapshot::key()?, of.files);
        let start = || -> Result<Vec<u8>, TtError> {
            for &d in devices {
                server::try_run(d, |_, ids| ids.healthy())??;
            }
            match (pair_of(devices), devices) {
                (Some(pair), _) => on_pair(pair, |p| p.snapshot_state()),
                (None, &[d]) => server::try_run(d, |e, _| e.snapshot_state())?,
                _ => Err(TtError::Device(format!("a build on {devices:?}"))),
            }
        };
        match start() {
            Ok(start) => Some(Self {
                devices: devices.to_vec(),
                file,
                key,
                start,
            }),
            Err(e) => {
                eprintln!("burn-tt: no trace snapshot on {}: {e}", on(devices));
                None
            }
        }
    }

    /// The file it is kept in.
    pub fn path(&self) -> &std::path::Path {
        self.file.path()
    }

    /// What the last build saved, put back on the card: its traces those of one of the sets of names
    /// `sets`, no more and no fewer. `None` where there is none for this process as it is, which is said:
    /// build then.
    pub fn restore(&self, sets: &[Vec<String>]) -> Option<Restored> {
        let began = std::time::Instant::now();
        let read = self.file.read(&self.key).and_then(|kept| {
            let Some(kept) = kept else { return Ok(None) };
            let took = began.elapsed();
            let bytes = kept.contents.len();
            let restored = self.put(kept, sets)?;
            Ok(Some((restored, bytes, took)))
        });
        match read {
            Ok(Some((restored, bytes, read))) => {
                eprintln!(
                    "burn-tt: {} traces put back on {} from {}: {:.2} GB, read in {:.1} s, on the card \
                     {:.1} s later",
                    restored.traces.len() + restored.pairs.len(),
                    on(&self.devices),
                    self.path().display(),
                    bytes as f64 / 1e9,
                    read.as_secs_f64(),
                    (began.elapsed() - read).as_secs_f64(),
                );
                RESTORED.fetch_add(1, Ordering::Relaxed);
                Some(restored)
            }
            Ok(None) => None,
            Err(why) => {
                eprintln!(
                    "burn-tt: the trace snapshot {} is not used on {}: {why}",
                    self.path().display(),
                    on(&self.devices)
                );
                None
            }
        }
    }

    fn put(&self, kept: Stored, sets: &[Vec<String>]) -> Result<Restored, String> {
        let whole = || "it is not one whole snapshot".to_string();
        let Stored { head, contents } = kept;
        let mut r = Reader(&head);
        let start = r.bytes().ok_or_else(whole)?;
        if start != self.start {
            let same = start.iter().zip(&self.start).take_while(|(a, b)| a == b);
            return Err(format!(
                "what is on the card is not what was there when it was made: the first {} bytes of its \
                 {}-byte state are alike, of {} here",
                same.count(),
                start.len(),
                self.start.len()
            ));
        }
        let mut cards = Vec::new();
        for _ in &self.devices {
            cards.push(CardPart::read(&mut r).ok_or_else(whole)?);
        }
        let pair_traces = r.bytes().ok_or_else(whole)?.to_vec();
        let tensors = r.all(Kept::read).ok_or_else(whole)?;
        let traces = r.all(KeptTrace::read).filter(|_| r.0.is_empty());
        let traces = traces.ok_or_else(whole)?;
        if cards.iter().map(|c| c.bytes).sum::<usize>() != contents.len() {
            return Err(whole());
        }
        let mut names: Vec<&String> = traces.iter().map(|t| &t.name).collect();
        names.sort_unstable();
        let wanted = |set: &Vec<String>| {
            let mut set: Vec<&String> = set.iter().collect();
            set.sort_unstable();
            set == names
        };
        if !sets.iter().any(wanted) {
            return Err(format!("it has the traces {names:?}, for one of {sets:?}"));
        }
        // Every buffer named here before the engine has it: a drop then frees it there.
        let mut bound = Vec::with_capacity(cards.len());
        let mut buffers = HashMap::new();
        let mut every = Vec::new();
        for (c, (card, &device)) in cards.iter().zip(&self.devices).enumerate() {
            let mut ids = Vec::with_capacity(card.made.len());
            for &(engine, dims, storage) in &card.made {
                let id = server::name_buffer(dims);
                ids.push((id, engine));
                let buffer = Arc::new(Buffer {
                    id,
                    device,
                    rows: dims[0],
                    cols: dims[1],
                    parent: None,
                    storage: *STORAGE.get(storage).ok_or_else(whole)?,
                    plain: Default::default(),
                });
                buffers.insert((c, engine), buffer.clone());
                every.push(buffer);
            }
            bound.push(ids);
        }
        let of_traces = traces.iter().flat_map(|t| &t.parts);
        let of_traces = of_traces.flat_map(|(i, o)| i.iter().chain(o.iter().map(|o| &o.1)));
        if (tensors.iter().chain(of_traces)).any(|t| !buffers.contains_key(&(t.card, t.engine))) {
            return Err(whole());
        }
        let restored = || -> Result<Restored, TtError> {
            let start = self.start.clone();
            match pair_of(&self.devices) {
                Some(pair) => on_pair(pair, move |p| {
                    let (first, second) = contents.split_at(cards[0].bytes);
                    let state = [&cards[0].state[..], &cards[1].state[..]];
                    p.put_snapshot(&start, state, &pair_traces, [first, second])
                }),
                None => server::try_run(self.devices[0], move |e, ids| {
                    ids.healthy()?;
                    e.put_snapshot(&start, &cards[0].state, &contents)
                })?,
            }?;
            for (&device, bound) in self.devices.iter().zip(bound) {
                server::try_run(device, move |_, ids| {
                    bound.iter().for_each(|&(id, engine)| ids.bind(id, engine))
                })?;
            }
            let every = Arc::new(every);
            let tensor = |k: Kept| k.tensor(&buffers, &self.devices);
            let mut restored = Restored {
                tensors: tensors.into_iter().map(tensor).collect(),
                traces: HashMap::new(),
                pairs: HashMap::new(),
            };
            for t in traces {
                let parts = t.parts.into_iter().map(|(inputs, outputs)| {
                    let outputs = outputs.into_iter().map(|(kind, k)| (kind, tensor(k)));
                    (inputs.into_iter().map(tensor).collect(), outputs.collect())
                });
                let mut parts: Vec<PairPart<TtTensor>> = parts.collect();
                let (id, every) = (t.id, every.clone());
                match pair_of(&self.devices) {
                    Some(pair) => {
                        let parts = parts.try_into().expect("read as one a card");
                        let trace = PairTrace::from_parts(pair, id, parts, every)?;
                        restored.pairs.insert(t.name, trace);
                    }
                    None => {
                        let (inputs, outputs) = parts.remove(0);
                        let device = self.devices[0];
                        let trace = TracedInference::from_parts(
                            device, id, t.numerics, inputs, outputs, every,
                        );
                        let trace = trace.expect("every tensor has its buffer");
                        restored.traces.insert(t.name, trace);
                    }
                }
            }
            Ok(restored)
        };
        restored().map_err(|e| e.to_string())
    }

    /// Keep the build that began here, `traces` by name and the `tensors` its caller holds, in place of the
    /// last one's. The card's part is read now; the file is written beside whatever comes next ([`wait`]). A
    /// build no snapshot can hold is said, and costs its caller nothing else.
    pub fn save(self, tensors: &[TtTensor], traces: &[(String, Trace<'_>)]) {
        let (device, path) = (on(&self.devices), self.path().display().to_string());
        let began = std::time::Instant::now();
        let stored = match self.take(tensors, traces) {
            Ok(stored) => stored,
            Err(why) => {
                eprintln!("burn-tt: no trace snapshot kept of the build on {device}: {why}");
                return;
            }
        };
        eprintln!(
            "burn-tt: {} traces on {device} to keep in {path}: {:.2} GB, off the card in {:.1} s",
            traces.len(),
            stored.contents.len() as f64 / 1e9,
            began.elapsed().as_secs_f64()
        );
        let write = move || {
            if let Err(e) = self.file.write(&self.key, &stored) {
                eprintln!("burn-tt: the trace snapshot {path} was not written: {e}");
            }
        };
        let thread = std::thread::Builder::new().name("trace snapshot".into());
        if let Ok(t) = thread.spawn(write) {
            WRITING.lock().unwrap_or_else(|p| p.into_inner()).push(t);
        }
    }

    fn take(&self, tensors: &[TtTensor], traces: &[(String, Trace<'_>)]) -> Result<Stored, String> {
        let named = |t: &TtTensor| Named::of(t, &self.devices);
        let mut kept = Vec::new();
        for t in tensors {
            kept.push(named(t)?);
        }
        let mut of_traces = Vec::new();
        for (name, trace) in traces {
            let (id, numerics, parts) = match (trace, self.devices.len()) {
                (Trace::One(t), 1) => {
                    let (inputs, outputs) = t.parts();
                    let parts = vec![(inputs.iter().collect::<Vec<_>>(), outputs)];
                    (t.id(), t.numerics(), parts)
                }
                (Trace::Pair(t), 2) => (t.id(), Numerics::Reference, t.parts().into()),
                _ => return Err(format!("the trace {name} is not of these cards")),
            };
            let mut named_parts: Vec<PairPart<Named>> = Vec::new();
            for (inputs, outputs) in parts {
                let inputs = inputs.into_iter().map(named).collect::<Result<_, _>>()?;
                let outputs = outputs.into_iter().map(|(k, t)| Ok((k, named(t)?)));
                named_parts.push((inputs, outputs.collect::<Result<_, String>>()?));
            }
            of_traces.push((name, id, numerics, named_parts));
        }

        let every = || {
            let parts = of_traces.iter().flat_map(|t| &t.3);
            let of = parts.flat_map(|(i, o)| i.iter().chain(o.iter().map(|o| &o.1)));
            kept.iter().chain(of)
        };
        // Each caller's number as its engine's.
        let mut engine: HashMap<(usize, BufferId), BufferId> = HashMap::new();
        for (c, &device) in self.devices.iter().enumerate() {
            let ids: Vec<BufferId> = every().filter(|t| t.kept.card == c).map(|t| t.id).collect();
            let of = server::try_run(device, move |_, names| {
                names.healthy()?;
                (ids.iter().map(|&id| Ok((id, names.get(id)?))))
                    .collect::<Result<Vec<_>, TtError>>()
            });
            let of = of.and_then(|of| of).map_err(|e| e.to_string())?;
            engine.extend(of.into_iter().map(|(id, n)| ((c, id), n)));
        }
        let start = self.start.clone();
        let taken = match pair_of(&self.devices) {
            Some(pair) => on_pair(pair, move |p| p.take_snapshot(&start))
                .map(|t| (Vec::from(t.cards), t.traces)),
            None => server::try_run(self.devices[0], move |e, _| e.take_snapshot(&start))
                .and_then(|t| Ok((vec![t?], Vec::new()))),
        };
        let (cards, pair_traces) = taken.map_err(|e| e.to_string())?;

        // The storage each buffer's handle has.
        let mut storage: HashMap<(usize, BufferId), usize> = HashMap::new();
        for t in every() {
            let (c, n) = (t.kept.card, engine[&(t.kept.card, t.id)]);
            if !cards[c].made.iter().any(|m| m.0 == n) {
                return Err(
                    "a tensor made before the build is among what it is asked to keep".into(),
                );
            }
            storage.insert((c, n), t.storage);
        }
        let mut w = Writer::default();
        w.bytes(&self.start);
        let plain = STORAGE.iter().position(|&s| s == StorageFormat::F32);
        for (c, card) in cards.iter().enumerate() {
            w.bytes(&card.state);
            w.all(&card.made, |w, (id, dims)| {
                w.u64(*id);
                dims.iter().for_each(|&n| w.len(n));
                w.len(
                    storage
                        .get(&(c, *id))
                        .copied()
                        .or(plain)
                        .expect("F32 is listed"),
                );
            });
            w.len(card.contents.len());
        }
        w.bytes(&pair_traces);
        let put = |w: &mut Writer, t: &Named| t.kept.write(engine[&(t.kept.card, t.id)], w);
        w.all(&kept, put);
        w.all(&of_traces, |w, (name, id, numerics, parts)| {
            w.text(name);
            w.u64(*id);
            w.flag(*numerics == Numerics::Performance);
            w.all(parts, |w, (inputs, outputs)| {
                w.all(inputs, put);
                w.all(outputs, |w, (kind, t)| {
                    w.flag(*kind == OutputKind::Bits);
                    put(w, t);
                });
            });
        });
        let mut contents = Vec::new();
        for card in cards {
            match contents.is_empty() {
                true => contents = card.contents,
                false => contents.extend_from_slice(&card.contents),
            }
        }
        Ok(Stored {
            head: w.0,
            contents,
        })
    }
}

/// `devices`, as a line says them.
fn on(devices: &[TtDevice]) -> String {
    let names: Vec<String> = devices.iter().map(|d| d.to_string()).collect();
    names.join(" and ")
}

/// A card's part of a snapshot's head: its engine's state, the buffers made there (the engine's number, the
/// dimensions, the storage's place in [`STORAGE`]), and how many bytes of the contents are its own.
struct CardPart {
    state: Vec<u8>,
    made: Vec<(BufferId, [usize; 2], usize)>,
    bytes: usize,
}

impl CardPart {
    fn read(r: &mut Reader) -> Option<Self> {
        Some(CardPart {
            state: r.bytes()?.to_vec(),
            made: r.all(|r| Some((r.u64()?, [r.size()?, r.size()?], r.size()?)))?,
            bytes: r.size()?,
        })
    }
}

/// The formats and dtypes a kept tensor may have, as a snapshot numbers them.
const STORAGE: [StorageFormat; 5] = [
    StorageFormat::F32,
    StorageFormat::Bf16,
    StorageFormat::Bfp8,
    StorageFormat::Bfp4,
    StorageFormat::Bfp2,
];
const DTYPES: [DType; 7] = [
    DType::F32,
    DType::BF16,
    DType::F16,
    DType::I32,
    DType::Bool(BoolStore::Native),
    DType::Bool(BoolStore::U8),
    DType::Bool(BoolStore::U32),
];

/// A tensor's handle, on the engine's buffer `engine`.
#[derive(Clone, Debug)]
struct Kept {
    /// Which of the build's cards it is on.
    card: usize,
    engine: BufferId,
    transposed: bool,
    /// Its contents change after it is made (`server::written_in_place`).
    written: bool,
    dtype: DType,
    shape: Vec<usize>,
}

/// [`Kept`] while the engine's number of it is not known: by the caller's.
struct Named {
    id: BufferId,
    storage: usize,
    kept: Kept,
}

impl Named {
    fn of(t: &TtTensor, devices: &[TtDevice]) -> Result<Self, String> {
        let shape = t.shape().to_vec();
        let card = devices.iter().position(|&d| d == t.device);
        let card = card.ok_or("a tensor to keep is on another device")?;
        let d = t.dram().ok_or("a tensor to keep is not on the card")?;
        if d.buffer.parent.is_some() {
            return Err(format!("the tensor {shape:?} to keep is a view of another"));
        }
        let storage = STORAGE.iter().position(|&s| s == d.buffer.storage);
        if !DTYPES.contains(&t.dtype()) {
            return Err(format!("a tensor of {:?} to keep", t.dtype()));
        }
        Ok(Named {
            id: d.buffer.id,
            storage: storage.expect("every format is listed"),
            kept: Kept {
                card,
                engine: 0,
                transposed: d.transposed,
                written: server::is_written_in_place(d.buffer.id),
                dtype: t.dtype(),
                shape,
            },
        })
    }
}

impl Kept {
    fn write(&self, engine: BufferId, w: &mut Writer) {
        w.len(self.card);
        w.u64(engine);
        w.flag(self.transposed);
        w.flag(self.written);
        let dtype = DTYPES.iter().position(|&d| d == self.dtype);
        w.len(dtype.expect("checked in `Named::of`"));
        w.all(&self.shape, |w, &n| w.len(n));
    }

    fn read(r: &mut Reader) -> Option<Self> {
        Some(Kept {
            card: r.size()?,
            engine: r.u64()?,
            transposed: r.flag()?,
            written: r.flag()?,
            dtype: *DTYPES.get(r.size()?)?,
            shape: r.all(Reader::size)?,
        })
    }

    fn tensor(
        self,
        buffers: &HashMap<(usize, BufferId), Arc<Buffer>>,
        devices: &[TtDevice],
    ) -> TtTensor {
        let device = devices[self.card];
        let buffer = buffers[&(self.card, self.engine)].clone();
        if self.written {
            server::written_in_place(buffer.id);
        }
        let generation = 0;
        let dram = DramRef::of(buffer, self.transposed, generation);
        TtTensor::on_device(dram, Shape::from(self.shape), self.dtype, device)
    }
}

struct KeptTrace {
    name: String,
    id: u64,
    numerics: Numerics,
    /// A card's inputs and outputs each.
    parts: Vec<PairPart<Kept>>,
}

impl KeptTrace {
    fn read(r: &mut Reader) -> Option<Self> {
        Some(KeptTrace {
            name: r.text()?.into(),
            id: r.u64()?,
            numerics: match r.flag()? {
                true => Numerics::Performance,
                false => Numerics::Reference,
            },
            parts: r.all(|r| {
                let inputs = r.all(Kept::read)?;
                let outputs = r.all(|r| {
                    let kind = match r.flag()? {
                        true => OutputKind::Bits,
                        false => OutputKind::F32,
                    };
                    Some((kind, Kept::read(r)?))
                })?;
                Some((inputs, outputs))
            })?,
        })
    }
}
