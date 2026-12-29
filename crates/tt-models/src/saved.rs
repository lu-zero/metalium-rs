//! Past sequences kept beside the one a cache holds, so that conversations taking turns each go on from
//! their own ([`Saved`]): on the card, and in the host's memory, which holds many more. Which are kept is
//! [`PrefixStore`]'s, one for each place; here are the tensors.
//!
//! After a prompt is read, the chunks of it not yet kept are copied out of the cache a page each, and the
//! running state at its last boundaries a mark each ([`crate::generate::FixedShapeCache::running`]). A
//! prompt that begins as a kept one is given those rows back and goes on there, as one after its own
//! last turn does ([`Kept`]): the same tokens at the same positions in the same chunks, so the same
//! bits. A reply's own tokens are read again as part of the next prompt.
//!
//! What a card gives up is still in the host's memory, where every prompt goes as it is read: its tiles
//! as they lie, by the card's DMA ([`burn_tt::rows_to_host`]), only the chunks not there yet. A prompt
//! goes on from whichever place reaches further, and being read puts it on the card again.

use std::sync::Arc;

use burn::tensor::DType;
use burn_tt::{SharedStateTraces, TileRows, TtDevice, TtTensor};

use crate::generate::{float_input, FixedShapeCache, GenerateError, Kept, Key, TracedBackend};
use crate::prefix_store::{Found, PrefixStore, Save};

/// How a state tensor of a row a position lies: `[heads, rows, cols]`, `chunk` of each head's rows a
/// chunk of positions.
struct Lies {
    i: usize,
    heads: usize,
    rows: usize,
    chunk: usize,
}

/// One cache's pages and marks: `[page][tensor]`, `[mark][tensor]`.
pub(crate) struct Pages {
    lies: Vec<Lies>,
    pages: Vec<Vec<TtTensor>>,
    marks: Vec<Vec<TtTensor>>,
}

/// What a page and a mark of a cache are made of: each tensor's shape and dtype.
pub(crate) struct PageShapes {
    lies: Vec<Lies>,
    page: Vec<([usize; 4], DType)>,
    mark: Vec<([usize; 4], DType)>,
}

impl PageShapes {
    /// `None` where a chunk of `chunk` positions is not whole tile rows of every tensor.
    pub(crate) fn of<B: TracedBackend, C: FixedShapeCache<B>>(
        cache: &C,
        chunk: usize,
    ) -> Option<Self> {
        let state = cache.state();
        let state: Vec<_> = state.iter().map(|t| (t.dims(), t.dtype())).collect();
        let (running, passing) = (cache.running(), cache.passing());
        Self::of_state(&state, &running, &passing, cache.max_len(), chunk)
    }

    /// [`Self::of`] a cache whose state tensors are `state`, those in `running` replaced or written
    /// round by every pass, those in `passing` nothing to keep, and the rest a row a position of
    /// `max_len`.
    pub(crate) fn of_state(
        state: &[([usize; 4], DType)],
        running: &[usize],
        passing: &[usize],
        max_len: usize,
        chunk: usize,
    ) -> Option<Self> {
        let (mut lies, mut page) = (Vec::new(), Vec::new());
        for (i, &([one, heads, rows, cols], dtype)) in state.iter().enumerate() {
            if running.contains(&i) || passing.contains(&i) {
                continue;
            }
            let a_chunk = rows * chunk / max_len;
            if one != 1 || rows * chunk % max_len != 0 || a_chunk == 0 || a_chunk % 32 != 0 {
                return None;
            }
            lies.push(Lies {
                i,
                heads,
                rows,
                chunk: a_chunk,
            });
            page.push(([1, heads, a_chunk, cols], dtype));
        }
        let mark = running.iter().map(|&i| state[i]).collect();
        Some(Self { lies, page, mark })
    }

    /// GDDR bytes of a page and of a mark, whole tiles.
    pub(crate) fn bytes(&self) -> [usize; 2] {
        [&self.page, &self.mark].map(|of| {
            of.iter()
                .map(|([a, b, r, c], dtype)| {
                    let rows = (a * b * r).next_multiple_of(32);
                    rows * c.next_multiple_of(32) * dtype.size()
                })
                .sum()
        })
    }

    /// `pages` pages and `marks` marks on `device`, there once this returns: a request does not wait for
    /// them, and a card without room for them says so now.
    pub(crate) fn make<B: TracedBackend>(
        self,
        [pages, marks]: [usize; 2],
        device: &TtDevice,
    ) -> Result<Pages, GenerateError> {
        // One of each shape is uploaded and the rest made from it on the card: nothing of them is held on
        // the host, where `zeros` leaves its values.
        let made = |of: &[([usize; 4], DType)], n: usize| {
            let mut all: Vec<Vec<TtTensor>> = (0..n).map(|_| Vec::new()).collect();
            for &(d, t) in of {
                let zeros = burn::tensor::Tensor::<B, 4>::zeros(d, (device, t));
                for one in &mut all {
                    one.push(float_input(&(zeros.clone() + zeros.clone())));
                }
            }
            all
        };
        let made = Pages {
            pages: made(&self.page, pages),
            marks: made(&self.mark, marks),
            lies: self.lies,
        };
        B::sync(device).map_err(|e| GenerateError::Refused(e.to_string()))?;
        Ok(made)
    }
}

impl Pages {
    fn copy(
        &self,
        set: &SharedStateTraces<Key>,
        chunk: usize,
        page: usize,
        out: bool,
    ) -> Result<(), GenerateError> {
        for (l, t) in self.lies.iter().zip(&self.pages[page]) {
            for h in 0..l.heads {
                let at = h * l.rows + chunk * l.chunk;
                set.copy_state_rows(l.i, at, t, h * l.chunk, l.chunk, out)?;
            }
        }
        Ok(())
    }
}

/// Pages and marks for a cache of each of `shapes` in `bytes` of its card's GDDR: a mark for every eight
/// pages, four at least. `None` where a cache has no pages, or there is room for fewer than `least`.
pub(crate) fn room(shapes: &[Option<PageShapes>], bytes: u64, least: usize) -> Option<[usize; 2]> {
    let each: Option<Vec<_>> = shapes.iter().map(|s| Some(s.as_ref()?.bytes())).collect();
    room_of(&each?, bytes, least)
}

fn room_of(each: &[[usize; 2]], bytes: u64, least: usize) -> Option<[usize; 2]> {
    let mut room = usize::MAX;
    for [page, mark] in each {
        let left = (bytes as usize).saturating_sub(4 * mark);
        room = room.min(left / (8 * page + mark).max(1));
    }
    let pages = 8 * room;
    (pages >= least.max(1)).then_some([pages, room.max(4)])
}

/// Past sequences in the host's memory: a page is each cache's tiles of its chunk, a mark each cache's
/// running state. Memory is taken as they come. It knows a cache by its tensors alone: its state, one a
/// cache, and what a mark is copied from or into.
pub(crate) struct Host {
    store: PrefixStore,
    lies: Vec<Vec<Lies>>,
    pages: Vec<Vec<Arc<Vec<u8>>>>,
    marks: Vec<Vec<Arc<Vec<u8>>>>,
}

impl Host {
    /// Room in `bytes` for sequences of caches of each of `shapes`, by chunks of `chunk` positions; `None`
    /// where that is fewer than `least` chunks. A chunk of `states` goes there and back at once, so that
    /// a card that cannot says so now.
    pub(crate) fn new(
        chunk: usize,
        shapes: Vec<PageShapes>,
        bytes: u64,
        least: usize,
        states: &[&[TtTensor]],
    ) -> Result<Option<Self>, GenerateError> {
        let each = shapes.iter().map(PageShapes::bytes);
        // A tile's slot is at most a 32nd more than its datums.
        let both = each.fold([0, 0], |a, b| [0, 1].map(|i| a[i] + b[i] * 33 / 32));
        let Some([pages, marks]) = room_of(&[both], bytes, least) else {
            return Ok(None);
        };
        let marks = match shapes.iter().all(|s| s.mark.is_empty()) {
            true => 0,
            false => marks,
        };
        let host = Self {
            store: PrefixStore::new(chunk, pages, marks),
            lies: shapes.into_iter().map(|s| s.lies).collect(),
            pages: vec![Vec::new(); pages],
            marks: vec![Vec::new(); marks],
        };
        for (c, state) in states.iter().enumerate() {
            let rows = [host.rows(c, state, 0)?];
            let there = burn_tt::rows_to_host(&rows)?;
            burn_tt::rows_from_host(&rows, there.into_iter().map(Arc::new).collect())?;
        }
        Ok(Some(host))
    }

    /// Chunks there is room for.
    pub(crate) fn pages(&self) -> usize {
        self.pages.len()
    }

    /// The furthest position `prompt` can go on from ([`PrefixStore::furthest`]).
    pub(crate) fn furthest(&self, prompt: &[i32], common: usize) -> usize {
        self.store.furthest(prompt, common)
    }

    /// Cache `c`'s rows of chunk `chunk`.
    fn rows(
        &self,
        c: usize,
        state: &[TtTensor],
        chunk: usize,
    ) -> Result<Vec<TileRows>, GenerateError> {
        let mut rows = Vec::new();
        for l in &self.lies[c] {
            for h in 0..l.heads {
                let at = h * l.rows + chunk * l.chunk;
                rows.push(TileRows::of(&state[l.i], at, l.chunk)?);
            }
        }
        Ok(rows)
    }

    /// Keep the whole chunks of `tokens`, which every cache of `states` holds, and the running state at
    /// each boundary of `at`: `mark(c, position)` is cache `c`'s there. A copy that fails leaves nothing
    /// kept and is said on stderr: the sequence itself is unharmed.
    pub(crate) fn save<'a>(
        &mut self,
        tokens: &[i32],
        at: &[usize],
        states: &[&[TtTensor]],
        mark: impl Fn(usize, usize) -> Result<Vec<&'a TtTensor>, GenerateError>,
    ) {
        let chunk = self.store.chunk();
        let save = self.store.save(&tokens[..tokens.len() / chunk * chunk], at);
        self.copied(&save, states, mark);
    }

    fn copied<'a>(
        &mut self,
        save: &Save,
        states: &[&[TtTensor]],
        mark: impl Fn(usize, usize) -> Result<Vec<&'a TtTensor>, GenerateError>,
    ) {
        if let Err(e) = self.copy_out(save, states, mark) {
            self.store.clear();
            eprintln!("earlier prompts are no longer kept in the host's memory: {e}");
        }
    }

    /// Copy the whole chunks of `tokens` not there yet, which every cache of `states` holds, of a sequence that
    /// is still being read ([`PrefixStore::begin`]): [`Self::save`] then has only the rest to copy. A copy that
    /// fails is as there.
    pub(crate) fn begin(&mut self, tokens: &[i32], states: &[&[TtTensor]]) {
        let chunk = self.store.chunk();
        let save = self.store.begin(&tokens[..tokens.len() / chunk * chunk]);
        self.copied(&save, states, |_, _| Ok(Vec::new()));
    }

    fn copy_out<'a>(
        &mut self,
        save: &Save,
        states: &[&[TtTensor]],
        mark: impl Fn(usize, usize) -> Result<Vec<&'a TtTensor>, GenerateError>,
    ) -> Result<(), GenerateError> {
        if save.pages.is_empty() && save.marks.is_empty() {
            return Ok(());
        }
        let mut asked = Vec::new();
        for (c, state) in states.iter().enumerate() {
            let mut groups = Vec::new();
            for &(chunk, _) in &save.pages {
                groups.push(self.rows(c, state, chunk)?);
            }
            for &(position, _) in &save.marks {
                groups.push(whole(mark(c, position)?)?);
            }
            asked.push(groups);
        }
        // Each card's at once.
        let came = at_once(asked, |groups| burn_tt::rows_to_host(&groups))?;
        let mut each: Vec<_> = came.into_iter().map(Vec::into_iter).collect();
        let mut next = || -> Vec<Arc<Vec<u8>>> {
            let of = each.iter_mut();
            of.map(|e| Arc::new(e.next().expect("as asked"))).collect()
        };
        for &(_, page) in &save.pages {
            self.pages[page] = next();
        }
        for &(_, mark) in &save.marks {
            self.marks[mark] = next();
        }
        Ok(())
    }

    /// Give the caches of `states`, which hold the first `live` tokens of `prompt` already, the rest of
    /// what is kept of its first `common`, and the running state there into each of `marks`: the position
    /// it goes on from, and whether `marks` were written. On an error nothing says what they hold.
    pub(crate) fn load(
        &mut self,
        prompt: &[i32],
        common: usize,
        live: usize,
        states: &[&[TtTensor]],
        marks: &[Vec<&TtTensor>],
    ) -> Result<(usize, bool), GenerateError> {
        let Some(Found { at, pages, mark }) = self.store.find(prompt, common) else {
            return Ok((0, false));
        };
        let mut asked = Vec::new();
        for (c, (state, into)) in states.iter().zip(marks).enumerate() {
            let (mut groups, mut from) = (Vec::new(), Vec::new());
            for (chunk, &page) in pages.iter().enumerate().skip(live / self.store.chunk()) {
                groups.push(self.rows(c, state, chunk)?);
                from.push(self.pages[page][c].clone());
            }
            if let Some(mark) = mark {
                groups.push(whole(into.iter().copied())?);
                from.push(self.marks[mark][c].clone());
            }
            asked.push((groups, from));
        }
        at_once(asked, |(groups, from)| {
            burn_tt::rows_from_host(&groups, from)
        })?;
        Ok((at, mark.is_some()))
    }
}

fn whole<'a>(of: impl IntoIterator<Item = &'a TtTensor>) -> Result<Vec<TileRows>, GenerateError> {
    let of = of.into_iter().map(TileRows::all);
    Ok(of.collect::<Result<_, _>>()?)
}

/// `f` of each of `jobs`, a thread each: a pipeline's two cards copy at the same time.
fn at_once<J: Send, R: Send>(
    jobs: Vec<J>,
    f: impl Fn(J) -> Result<R, burn_tt::TtError> + Sync,
) -> Result<Vec<R>, GenerateError> {
    let f = &f;
    std::thread::scope(|s| {
        let threads: Vec<_> = jobs.into_iter().map(|j| s.spawn(move || f(j))).collect();
        let done = threads.into_iter().map(|t| match t.join() {
            Ok(r) => Ok(r?),
            Err(p) => std::panic::resume_unwind(p),
        });
        done.collect()
    })
}

/// Past sequences of one cache, or of each of a pipeline's two: on their cards, in the host's memory,
/// both or neither.
#[derive(Default)]
pub(crate) struct Saved {
    card: Option<(PrefixStore, Vec<Pages>)>,
    host: Option<Host>,
}

/// A cache a store is of: its set and what it can be gone on from.
pub(crate) type Of<'a> = (&'a SharedStateTraces<Key>, &'a mut Kept);

impl Saved {
    pub(crate) fn keep_on_card(&mut self, chunk: usize, caches: Vec<Pages>) {
        let sizes = |p: &Pages| (p.pages.len(), p.marks.len());
        let (pages, marks) = sizes(&caches[0]);
        assert!(caches.iter().all(|c| sizes(c) == (pages, marks)));
        let marks = match caches.iter().all(|c| c.marks.iter().all(Vec::is_empty)) {
            true => 0,
            false => marks,
        };
        self.card = Some((PrefixStore::new(chunk, pages, marks), caches));
    }

    /// Keep what is read from here on in `bytes` of the host's memory too: the chunks there is room for,
    /// 0 and nothing kept where that is fewer than `least`. A chunk of `of` goes there and back at once,
    /// so that a card that cannot says so now.
    pub(crate) fn keep_on_host(
        &mut self,
        chunk: usize,
        shapes: Vec<Option<PageShapes>>,
        bytes: u64,
        least: usize,
        of: &[&SharedStateTraces<Key>],
    ) -> Result<usize, GenerateError> {
        self.host = None;
        let Some(shapes) = shapes.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(0);
        };
        let states: Vec<_> = of.iter().map(|set| set.state()).collect();
        self.host = Host::new(chunk, shapes, bytes, least, &states)?;
        Ok(self.host.as_ref().map_or(0, Host::pages))
    }

    /// Nothing more on the card, whose room is free again.
    pub(crate) fn leave_card(&mut self) {
        self.card = None;
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.card.is_none() && self.host.is_none()
    }

    /// The furthest position `prompt` can go on from on the card, and from the host's memory
    /// ([`PrefixStore::furthest`]).
    fn reach(&self, prompt: &[i32], common: usize) -> [usize; 2] {
        let card = self.card.as_ref().map(|c| &c.0);
        [card, self.host.as_ref().map(|h| &h.store)]
            .map(|s| s.map_or(0, |s| s.furthest(prompt, common)))
    }

    pub(crate) fn furthest(&self, prompt: &[i32], common: usize) -> usize {
        self.reach(prompt, common).into_iter().max().unwrap_or(0)
    }

    /// Keep the sequence `whole`, which `of` hold, as far as its last boundary that can be gone on from.
    /// A copy that fails leaves that store empty and is said on stderr: the sequence itself is unharmed.
    pub(crate) fn save(&mut self, tokens: &[i32], of: &mut [Of<'_>]) {
        // The boundaries every cache has the running state of.
        let mut at = of[0].1.boundaries();
        at.retain(|&p| p <= tokens.len() && of.iter().all(|(_, k)| k.boundaries().contains(&p)));
        if let Some((store, caches)) = &mut self.card {
            let whole = tokens.len() / store.chunk() * store.chunk();
            let save = store.save(&tokens[..whole], &at);
            if let Err(e) = copy_out(caches, &save, of) {
                store.clear();
                eprintln!("earlier prompts are no longer kept on the card: {e}");
            }
        }
        if let Some(host) = &mut self.host {
            let states: Vec<_> = of.iter().map(|(set, _)| set.state()).collect();
            host.save(tokens, &at, &states, |c, position| {
                Ok(of[c].1.kept_at(position)?.iter().collect())
            });
        }
    }

    /// Give `of` back what is kept of `prompt`, its first `live` tokens theirs already: they can go on
    /// from the position returned. On an error nothing says what they hold.
    pub(crate) fn load(
        &mut self,
        prompt: &[i32],
        common: usize,
        live: usize,
        of: &mut [Of<'_>],
    ) -> Result<usize, GenerateError> {
        let [card, host] = self.reach(prompt, common);
        if host > card {
            let from = self.host.as_mut().expect("it reaches further");
            let (mut states, mut marks) = (Vec::new(), Vec::new());
            for (set, kept) in of.iter_mut() {
                states.push(set.state());
                marks.push(kept.give_way().to_vec());
            }
            let marks: Vec<Vec<_>> = marks.iter().map(|m| m.iter().collect()).collect();
            let (at, marked) = from.load(prompt, common, live, &states, &marks)?;
            if marked {
                of.iter_mut().for_each(|(_, kept)| kept.given(at));
            }
            return Ok(at);
        }
        let Some((store, caches)) = &mut self.card else {
            return Ok(0);
        };
        let Some(Found { at, pages, mark }) = store.find(prompt, common) else {
            return Ok(0);
        };
        for (cache, (set, kept)) in caches.iter().zip(of) {
            for (chunk, &page) in pages.iter().enumerate().skip(live / store.chunk()) {
                cache.copy(set, chunk, page, false)?;
            }
            if let Some(mark) = mark {
                kept.take(at, &cache.marks[mark])?;
            }
        }
        Ok(at)
    }
}

fn copy_out(caches: &[Pages], save: &Save, of: &mut [Of<'_>]) -> Result<(), GenerateError> {
    for (cache, (set, kept)) in caches.iter().zip(of) {
        for &(chunk, page) in &save.pages {
            cache.copy(set, chunk, page, true)?;
        }
        for &(position, mark) in &save.marks {
            kept.give(position, &cache.marks[mark])?;
        }
    }
    Ok(())
}
