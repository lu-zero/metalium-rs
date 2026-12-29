//! Which prefixes of past sequences a store of pages holds, and which it gives up first
//! ([`PrefixStore`]): the bookkeeping alone, with no tensor in it.
//!
//! A sequence is kept by whole chunks of `chunk` tokens. Each chunk takes a **page**, which holds what
//! its positions left in every state tensor of a row a position (keys and values). Sequences that
//! begin alike share the pages of the chunks they share, so the chunks kept form trees, a chunk under
//! the chunk before it. A model with state that every token replaces (a recurrence's,
//! `FixedShapeCache::running`) can go on only from a boundary where that was kept as well: a **mark**.
//! A model without any goes on from any chunk's end.
//!
//! Room is made from the chunk unused longest that no other is under, and the mark unused longest; a
//! chunk that no mark can be reached through is of no use and goes with it, but for those of a sequence
//! still being read ([`PrefixStore::begin`]). So a long sequence is given up from its end, and what several
//! sequences share goes last.

/// A chunk kept: `tokens` after those of the chunks above it.
struct Node {
    parent: Option<usize>,
    tokens: Box<[i32]>,
    page: usize,
    mark: Option<usize>,
    children: usize,
    used: u64,
    /// When the mark was last read or written.
    marked: u64,
}

/// Where a prompt can go on from: position `at`, of the chunks in `pages` in their order, and the
/// running state in `mark` (none for a model that has none).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub at: usize,
    pub pages: Vec<usize>,
    pub mark: Option<usize>,
}

/// What to copy so that the store holds a sequence: chunk `c`'s positions into page `p` for each
/// `(c, p)` of `pages`, and the running state at `position` into mark `m` for each `(position, m)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Save {
    pub pages: Vec<(usize, usize)>,
    pub marks: Vec<(usize, usize)>,
}

pub struct PrefixStore {
    chunk: usize,
    /// Marks there are, none for a model without running state.
    marks: usize,
    nodes: Vec<Option<Node>>,
    free_pages: Vec<usize>,
    free_marks: Vec<usize>,
    clock: u64,
}

impl PrefixStore {
    /// Chunks of `chunk` tokens in `pages` pages, with `marks` copies of the running state; 0 marks
    /// for a model that has none.
    pub fn new(chunk: usize, pages: usize, marks: usize) -> Self {
        assert!(chunk > 0, "chunks of no tokens");
        Self {
            chunk,
            marks,
            nodes: Vec::new(),
            free_pages: (0..pages).rev().collect(),
            free_marks: (0..marks).rev().collect(),
            clock: 0,
        }
    }

    /// Tokens a chunk.
    pub fn chunk(&self) -> usize {
        self.chunk
    }

    fn node(&self, i: usize) -> &Node {
        self.nodes[i].as_ref().expect("a chunk kept")
    }

    fn node_mut(&mut self, i: usize) -> &mut Node {
        self.nodes[i].as_mut().expect("a chunk kept")
    }

    fn child(&self, parent: Option<usize>, tokens: &[i32]) -> Option<usize> {
        self.nodes.iter().position(|n| {
            n.as_ref()
                .is_some_and(|n| n.parent == parent && *n.tokens == *tokens)
        })
    }

    /// The chunks kept that `tokens` begins with, in their order.
    fn path(&self, tokens: &[i32]) -> Vec<usize> {
        let mut path: Vec<usize> = Vec::new();
        for chunk in tokens.chunks_exact(self.chunk) {
            match self.child(path.last().copied(), chunk) {
                Some(i) => path.push(i),
                None => break,
            }
        }
        path
    }

    fn resumable(&self, path: &[usize]) -> usize {
        match self.marks {
            0 => path.len(),
            _ => path
                .iter()
                .rposition(|&i| self.node(i).mark.is_some())
                .map_or(0, |i| i + 1),
        }
    }

    /// The furthest position a prompt can go on from, its first `common` tokens at most: 0 for none.
    pub fn furthest(&self, prompt: &[i32], common: usize) -> usize {
        self.resumable(&self.path(&prompt[..common.min(prompt.len())])) * self.chunk
    }

    /// Where `prompt` goes on from within its first `common` tokens, now the most recently used.
    pub fn find(&mut self, prompt: &[i32], common: usize) -> Option<Found> {
        let mut path = self.path(&prompt[..common.min(prompt.len())]);
        path.truncate(self.resumable(&path));
        let &last = path.last()?;
        self.touch(&path);
        let clock = self.clock;
        self.node_mut(last).marked = clock;
        Some(Found {
            at: path.len() * self.chunk,
            pages: path.iter().map(|&i| self.node(i).page).collect(),
            mark: self.node(last).mark,
        })
    }

    fn touch(&mut self, path: &[usize]) {
        self.clock += 1;
        for &i in path {
            self.nodes[i].as_mut().expect("a chunk kept").used = self.clock;
        }
    }

    /// Hold `tokens`, whole chunks, and the running state at each of `at`, boundaries in them: what is
    /// to be copied. Nothing where there is not room for all of it, as when the sequence is longer than
    /// the store; a store with marks holds nothing past the last of `at`. The caller copies at once,
    /// or calls [`Self::clear`]: what this gives up is overwritten.
    pub fn save(&mut self, tokens: &[i32], at: &[usize]) -> Save {
        let last = match self.marks {
            0 => tokens.len(),
            _ => at.iter().copied().max().unwrap_or(0),
        };
        assert!(
            last <= tokens.len() && at.iter().chain([&last]).all(|a| a % self.chunk == 0),
            "{} tokens with the state at {at:?}, in chunks of {}",
            tokens.len(),
            self.chunk
        );
        let Some((path, mut save)) = self.hold(&tokens[..last]) else {
            return Save::default();
        };
        if self.marks > 0 {
            // The last first: with one mark it is the one kept.
            let mut at = at.to_vec();
            at.sort_unstable_by(|a, b| b.cmp(a));
            at.dedup();
            let mut held: Vec<usize> = Vec::new();
            for position in at.into_iter().filter(|&p| p > 0) {
                let i = path[position / self.chunk - 1];
                if self.node(i).mark.is_none() {
                    let Some(m) = self.mark(&path, &held) else {
                        break;
                    };
                    self.node_mut(i).mark = Some(m);
                    save.marks.push((position, m));
                }
                let clock = self.clock;
                self.node_mut(i).marked = clock;
                held.push(i);
            }
            // Chunks given up with a mark of theirs may have been this sequence's own.
            debug_assert!(path.iter().all(|&i| self.nodes[i].is_some()));
        }
        save
    }

    /// Hold `tokens`, the whole chunks read so far of a sequence that is not at its end: what is to be copied,
    /// as [`Self::save`] says. In a store with marks nothing can go on from them before that is called with
    /// more of the sequence, which then copies only the rest.
    pub fn begin(&mut self, tokens: &[i32]) -> Save {
        assert!(tokens.len() % self.chunk == 0, "whole chunks");
        self.hold(tokens)
            .map_or_else(Save::default, |(_, save)| save)
    }

    /// The chunks of `tokens`, now the most recently used, and what to copy of those there were not, no
    /// marks: `None` where there is not room for all.
    fn hold(&mut self, tokens: &[i32]) -> Option<(Vec<usize>, Save)> {
        let mut save = Save::default();
        let chunks = tokens.len() / self.chunk;
        let mut path = self.path(tokens);
        self.touch(&path);
        let room = self.free_pages.len() + self.nodes.iter().flatten().count() - path.len();
        if chunks - path.len() > room {
            return None;
        }
        for c in path.len()..chunks {
            let page = self.page(&path).expect("counted above");
            let parent = path.last().copied();
            if let Some(p) = parent {
                self.node_mut(p).children += 1;
            }
            let node = Node {
                parent,
                tokens: tokens[c * self.chunk..][..self.chunk].into(),
                page,
                mark: None,
                children: 0,
                used: self.clock,
                marked: 0,
            };
            let i = match self.nodes.iter().position(Option::is_none) {
                Some(i) => i,
                None => {
                    self.nodes.push(None);
                    self.nodes.len() - 1
                }
            };
            self.nodes[i] = Some(node);
            path.push(i);
            save.pages.push((c, page));
        }
        Some((path, save))
    }

    /// A free page, or that of the chunk unused longest with none under it, not of `path`.
    fn page(&mut self, path: &[usize]) -> Option<usize> {
        if self.free_pages.is_empty() {
            let ends = self.nodes.iter().enumerate().filter_map(|(i, n)| {
                let n = n.as_ref()?;
                (n.children == 0 && !path.contains(&i)).then_some((n.used, i))
            });
            let (_, i) = ends.min()?;
            self.drop_chunk(i, path);
        }
        self.free_pages.pop()
    }

    /// A free mark, or the one unused longest, not of the chunks `held`; the chunks only it could be
    /// reached through go with it, but for those of `path`.
    fn mark(&mut self, path: &[usize], held: &[usize]) -> Option<usize> {
        if self.free_marks.is_empty() {
            let marks = self.nodes.iter().enumerate().filter_map(|(i, n)| {
                let n = n.as_ref()?;
                (n.mark.is_some() && !held.contains(&i)).then_some((n.marked, i))
            });
            let (_, i) = marks.min()?;
            let freed = self.node_mut(i).mark.take();
            self.free_marks.extend(freed);
            if self.node(i).children == 0 && !path.contains(&i) {
                self.drop_chunk(i, path);
            }
        }
        self.free_marks.pop()
    }

    /// Give up chunk `i`, which has none under it, and those above it that are then of no use.
    fn drop_chunk(&mut self, i: usize, path: &[usize]) {
        let mut next = Some(i);
        while let Some(i) = next {
            let n = self.nodes[i].take().expect("a chunk kept");
            self.free_pages.push(n.page);
            self.free_marks.extend(n.mark);
            next = n.parent.filter(|&p| {
                let p_node = self.node_mut(p);
                p_node.children -= 1;
                let useless =
                    self.marks > 0 && self.node(p).mark.is_none() && self.node(p).children == 0;
                useless && !path.contains(&p)
            });
        }
    }

    /// Hold nothing: a copy failed, and nothing says what the pages hold.
    pub fn clear(&mut self) {
        let pages = self.free_pages.len() + self.nodes.iter().flatten().count();
        *self = Self::new(self.chunk, pages, self.marks);
    }

    /// Pages in use, of how many.
    pub fn pages(&self) -> (usize, usize) {
        let used = self.nodes.iter().flatten().count();
        (used, used + self.free_pages.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const C: usize = 4;

    /// `n` chunks of a sequence of its own, `id`.
    fn chat(id: i32, n: usize) -> Vec<i32> {
        (0..(n * C) as i32).map(|i| id * 1000 + i).collect()
    }

    /// What `s` says it holds is consistent: every page and mark is in one place.
    fn check(s: &PrefixStore) {
        let mut pages: Vec<usize> = s.nodes.iter().flatten().map(|n| n.page).collect();
        pages.extend(&s.free_pages);
        pages.sort_unstable();
        assert_eq!(pages, (0..pages.len()).collect::<Vec<_>>(), "pages");
        let mut marks: Vec<usize> = s.nodes.iter().flatten().filter_map(|n| n.mark).collect();
        marks.extend(&s.free_marks);
        marks.sort_unstable();
        assert_eq!(marks, (0..s.marks).collect::<Vec<_>>(), "marks");
        for (i, n) in s.nodes.iter().enumerate() {
            let Some(n) = n else { continue };
            let under = s.nodes.iter().flatten().filter(|m| m.parent == Some(i));
            assert_eq!(under.count(), n.children, "chunk {i}'s children");
            assert!(n.parent.is_none_or(|p| s.nodes[p].is_some()));
            assert!(
                s.marks == 0 || n.children > 0 || n.mark.is_some(),
                "chunk {i} leads to no mark"
            );
        }
    }

    #[test]
    fn a_conversation_s_next_turn_goes_on_from_its_last_mark() {
        let mut s = PrefixStore::new(C, 8, 4);
        let a = chat(1, 3);
        let save = s.save(&a, &[2 * C, 3 * C]);
        assert_eq!(
            save.pages.iter().map(|p| p.0).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(
            save.marks.iter().map(|m| m.0).collect::<Vec<_>>(),
            [3 * C, 2 * C]
        );
        check(&s);
        let mut next = a.clone();
        next.extend([7, 8]);
        let found = s.find(&next, next.len() - 1).unwrap();
        assert_eq!(found.at, 3 * C);
        assert_eq!(
            found.pages,
            save.pages.iter().map(|p| p.1).collect::<Vec<_>>()
        );
        assert_eq!(found.mark, Some(save.marks[0].1));
        // A prompt that parts from it inside the third chunk goes on from the mark before.
        next[2 * C + 1] = -1;
        assert_eq!(s.find(&next, next.len()).unwrap().at, 2 * C);
        // One that parts inside the second has no mark to go on from.
        next[C] = -1;
        assert_eq!(s.find(&next, next.len()), None);
        // The same again copies nothing; a longer one only what is new.
        assert_eq!(s.save(&a, &[2 * C, 3 * C]), Save::default());
        let longer = [a, chat(9, 1)].concat();
        let save = s.save(&longer, &[3 * C, 4 * C]);
        assert_eq!(save.pages.iter().map(|p| p.0).collect::<Vec<_>>(), [3]);
        assert_eq!(save.marks.iter().map(|m| m.0).collect::<Vec<_>>(), [4 * C]);
        check(&s);
    }

    #[test]
    fn the_conversation_unused_longest_goes_first() {
        let mut s = PrefixStore::new(C, 6, 3);
        for id in 1..=3 {
            s.save(&chat(id, 2), &[2 * C]);
        }
        assert!(s.find(&chat(1, 2), 2 * C).is_some());
        s.save(&chat(4, 2), &[2 * C]);
        check(&s);
        let held = |s: &PrefixStore, id| s.furthest(&chat(id, 2), 2 * C) > 0;
        assert_eq!(
            [1, 2, 3, 4].map(|id| held(&s, id)),
            [true, false, true, true]
        );
    }

    #[test]
    fn what_two_conversations_share_is_kept_once_and_goes_last() {
        let mut s = PrefixStore::new(C, 4, 4);
        let shared = chat(5, 2);
        let of = |id| [shared.clone(), chat(id, 1)].concat();
        s.save(&of(1), &[2 * C, 3 * C]);
        assert_eq!(s.save(&of(2), &[2 * C, 3 * C]).pages.len(), 1);
        assert_eq!(s.pages(), (4, 4));
        // A third takes the first's own page, not the shared ones.
        assert_eq!(s.save(&of(3), &[2 * C, 3 * C]).pages.len(), 1);
        check(&s);
        assert_eq!(s.furthest(&of(1), 3 * C), 2 * C);
        assert_eq!(s.furthest(&of(2), 3 * C), 3 * C);
        assert_eq!(s.furthest(&of(3), 3 * C), 3 * C);
    }

    #[test]
    fn a_sequence_kept_as_it_is_read_is_copied_once() {
        let mut s = PrefixStore::new(C, 6, 1);
        let a = chat(1, 4);
        let mut pages = Vec::new();
        for read in 1..=3 {
            let save = s.begin(&a[..read * C]);
            assert_eq!((save.pages.len(), save.marks.len()), (1, 0), "{read}");
            assert_eq!(save.pages[0].0, read - 1);
            pages.extend(save.pages);
            assert_eq!(s.furthest(&a, a.len()), 0, "no state to go on with yet");
        }
        assert_eq!(s.begin(&a[..3 * C]), Save::default(), "read again");
        let save = s.save(&a, &[4 * C]);
        assert_eq!((save.pages.len(), save.marks.len()), (1, 1), "the rest");
        pages.extend(save.pages);
        let found = s.find(&a, a.len()).unwrap();
        assert_eq!(found.at, 4 * C);
        assert_eq!(found.pages, pages.iter().map(|p| p.1).collect::<Vec<_>>());
        check(&s);

        // One given up half read makes way for the next, and what is whole and older goes first.
        s.begin(&chat(2, 2));
        let c = chat(3, 6);
        for read in 1..=6 {
            assert_eq!(s.begin(&c[..read * C]).pages.len(), 1, "{read}");
        }
        assert_eq!(s.save(&c, &[6 * C]).pages, []);
        assert_eq!(s.furthest(&c, c.len()), 6 * C);
        assert_eq!(s.furthest(&a, a.len()), 0);
        check(&s);
    }

    #[test]
    fn a_sequence_longer_than_the_store_leaves_it_as_it_was() {
        let mut s = PrefixStore::new(C, 3, 2);
        s.save(&chat(1, 2), &[2 * C]);
        assert_eq!(s.save(&chat(2, 4), &[4 * C]), Save::default());
        assert_eq!(s.furthest(&chat(1, 2), 2 * C), 2 * C);
        check(&s);
    }

    #[test]
    fn a_model_without_running_state_goes_on_from_any_chunk() {
        let mut s = PrefixStore::new(C, 4, 0);
        s.save(&chat(1, 3), &[]);
        let mut p = chat(1, 3);
        p[2 * C] = -1;
        let found = s.find(&p, p.len()).unwrap();
        assert_eq!((found.at, found.mark), (2 * C, None));
        s.save(&chat(2, 2), &[]);
        check(&s);
        // The end of the longer one went; its beginning is still of use.
        assert_eq!(s.furthest(&chat(1, 3), 3 * C), 2 * C);
    }

    /// Any order of saves and finds, against what each page and mark was last given.
    #[test]
    fn what_is_found_is_what_was_saved() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut draw = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for marks in [0, 1, 2, 5] {
            let mut s = PrefixStore::new(C, 9, marks);
            let (mut pages, mut kept) = (vec![Vec::new(); 9], vec![Vec::new(); marks]);
            let mut found = 0;
            for _ in 0..4000 {
                // Few alike chunks, so that sequences share beginnings.
                let n = 1 + draw(6);
                let p: Vec<i32> = (0..n).flat_map(|_| vec![draw(3) as i32; C]).collect();
                if let Some(f) = s.find(&p, p.len()) {
                    found += 1;
                    assert_eq!(f.at, f.pages.len() * C);
                    for (c, &page) in f.pages.iter().enumerate() {
                        assert_eq!(pages[page], p[..(c + 1) * C], "page {page}");
                    }
                    match f.mark {
                        Some(m) => assert_eq!(kept[m], p[..f.at], "mark {m}"),
                        None => assert_eq!(marks, 0),
                    }
                }
                let at = [n.saturating_sub(1) * C, n * C];
                let save = s.save(&p, &at);
                for (c, page) in save.pages {
                    pages[page] = p[..(c + 1) * C].to_vec();
                }
                for (position, m) in save.marks {
                    kept[m] = p[..position].to_vec();
                }
                check(&s);
                assert_eq!(
                    s.furthest(&p, p.len()),
                    n * C,
                    "what was just saved is held"
                );
            }
            // With one mark only the last prompt is held, which begins the next one drawn in
            // `(1/3 + .. + 1/3^6) / 6` of 4,000 draws, 333.
            let least = if marks == 1 { 250 } else { 500 };
            assert!(found > least, "{found} found with {marks} marks");
        }
    }
}
