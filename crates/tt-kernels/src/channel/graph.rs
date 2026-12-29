//! Channels as a graph: that its rates balance and that one iteration runs without a deadlock.

use tt_isa::dataflow::Endpoint;

use super::{Channel, ChannelError, End};

/// Channels as a synchronous dataflow graph, checked before anything is emitted
/// (`docs/learnings/dataflow-compiler.md` §7). A process is a role on a unit (an [`End`]'s `unit`
/// and `endpoint`); each consumer of a channel is an edge from its producer, carrying the
/// producer's tokens a firing in and the consumer's out, with room for `depth` tokens: its reverse
/// edge starts with `depth` credits, less the `initial` pages the forward edge starts with.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    channels: Vec<Channel>,
}

/// How often each process fires in one iteration of a balanced graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Schedule {
    pub processes: Vec<(usize, Endpoint)>,
    pub firings: Vec<u64>,
}

impl Graph {
    pub fn new(channels: Vec<Channel>) -> Self {
        Graph { channels }
    }

    /// The graph's repetition vector, once its rates balance (Lee and Messerschmitt 1987) and one
    /// iteration runs to the end from each channel's initial pages, with its depth as its room.
    pub fn check(&self) -> Result<Schedule, ChannelError> {
        let key = |e: &End| (e.unit, e.endpoint);
        // Linear in the graph throughout: a trace's credits make a process of every unit's every
        // run (Qwen3.5's prefill chunk: hundreds of thousands).
        let mut processes: Vec<(usize, Endpoint)> = Vec::new();
        let mut seen: std::collections::HashMap<(usize, u8), usize> = Default::default();
        let mut index = |p: (usize, Endpoint)| {
            *seen.entry((p.0, p.1 as u8)).or_insert_with(|| {
                processes.push(p);
                processes.len() - 1
            })
        };
        // (channel, from, to, produced a firing, consumed a firing, depth), and the initial pages.
        let mut edges = Vec::new();
        let mut initial = Vec::new();
        for (c, channel) in self.channels.iter().enumerate() {
            if channel.depth == 0 || channel.producer.tokens == 0 {
                return Err(ChannelError::Invalid(format!(
                    "channel {c} holds nothing or carries nothing"
                )));
            }
            if channel.initial > channel.depth {
                return Err(ChannelError::Invalid(format!(
                    "channel {c} starts with {} pages and holds {}",
                    channel.initial, channel.depth
                )));
            }
            let from = index(key(&channel.producer));
            for consumer in &channel.consumers {
                if consumer.tokens == 0 {
                    return Err(ChannelError::Invalid(format!(
                        "channel {c}'s consumer takes nothing"
                    )));
                }
                let to = index(key(consumer));
                edges.push((
                    c,
                    from,
                    to,
                    channel.producer.tokens as u64,
                    consumer.tokens as u64,
                    channel.depth as u64,
                ));
                initial.push(channel.initial as u64);
            }
        }
        // Each process's edges in, out, and either way (in edge order, a self-loop once).
        let mut ins = vec![Vec::new(); processes.len()];
        let mut outs = vec![Vec::new(); processes.len()];
        let mut adjacent = vec![Vec::new(); processes.len()];
        for (e, &(_, from, to, ..)) in edges.iter().enumerate() {
            outs[from].push(e);
            ins[to].push(e);
            adjacent[from].push(e);
            if to != from {
                adjacent[to].push(e);
            }
        }
        let firings = repetitions(&adjacent, &edges)?;
        // One iteration, self-timed: any process with its inputs' tokens and its outputs' room
        // fires, until each has fired its count or none can. Each edge has one producer and one
        // consumer, so a firing never disables another process and the order cannot change the
        // outcome: a process is looked at again only when a neighbour's firing gave it tokens or
        // room.
        let mut tokens = initial;
        let mut fired = vec![0u64; processes.len()];
        let mut queued = vec![true; processes.len()];
        let mut queue: std::collections::VecDeque<usize> = (0..processes.len()).collect();
        while let Some(p) = queue.pop_front() {
            queued[p] = false;
            while fired[p] < firings[p]
                && ins[p].iter().all(|&e| tokens[e] >= edges[e].4)
                && outs[p]
                    .iter()
                    .all(|&e| edges[e].5 - tokens[e] >= edges[e].3)
            {
                for &e in &ins[p] {
                    tokens[e] -= edges[e].4;
                }
                for &e in &outs[p] {
                    tokens[e] += edges[e].3;
                }
                fired[p] += 1;
                let woken = outs[p].iter().map(|&e| edges[e].2);
                for q in woken.chain(ins[p].iter().map(|&e| edges[e].1)) {
                    if q != p && !queued[q] {
                        queued[q] = true;
                        queue.push_back(q);
                    }
                }
            }
        }
        if fired == firings {
            return Ok(Schedule { processes, firings });
        }
        let blocked = (0..processes.len())
            .filter(|&p| fired[p] < firings[p])
            .map(|p| processes[p])
            .collect();
        Err(ChannelError::Deadlock { blocked })
    }
}

/// The least positive firings `q` with `q[from] x made == q[to] x taken` on every edge.
fn repetitions(
    adjacent: &[Vec<usize>],
    edges: &[(usize, usize, usize, u64, u64, u64)],
) -> Result<Vec<u64>, ChannelError> {
    let processes = adjacent.len();
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    // Each process's rate as a fraction (numerator, denominator), spread from a first one in each
    // connected part.
    let mut rate: Vec<Option<(u64, u64)>> = vec![None; processes];
    for start in 0..processes {
        if rate[start].is_some() {
            continue;
        }
        rate[start] = Some((1, 1));
        let mut queue = vec![start];
        while let Some(p) = queue.pop() {
            let (n, d) = rate[p].unwrap();
            for &(c, from, to, made, taken, _) in adjacent[p].iter().map(|&e| &edges[e]) {
                // q[to] = q[from] x made / taken, and the reverse.
                let (other, num, den) = if from == p {
                    (to, n * made, d * taken)
                } else if to == p {
                    (from, n * taken, d * made)
                } else {
                    continue;
                };
                let g = gcd(num, den);
                let r = (num / g, den / g);
                match rate[other] {
                    None => {
                        rate[other] = Some(r);
                        queue.push(other);
                    }
                    Some(q) if q.0 * r.1 == r.0 * q.1 => {}
                    Some(_) => return Err(ChannelError::Unbalanced { channel: c }),
                }
            }
        }
    }
    let rate: Vec<(u64, u64)> = rate.into_iter().map(Option::unwrap).collect();
    let lcm = rate.iter().fold(1, |l, &(_, d)| l / gcd(l, d) * d);
    let whole: Vec<u64> = rate.iter().map(|&(n, d)| n * (lcm / d)).collect();
    let g = whole.iter().fold(0, |g, &q| gcd(g, q));
    Ok(whole.into_iter().map(|q| q / g.max(1)).collect())
}
