// Op records (`dm::record`), expanded on the tile into the entries they stand for.

/// One entry of an expanded record: a plain read or write straight to the
/// issue, decoded as a descriptor (`Descriptor::decode`, every refusal
/// `exec` would make), without the general entry path; anything else
/// through [`exec`]. Beside [`issue`] in `.text.hot`: a record's tiles run
/// through here, and the general path was a third of a gathered tile's cost
/// (checklist 9.14).
#[link_section = ".text.hot"]
#[inline(never)]
fn record_entry(me: (u8, u8), usable: u32, e: [u32; 8]) -> Result<(), u32> {
    if !IS_NC {
        return if e[0] == op::READ {
            read_general(me, usable, &e, read_txn())
        } else {
            exec(me, usable, e)
        };
    }
    if e[0] == op::READ || e[0] == op::WRITE {
        issue(
            me,
            Descriptor::decode(usable, e[0], e[1], e[2], e[3], e[4], e[5])?,
        )
    } else {
        exec(me, usable, e)
    }
}

/// The `n`-entry op record at `at`, expanded ([`record::expand`]). Out of the
/// list loop, as the rest of the cold paths are, so the loop and [`exec`]'s
/// move path sit together in `.text.hot` (`sections.x`).
#[inline(never)]
fn run_record(me: (u8, u8), usable: u32, at: u64, n: usize) -> Result<(), u32> {
    let mut rec = [[0u32; 8]; 7];
    for (k, e) in rec[..n].iter_mut().enumerate() {
        *e = entry_at(at + k as u64 * dm::ENTRY_BYTES);
    }
    if rec[0][0] == record::POKE_RUN {
        return poke_run(&rec[..n]);
    }
    // Each mover expands its own direction's records, so the other's code is
    // not in its image.
    if IS_NC {
        if rec[0][0] == record::SCATTER_ROWS {
            // Its indices were read into L1 by B before the credit this list
            // waited on: make them visible to this core (as `CHECK_FLAGS`).
            publish();
        }
        record::expand_writes(&rec[..n], |at| rd(at.into()), |e| record_entry(me, usable, e))
    } else {
        let mut n = n;
        if matches!(rec[0][0], record::SELECT_ROWS | record::GATHER_INDEXED) {
            // Its indices were read into L1 by entries before it: they have
            // landed, and are visible to this core, before the first is read
            // (as `INDEX_PICK`'s).
            land();
            publish();
        }
        if rec[0][0] == record::GATHER_INDEXED {
            // The `GATHER` its index makes, in place: expanded as any other.
            let g = record::indexed_gather(&rec[..n], &mut |at| rd(at.into()))?;
            rec[..5].copy_from_slice(&g);
            n = 5;
        }
        let prefetch = rec[0][0] == record::GATHER && rec[0][1] & record::GATHER_PREFETCH != 0;
        if prefetch {
            // `B` alone: queued for the waits ahead, behind one prefetch at most.
            if let Some(c) = record::PrefetchCursor::new(&rec[..n])? {
                if pump_slot().is_some() && pump_next().is_none() {
                    *pump_next() = Some(c);
                    return Ok(());
                }
                pump_finish()?;
                read_mark(in_window());
                *pump_slot() = Some(c);
                // SAFETY: as `pump_slot`.
                unsafe { PUMP_AT = (me, usable) };
                pump(dm::TILE_IN_FLIGHT_CAP);
                return Ok(());
            }
            set_read_txn(PREFETCH_TXN);
        }
        // A weight stream's reads at the stream cap, B's own cap again after (requests may be in
        // flight either way: the room is counted again).
        let stream = rec[0][0] == record::GATHER && rec[0][1] & record::GATHER_STREAM != 0;
        let own = noc::cap(TXN);
        if stream {
            noc::set_cap_in_flight(
                TXN,
                dm::stream_cap(
                    rd(M.at(dm::STREAM_CAP)),
                    record::gather_b_packed(rec[0][1]),
                ),
            );
        }
        // A plain read of one request (each of a gather's tiles) goes from its entry straight to
        // the NoC (`dm::ReadPlan`, the general path's checks and request); the rest as entries.
        let mut sink = PlannedReads {
            me,
            usable,
            txn: read_txn(),
            plan: dm::ReadPlan::new(usable, me, read_txn()),
            table: read_table(usable),
            #[cfg(feature = "profile")]
            probe: if GATHER_PROBE { dm::probe_gather::modes(rd(M.at(dm::PROBE_GATHER))) } else { 0 },
        };
        let result = record::expand_reads_into(&rec[..n], |at| rd(at.into()), &mut sink);
        if stream {
            noc::set_cap_in_flight(TXN, own);
        }
        if prefetch {
            set_read_txn(TXN);
        }
        result
    }
}

/// [`record::POKE_RUN`]: a run of consecutive role-mailbox words, written with one
/// fence for the run instead of [`dm::op::POKE`]'s one for each. What the record
/// expands to (`record::expand_reads`, which the host checks the list with) is exactly
/// these stores in this order; the loop is here so a descriptor costs a record rather
/// than seventeen entries.
///
/// The roles read these words only once a later `KERNEL` or `LAUNCH` posts their
/// generation, so one fence after the run is what orders them, as `op::POKE`'s is.
#[inline(never)]
fn poke_run(rec: &[[u32; 8]]) -> Result<(), u32> {
    reader_only()?;
    let count = rec[0][2];
    if count == 0 || count as usize > record::POKE_RUN_MAX {
        return Err(dm::error::RANGE);
    }
    // A value past the run would be a word the host's expansion never writes.
    let mut k = count as usize;
    while k < record::POKE_RUN_MAX {
        if record::poke_run_word(rec, k) != 0 {
            return Err(dm::error::OP);
        }
        k += 1;
    }
    let first = rec[0][1];
    // The run is at most 48 bytes and the mailboxes are 0x4000 apart, so first and
    // last inside a mailbox puts every word of it in that one.
    let last = match first.checked_add(4 * (count - 1)) {
        Some(last) => last,
        None => return Err(dm::error::RANGE),
    };
    if !dm::is_role_mailbox_word(first) || !dm::is_role_mailbox_word(last) {
        return Err(dm::error::OP);
    }
    for k in 0..count {
        wr((first + 4 * k) as u64, record::poke_run_word(rec, k as usize));
    }
    publish();
    Ok(())
}
