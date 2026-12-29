// One list entry, whatever its op.

/// Run one list entry: plain entries are issued without waiting; a transposed
/// read waits for its own tile before rearranging it; a kernel or a wait entry
/// first waits for everything before it.
#[link_section = ".text.hot"]
fn exec(me: (u8, u8), usable: u32, w: [u32; 8]) -> Result<(), u32> {
    // Reject the other mover's ops with explicit `const IS_NC` opcode lists before `Entry::decode`
    // (which is inlined here) so LLVM dead-code-eliminates every decode branch this mover never
    // runs. Unknown/retired ops fall through to `Entry::decode` and report `error::OP`.
    if IS_NC
        && matches!(
            w[0],
            op::READ
                | op::READ_TRANSPOSED
                | op::READ_BROADCAST_COL
                | op::READ_L1
                | op::COPY_WORDS
                | op::COPY_HALFWORDS
                | op::INDEX_PICK
                | op::RELEASED
                | op::PAIR_CALL
                | op::LIST
                | op::KERNEL_WAIT
                | op::KERNEL
                | op::LAUNCH
                | op::BARRIER
                | op::CALL
                | op::POKE
                | op::SKIP_IF
                | op::HOST_READ
                | op::HOST_WRITE
                | op::TILIZE
                | op::UNTILIZE
                | op::FILL
                | op::FILL_HALFWORDS
                | op::LOOP
        )
    {
        return Err(dm::error::DIRECTION);
    }
    if !IS_NC
        && matches!(
            w[0],
            op::WRITE | op::WRITE_L1 | op::WRITE_L1_MCAST | op::CHECK_FLAGS | op::COMPACT
        )
    {
        return Err(dm::error::DIRECTION);
    }
    // B's peer read skips the general decode, as a GDDR read skips `exec` ([`read_l1`]).
    if !IS_NC && w[0] == op::READ_L1 {
        return read_l1(me, &w);
    }
    match Entry::decode(usable, w)? {
        Entry::IndexPick { indices, source, output, bound, first, rows, bytes, columns, tiles } => {
            reader_only()?;
            land();
            publish();
            let since = since_now();
            // Validate every logical index before copying any datum. Padding
            // indices are never read, and an index past the source performs no access.
            for c in 0..columns {
                for r in 0..rows {
                    let at = dm::face_index(r as usize, c as usize) as u64;
                    let index = rd(indices as u64 + dm::TILE_DATA + at * 4);
                    if index >= bound { return Err(dm::error::DOMAIN); }
                }
            }
            let slot = if bytes == 2 { dm::BF16_TILE_SLOT } else { dm::TILE_SLOT };
            for c in 0..columns {
                for r in 0..rows {
                    let dst = dm::face_index(r as usize, c as usize) as u64;
                    let index = rd(indices as u64 + dm::TILE_DATA + dst * 4);
                    if index < first || index - first >= 32 * tiles { continue; }
                    let (t, j) = ((index - first) / 32, (index - first) % 32);
                    let src = dm::face_index(r as usize, j as usize) as u64;
                    let from = source as u64 + t as u64 * slot + dm::TILE_DATA + src * bytes as u64;
                    let to = output as u64 + dm::TILE_DATA + dst * bytes as u64;
                    // SAFETY: decode bounds/alignment cover whole slots (the source's `tiles`
                    // of them); r, c < 32 and the checked tile-relative column < 32 bound both
                    // face indices.
                    unsafe {
                        if bytes == 2 {
                            core::ptr::write_volatile(to as *mut u16, core::ptr::read_volatile(from as *const u16));
                        } else {
                            core::ptr::write_volatile(to as *mut u32, core::ptr::read_volatile(from as *const u32));
                        }
                    }
                }
            }
            publish();
            spent_at(dm::b_totals::What::Loops as usize, since);
        }
        Entry::CopyWords {
            src,
            dst,
            count,
            src_stride,
            dst_stride,
            reps,
            src_rep,
            dst_rep,
            halfwords,
        } => {
            reader_only()?;
            land();
            publish();
            let since = since_now();
            copy_words(
                src, dst, count, src_stride, dst_stride, reps, src_rep, dst_rep, halfwords,
            );
            publish();
            spent(dm::b_totals::What::Copy, since);
            if TOTALS_BUILT {
                totals().sums[dm::b_totals::What::Words as usize] += reps * count;
            }
        }
        Entry::Buffer {
            stream,
            action,
            capacity,
        } => {
            use tt_isa::dataflow::{Action, Endpoint};
            let (endpoint, actor) = if M == dm::Mover::B {
                (Endpoint::Reader, 0)
            } else {
                (Endpoint::Writer, 4)
            };
            if matches!(action, Action::Push | Action::Pop) {
                let since = nc_clock();
                noc::wait(TXN);
                nc_waited(tt_isa::dataflow::NcWait::Drain, since);
                publish();
            }
            let since = nc_clock();
            tt_firmware::dataflow::buffer(stream, action, capacity, endpoint, actor)?;
            if action == Action::Wait {
                nc_waited(tt_isa::dataflow::NcWait::Credits, since);
            }
        }
        Entry::Released { target, which } => {
            reader_only()?;
            let since = since_now();
            tt_firmware::dataflow::released(target, which)?;
            // The slot's next user waits for the compute cores, or for NC.
            let packed = matches!(which, tt_isa::dataflow::Release::Packed);
            spent_at(dm::b_totals::What::Written as usize + packed as usize, since);
        }
        Entry::PairCall {
            reader,
            writer,
            capacity,
        } => {
            reader_only()?;
            let generation_base = unsafe { CALL_BASE };
            pair_call(me, usable, reader, writer, capacity, generation_base)?;
        }
        Entry::Move {
            descriptor,
            transform: transform @ (Transform::Transpose | Transform::BroadcastCol0),
        } => {
            reader_only()?;
            // Everything before it has landed, and the scratch is free.
            land();
            let since = since_now();
            run(
                me,
                Descriptor {
                    l1: M.scratch as u32,
                    ..descriptor
                },
            )?;
            publish();
            if transform == Transform::Transpose {
                transpose_from_scratch(descriptor.l1 as u64);
            } else {
                broadcast_col0_from_scratch(descriptor.l1 as u64);
            }
            // Visible in L1 before anything else reads the slot.
            publish();
            spent_at(dm::b_totals::What::Rearrange as usize, since);
        }
        Entry::Move { descriptor, .. } => issue(me, descriptor)?,
        Entry::L1Write {
            x,
            y,
            to,
            from,
            len,
        } => {
            if !IS_NC {
                return Err(dm::error::DIRECTION);
            }
            let since = nc_clock();
            issue_l1_write(me, (x, y), to, from, len)?;
            nc_waited(tt_isa::dataflow::NcWait::Issue, since);
        }
        Entry::Credit { x, y, addr, value } => credit(me, (x, y), addr, value)?,
        Entry::WaitCredit { addr, target } => {
            let since = nc_clock();
            let began = since_now();
            // B issues its queued prefetch while it waits, as at a barrier (`pump` is nothing on NC).
            tt_firmware::dataflow::credit_with(
                addr as u64,
                target,
                if IS_NC { 4 } else { 0 },
                || pump(PUMP_TURN),
            )?;
            nc_waited(tt_isa::dataflow::NcWait::Credits, since);
            spent_at(dm::b_totals::What::Credits as usize, began);
        }
        Entry::L1Read {
            x,
            y,
            from,
            to,
            len,
        } => {
            reader_only()?;
            read_l1_at(me, (x, y), from, to, len)?;
        }
        Entry::L1Multicast {
            start,
            end,
            to,
            from,
            len,
            run,
        } => {
            if !IS_NC {
                return Err(dm::error::DIRECTION);
            }
            let since = nc_clock();
            multicast_l1(me, start, end, [to, from, len], run)?;
            nc_waited(tt_isa::dataflow::NcWait::Issue, since);
        }
        Entry::Kernel {
            generation,
            programs,
        } => {
            reader_only()?;
            // The operands it computes on must have landed.
            noc::wait(TXN);
            publish();
            kernel(generation, programs)?;
        }
        Entry::Wait { prefetch } => {
            land();
            // NC issues no prefetch, and the reads in flight on the ID are B's ([`finish_prefetch`]).
            if prefetch && !IS_NC {
                let stamped = wait_begin(dm::trace_mode::PREFETCH_WAIT);
                // The job's kernel waits for these reads now, and no small op is left to make room
                // for: what is left goes out at B's own read cap where that is higher, then at the
                // prefetch's cap again.
                noc::set_cap_in_flight(PREFETCH_TXN, noc::cap(TXN).max(prefetch_cap()));
                let pumped = pump_finish();
                noc::wait(PREFETCH_TXN);
                noc::set_cap(PREFETCH_TXN, prefetch_cap());
                pumped?;
                wait_end(stamped);
            }
            publish();
        }
        Entry::Barrier {
            target,
            x,
            y,
            arrive,
            release,
        } => {
            reader_only()?;
            if STAMPS && !IS_NC {
                barrier_met(&w);
            }
            // Everything this unit moved before it has landed.
            noc::wait(TXN);
            publish();
            // SAFETY: one core, no interrupts.
            let phase = if SPLIT_BUILT && unsafe { SPLIT } {
                ARRIVE
            } else {
                WHOLE
            };
            barrier(me, target, x, y, arrive, release, phase)?;
            if STAMPS && !IS_NC {
                barrier_done(&w);
            }
        }
        Entry::Poke { address, value } => {
            reader_only()?;
            // The roles read the word only once a later `KERNEL` posts their
            // generation.
            wr(address as u64, value);
            publish();
        }
        Entry::SkipIf { at, bound } => {
            reader_only()?;
            // The word landed before its batch's `CB` push, an earlier batch's: nothing to wait for.
            let dead = tt_isa::dataflow::dead(rd(at as u64), bound);
            // SAFETY: one core, no interrupts.
            unsafe { DEAD = dead };
        }
        Entry::CheckFlags { slot, rows, cols } => {
            if !IS_NC { return Err(dm::error::DIRECTION); }
            // The packet's ready credit follows pack retirement. Fence the
            // SFPU-generated status tile before validating it; no tensor
            // arithmetic or host intermediate download is involved.
            publish();
            for r in 0..rows {
                for c in 0..cols {
                    let index = dm::face_index(r as usize, c as usize);
                    if rd(slot as u64 + dm::TILE_DATA + index as u64 * 4) != 1 {
                        return Err(dm::error::DOMAIN);
                    }
                }
            }
        }
        Entry::Compact(c) => {
            if !IS_NC { return Err(dm::error::DIRECTION); }
            // As `CHECK_FLAGS`: the packed flags are visible first, and the slid datums before
            // the writes that follow read them.
            publish();
            c.run(|at| rd(at as u64), |at, v| wr(at as u64, v))?;
            publish();
        }
        // Only as a list of its own, which `run_list_at` runs (B's).
        Entry::Call { .. } => {
            reader_only()?;
            return Err(IS_CALL);
        }
        Entry::Launch {
            generation,
            programs,
        } => {
            reader_only()?;
            // The operands it computes on must have landed, and anything
            // still being written out of the slots it computes into.
            noc::wait(TXN);
            publish();
            launch(generation, programs);
        }
        Entry::KernelWait { generation } => {
            reader_only()?;
            await_roles(generation)?
        }
        Entry::Host {
            write,
            host_lo,
            host_hi,
            l1,
            len,
        } => {
            reader_only()?;
            host_move(me, write, host_lo, host_hi, l1, len)
        }
        Entry::Tilize {
            tilize,
            block,
            stride,
            slot,
            valid,
        } => {
            reader_only()?;
            // The side it reads may still be arriving.
            land();
            publish();
            let since = since_now();
            tile_layout(tilize, block as u64, stride as usize, slot as u64, valid);
            // Visible in L1 before anything else reads it.
            publish();
            spent_at(dm::b_totals::What::Loops as usize, since);
        }
        Entry::Fill { value, param, dst, halfwords } => {
            reader_only()?;
            // The tile it fills may still be arriving.
            land();
            publish();
            let since = since_now();
            fill(value, param, dst as u64, halfwords);
            spent_at(dm::b_totals::What::Loops as usize, since);
        }
    }
    Ok(())
}

/// What [`exec`] returns for a valid `CALL`, which only [`run_list_at`] runs:
/// no `dm::error` code.
const IS_CALL: u32 = u32::MAX;
