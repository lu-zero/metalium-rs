//! The environment's settings of a card's session.

use crate::error::TtError;
use tt_kernels::session::Session;

/// The spread of an eager op on a multi-tile session unless `TT_SPREAD` says otherwise: on
/// every tile, ResNet-18 146 ms against 232 at `all` and ViT-Tiny 116 against 223
/// (2026-10-27), and the `tt-mnist` transformer's training 9.4 against 12.4 ms a step
/// (2026-11-09; `docs/learnings/performance-log.md`, "Training on every tile").
pub(crate) const EAGER_SPREAD: tt_kernels::session::Spread =
    tt_kernels::session::Spread::Work { share: 64, min: 4 };

/// `TT_SPREAD`'s value (`Session::set_spread`): `all`, a positive tile count, or
/// `work:<share>[:<min>]` with positive numbers. `None` for anything else.
fn parse_spread(v: &str) -> Option<tt_kernels::session::Spread> {
    use tt_kernels::session::Spread;
    let positive = |s: &str| s.parse().ok().filter(|&n: &usize| n > 0);
    match v.trim() {
        "all" => Some(Spread::All),
        s => match s.strip_prefix("work:") {
            Some(rest) => match rest.split_once(':') {
                Some((share, min)) => positive(share)
                    .zip(positive(min))
                    .map(|(share, min)| Spread::Work { share, min }),
                None => positive(rest).map(|share| Spread::Work { share, min: 1 }),
            },
            None => positive(s).map(Spread::Fixed),
        },
    }
}

/// Settings of the executors that were removed: refused with what replaces
/// them rather than ignored, so a script that still sets one learns why it no
/// longer does anything. `get` reads a variable, as `std::env::var` does.
pub(super) fn refuse_retired_settings(get: impl Fn(&str) -> Option<String>) -> Result<(), TtError> {
    if let Some(value) = get("TT_EXACT") {
        return Err(TtError::Device(format!("TT_EXACT={value}: retired with the Flex cutover; native numerical bounds apply; unset it")));
    }
    for variable in ["TT_EXECUTION", "TT_SCATTER"] {
        if let Some(value) = get(variable) {
            return Err(TtError::Device(format!(
                "{variable}={value}: retired; GDDR compute always uses B-reader/NC-writer ownership; unset it (TT_PIPELINE=0 disables overlap without changing ownership)"
            )));
        }
    }
    Ok(())
}

/// A factory that opens `/dev/tenstorrent/{device.chip}` as a [`Session`] computing on
/// `tile` through `route` at `fidelity`, with an immutable arithmetic selection.
/// A card's session as every engine on silicon runs it: the environment's settings applied
/// (`TT_PIPELINE`, `TT_SPREAD`, `TT_HOST_DMA`, `TT_TILIZE`; retired ones refused by name).
pub(crate) fn configure_session<T: tt_device::Transport>(
    session: &mut Session<T>,
) -> Result<(), TtError> {
    // `TT_ELTWISE` once chose between the SFPU and the data mover's FP32
    // unit; the mover does no arithmetic now. Refused rather than ignored,
    // so a script that still sets it learns why it no longer does anything.
    if let Ok(v) = std::env::var("TT_ELTWISE") {
        return Err(TtError::Device(format!(
            "TT_ELTWISE={v}: element-wise ops always run on the SFPU now; unset it"
        )));
    }
    // `TT_PIPELINE=0`: matmuls, element-wise ops and reductions run their
    // blocks and runs one after another rather than overlapping one's
    // moves with the next one's compute (`Session::set_pipeline`); the
    // bits are the same either way.
    match std::env::var("TT_PIPELINE").as_deref() {
        Err(_) | Ok("1") => {}
        Ok("0") => session.set_pipeline(false),
        Ok(v) => return Err(TtError::Device(format!("TT_PIPELINE={v}: expected 0 or 1"))),
    }
    // How many of the session's tiles each op runs on (`Session::set_spread`). By default
    // an eager op one tile for each 64 of its work, at least 4 ([`EAGER_SPREAD`]), and a
    // captured op every tile (`Session::set_capture_spread`): a fresh op pays the host for
    // each tile it runs on, a replayed one does not. `TT_SPREAD` sets both: `all`, a count,
    // or `work:<share>[:<min>]` (`min` 1 if not given). The bits are the same.
    session.set_spread(EAGER_SPREAD);
    session.set_capture_spread(Some(tt_kernels::session::Spread::All));
    if let Ok(v) = std::env::var("TT_SPREAD") {
        match parse_spread(&v) {
            Some(spread) => {
                session.set_spread(spread);
                session.set_capture_spread(None);
            }
            None => {
                return Err(TtError::Device(format!(
                    "TT_SPREAD={v}: expected `all`, a tile count, or `work:<share>[:<min>]`"
                )))
            }
        }
    }
    // `TT_HOST_DMA=0`: tensors cross PCIe by the host's own stores and
    // loads through a BAR, not the card's DMA through pinned host memory
    // (`Session::set_host_dma`).
    match std::env::var("TT_HOST_DMA").as_deref() {
        Err(_) | Ok("1") => {}
        Ok("0") => session.set_host_dma(false),
        Ok(v) => return Err(TtError::Device(format!("TT_HOST_DMA={v}: expected 0 or 1"))),
    }
    // `TT_TILIZE=card`: tensors take the tile layout on the card's movers
    // rather than the host's cores (`Session::set_tilize`); `host`, the
    // default, is faster on every size card 0 measured.
    match std::env::var("TT_TILIZE").as_deref() {
        Err(_) | Ok("host") => {}
        Ok("card") => session.set_tilize(tt_kernels::session::Tilize::Card),
        Ok(v) => {
            return Err(TtError::Device(format!(
                "TT_TILIZE={v}: expected host or card"
            )))
        }
    }
    refuse_retired_settings(|variable| std::env::var(variable).ok())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::refuse_retired_settings;

    #[test]
    fn tt_spread_takes_all_a_count_or_a_share_with_a_floor() {
        use tt_kernels::session::Spread;
        assert_eq!(super::parse_spread("all"), Some(Spread::All));
        assert_eq!(super::parse_spread(" 4 "), Some(Spread::Fixed(4)));
        assert_eq!(
            super::parse_spread("work:64"),
            Some(Spread::Work { share: 64, min: 1 })
        );
        assert_eq!(
            super::parse_spread("work:64:2"),
            Some(Spread::Work { share: 64, min: 2 })
        );
        for bad in [
            "",
            "0",
            "-1",
            "two",
            "work:",
            "work:0",
            "work:64:0",
            "work:64:x",
            "work:a:2",
        ] {
            assert_eq!(super::parse_spread(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn retired_executor_settings_are_refused_with_what_replaces_them() {
        for (variable, value) in [
            ("TT_EXECUTION", "legacy"),
            ("TT_EXECUTION", "streaming"),
            ("TT_SCATTER", "b"),
            ("TT_SCATTER", "nc"),
        ] {
            let error = refuse_retired_settings(|name| (name == variable).then(|| value.into()))
                .unwrap_err()
                .to_string();
            assert!(
                error.starts_with(&format!("{variable}={value}: retired")),
                "{error}"
            );
            assert!(error.contains("TT_PIPELINE=0"), "{error}");
        }
        assert!(refuse_retired_settings(|_| None).is_ok());
        let error = refuse_retired_settings(|name| (name == "TT_EXACT").then(|| "1".into()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("TT_EXACT=1: retired"), "{error}");
        assert!(
            error.contains("native numerical bounds") && error.contains("unset"),
            "{error}"
        );
    }
}
