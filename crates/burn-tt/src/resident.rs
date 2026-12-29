//! A dataset kept on the card, its batches selected there: what a traced training step reads
//! instead of having each batch written to it (`docs/guide/multi-card.md`).
//!
//! **Use.** Upload a dataset's columns once ([`ResidentSet::upload`]: inputs, targets, any
//! rank-2 F32 or I32 table of `N` rows, higher ranks flattened to `[N, w]`), then select a batch
//! with Burn's own `select` along dim 0 from a 1-D I32 index tensor ([`ResidentSet::batch`]).
//! On this backend that select is native (`Session::select_rows`: it reads only the rows it
//! returns, the source tile found on the card from the index). In a traced step the index
//! tensor is the trace's input: each replay writes `batch` indices (4 bytes a row) instead of the
//! batch itself, and the trace replays the indices it finds. Nothing here knows the model: any
//! Burn training loop calls `batch` inside its step.
//!
//! **Bounded, opt-in.** Nothing builds a set by default. [`ResidentSet::upload`] takes a byte
//! budget and refuses a set over it, or over half the device's free GDDR where the engine can
//! tell, before uploading anything: a dataset never grows GDDR unless its caller asked and it
//! fits.
//!
//! **Contract.** A select copies rows: the batch is the host-written batch bit for bit.

use burn_tensor::{DType, Int, Tensor, TensorData};

use crate::error::TtError;
use crate::{TtBackend, TtDevice};

/// One column of a [`ResidentSet`], `[N, w]` on its device.
#[derive(Clone, Debug)]
pub enum Column {
    Float(Tensor<TtBackend, 2>),
    Int(Tensor<TtBackend, 2, Int>),
}

impl Column {
    /// The float column, or `None`.
    pub fn float(self) -> Option<Tensor<TtBackend, 2>> {
        match self {
            Column::Float(t) => Some(t),
            Column::Int(_) => None,
        }
    }

    /// The int column, or `None`.
    pub fn int(self) -> Option<Tensor<TtBackend, 2, Int>> {
        match self {
            Column::Int(t) => Some(t),
            Column::Float(_) => None,
        }
    }
}

/// A dataset's columns resident on one device ([module](self)).
#[derive(Clone, Debug)]
pub struct ResidentSet {
    device: TtDevice,
    rows: usize,
    columns: Vec<Column>,
    bytes: u64,
}

/// A column's bytes as stored: whole 32 x 32 tiles of four-byte elements.
fn stored_bytes(rows: usize, width: usize) -> u64 {
    (rows.div_ceil(32) * 32 * width.div_ceil(32) * 32 * 4) as u64
}

/// Refuse a set of `bytes` over half of the `free` GDDR. By its text: [`TtError::OutOfMemory`] is
/// a tensor's slots that one channel had no room for, and here there may well be room.
fn within_half(bytes: u64, free: u64) -> Result<(), TtError> {
    if bytes > free / 2 {
        return Err(TtError::Device(format!(
            "a resident set of {bytes} bytes is over half of the {free} bytes of GDDR free on its \
             device"
        )));
    }
    Ok(())
}

impl ResidentSet {
    /// Upload `columns` (each with the same leading dimension `N`; F32 or I32) to `device`,
    /// refused before anything moves if they would take more than `max_bytes` as stored, or
    /// more than half the device's free GDDR.
    pub fn upload(
        device: &TtDevice,
        columns: Vec<TensorData>,
        max_bytes: u64,
    ) -> Result<Self, TtError> {
        let Some(first) = columns.first() else {
            return Err(TtError::Device(
                "a resident set needs at least one column".into(),
            ));
        };
        let rows = *first
            .shape
            .first()
            .ok_or_else(|| TtError::Device("a column needs a leading dimension".into()))?;
        let mut bytes = 0u64;
        let mut shapes = Vec::with_capacity(columns.len());
        for (i, c) in columns.iter().enumerate() {
            if c.shape.first() != Some(&rows) {
                return Err(TtError::Device(format!(
                    "column {i} has {:?} rows, column 0 {rows}",
                    c.shape.first()
                )));
            }
            if !matches!(c.dtype, DType::F32 | DType::I32) {
                return Err(TtError::unsupported(format!(
                    "a resident column of {:?} (column {i}): F32 and I32 only for now",
                    c.dtype
                )));
            }
            let width: usize = c.shape[1..].iter().product::<usize>().max(1);
            bytes += stored_bytes(rows, width);
            shapes.push(width);
        }
        if bytes > max_bytes {
            return Err(TtError::Device(format!(
                "a resident set of {bytes} bytes is over its budget of {max_bytes}"
            )));
        }
        // Where the engine can tell: at most half of what is free.
        if let Ok((_, free)) = crate::trace::gddr_free_bytes(*device) {
            within_half(bytes, free)?;
        }
        let columns = columns
            .into_iter()
            .zip(shapes)
            .map(|(c, width)| {
                let mut c = c;
                c.shape = vec![rows, width].into();
                match c.dtype {
                    DType::F32 => {
                        let t = Tensor::<TtBackend, 2>::from_data(c, device);
                        t.clone().into_primitive().tensor().ensure_resident();
                        Column::Float(t)
                    }
                    _ => {
                        let t = Tensor::<TtBackend, 2, Int>::from_data(c, device);
                        t.clone().into_primitive().ensure_resident();
                        Column::Int(t)
                    }
                }
            })
            .collect();
        Ok(ResidentSet {
            device: *device,
            rows,
            columns,
            bytes,
        })
    }

    /// The rows (`N`).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The bytes it holds on the card, as stored.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Its device.
    pub fn device(&self) -> TtDevice {
        self.device
    }

    /// `rows` checked against the set: what a replay may write as its indices.
    pub fn check(&self, rows: &[u32]) -> Result<(), TtError> {
        match rows.iter().find(|&&r| r as usize >= self.rows) {
            Some(r) => Err(TtError::Device(format!(
                "row {r} of a resident set of {} rows",
                self.rows
            ))),
            None => Ok(()),
        }
    }

    /// An index tensor of `rows` on the set's device, checked: a batch's selection, and a traced
    /// step's input (each replay writes its rows as `u32`s).
    pub fn indices(&self, rows: &[u32]) -> Result<Tensor<TtBackend, 1, Int>, TtError> {
        self.check(rows)?;
        let v: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        let t =
            Tensor::<TtBackend, 1, Int>::from_data(TensorData::new(v, [rows.len()]), &self.device);
        t.clone().into_primitive().ensure_resident();
        Ok(t)
    }

    /// Each column's rows `indices` (1-D I32, on the set's device), selected on the card:
    /// `[indices.len(), w]` a column.
    pub fn batch(&self, indices: &Tensor<TtBackend, 1, Int>) -> Vec<Column> {
        self.columns
            .iter()
            .map(|c| match c {
                Column::Float(t) => Column::Float(t.clone().select(0, indices.clone())),
                Column::Int(t) => Column::Int(t.clone().select(0, indices.clone())),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The refusal gives bytes as bytes.
    #[test]
    fn a_set_over_half_of_the_free_gddr_is_refused_in_bytes() {
        assert!(within_half(500, 1000).is_ok());
        let e = within_half(501, 1000).unwrap_err().to_string();
        assert!(e.contains("501 bytes") && e.contains("1000 bytes"), "{e}");
        assert!(!e.contains("slots"), "{e}");
    }
}
