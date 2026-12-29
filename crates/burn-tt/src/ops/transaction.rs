//! Burn's transactions: several tensors read back together.

use super::*;

pub fn tr_execute(
    transaction: TransactionPrimitive<TtBackend>,
) -> impl Future<Output = Result<TransactionPrimitiveData, ExecutionError>> + Send {
    async move {
        let mut data = TransactionPrimitiveData::default();
        for t in transaction.read_floats {
            data.read_floats.push(float::float_into_data(t).await?);
        }
        for t in transaction.read_ints {
            data.read_ints.push(int::int_into_data(t).await?);
        }
        for t in transaction.read_bools {
            data.read_bools.push(bool::bool_into_data(t).await?);
        }
        for t in transaction.read_qfloats {
            data.read_qfloats.push(quantized::q_into_data(t).await?);
        }
        Ok(data)
    }
}
