//! Burn's quantized tensor ops: placement only, their data is refused.

use super::*;

pub fn q_device(tensor: &QuantizedTensor<TtBackend>) -> Device<TtBackend> {
    tensor.device
}

pub fn q_to_device(
    tensor: QuantizedTensor<TtBackend>,
    device: &Device<TtBackend>,
) -> QuantizedTensor<TtBackend> {
    TtQTensor {
        shape: tensor.shape,
        scheme: tensor.scheme,
        device: *device,
    }
}

pub fn q_into_data(
    tensor: QuantizedTensor<TtBackend>,
) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
    async move {
        Err(ExecutionError::WithContext {
            reason: format!("unsupported operation q_into_data: {}", context(&tensor)),
        })
    }
}
