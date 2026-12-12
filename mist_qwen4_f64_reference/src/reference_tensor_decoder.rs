use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;

/// Decodes scalar, vector, and raw byte tensors from a Qwen4 safetensors checkpoint.
pub struct ReferenceTensorDecoder;

impl ReferenceTensorDecoder {
    pub fn decode_bf16_vector(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
        expected_len: usize,
    ) -> Result<Vec<f64>, Qwen4F64ReferenceError> {
        let raw = Self::read_bytes(checkpoint, name)?;
        let (chunks, remainder) = raw.as_chunks::<2>();
        if !remainder.is_empty() || chunks.len() != expected_len {
            return Err(Qwen4F64ReferenceError::InvalidTensor {
                name: name.to_owned(),
                reason: "BF16 tensor element count mismatch",
            });
        }

        Ok(chunks
            .iter()
            .map(|&bytes| f64::from(Bf16Dtype::value_of_bits(u16::from_le_bytes(bytes))))
            .collect())
    }

    pub fn decode_f32_scalar(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
    ) -> Result<f64, Qwen4F64ReferenceError> {
        let values = Self::decode_f32_vector(checkpoint, name, 1)?;

        values
            .first()
            .copied()
            .ok_or_else(|| Qwen4F64ReferenceError::InvalidTensor {
                name: name.to_owned(),
                reason: "empty F32 scalar tensor",
            })
    }

    pub fn decode_f32_vector(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
        expected_len: usize,
    ) -> Result<Vec<f64>, Qwen4F64ReferenceError> {
        let raw = Self::read_bytes(checkpoint, name)?;
        let (chunks, remainder) = raw.as_chunks::<4>();
        if !remainder.is_empty() || chunks.len() != expected_len {
            return Err(Qwen4F64ReferenceError::InvalidTensor {
                name: name.to_owned(),
                reason: "F32 tensor element count mismatch",
            });
        }

        Ok(chunks
            .iter()
            .map(|&bytes| f64::from(f32::from_le_bytes(bytes)))
            .collect())
    }

    pub fn decode_i64_vector(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
    ) -> Result<Vec<i64>, Qwen4F64ReferenceError> {
        let raw = Self::read_bytes(checkpoint, name)?;
        let (chunks, remainder) = raw.as_chunks::<8>();
        if !remainder.is_empty() {
            return Err(Qwen4F64ReferenceError::InvalidTensor {
                name: name.to_owned(),
                reason: "I64 tensor byte length is not a multiple of 8",
            });
        }

        Ok(chunks
            .iter()
            .map(|&bytes| i64::from_le_bytes(bytes))
            .collect())
    }

    pub fn read_bytes(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
    ) -> Result<Vec<u8>, Qwen4F64ReferenceError> {
        checkpoint
            .tensor(name)
            .and_then(LocatedTensor::read_bytes)
            .map_err(
                |source| Qwen4F64ReferenceError::CheckpointTensorUnreadable {
                    name: name.to_owned(),
                    source: Box::new(source),
                },
            )
    }
}
