use std::path::PathBuf;

use mist_dtype::dtype::Dtype;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::clef_error::ClefError;

pub struct ClefOutputEmbeddings {
    bytes: Vec<u8>,
    dtype: &'static dyn Dtype,
    row_byte_length: usize,
}

impl ClefOutputEmbeddings {
    /// # Errors
    ///
    /// Returns the [`ClefError`] of a backbone checkpoint that does not hold the architecture's output embeddings.
    pub fn read(
        architecture: &Qwen3_5Architecture,
        shard_paths: &[PathBuf],
    ) -> Result<Self, ClefError> {
        let name = Qwen3_5TensorName::LmHead.checkpoint_name(&architecture.checkpoint_layout);
        let tensor_missing = ClefError::OutputEmbeddingTensorMissing { name: name.clone() };

        ValidatedSafetensorsCheckpoint::read_headers_and_validate(architecture, shard_paths)
            .map_err(ClefError::OutputEmbeddingsNotLoadable)
            .and_then(|ValidatedSafetensorsCheckpoint { tensors }| {
                tensors
                    .into_iter()
                    .find(|LocatedTensor { schema_entry, .. }| schema_entry.name == name)
                    .ok_or(tensor_missing)
            })
            .and_then(|located_tensor| {
                let dtype = located_tensor.schema_entry.dtype;

                dtype
                    .checked_storage_bytes(architecture.hidden_size)
                    .ok_or(ClefError::OutputEmbeddingRowByteLengthOverflow)
                    .and_then(|row_bytes| {
                        usize::try_from(row_bytes).map_err(ClefError::HiddenSizeExceedsUsize)
                    })
                    .and_then(|row_byte_length| {
                        located_tensor
                            .read_bytes()
                            .map_err(ClefError::OutputEmbeddingsNotLoadable)
                            .map(|bytes| Self {
                                bytes,
                                dtype,
                                row_byte_length,
                            })
                    })
            })
    }

    /// # Errors
    ///
    /// Returns [`ClefError::OutputEmbeddingRowMissing`] when the output embeddings hold no row for the token.
    pub fn row(&self, token_id: u32) -> Result<Vec<f64>, ClefError> {
        usize::try_from(token_id)
            .map_err(ClefError::TokenIdExceedsUsize)
            .and_then(|row_index| {
                row_index
                    .checked_mul(self.row_byte_length)
                    .and_then(|row_start| {
                        row_start
                            .checked_add(self.row_byte_length)
                            .and_then(|row_end| self.bytes.get(row_start..row_end))
                    })
                    .and_then(|row_bytes| self.dtype.decode_to_f64(row_bytes))
                    .ok_or(ClefError::OutputEmbeddingRowMissing { token_id })
            })
    }
}
