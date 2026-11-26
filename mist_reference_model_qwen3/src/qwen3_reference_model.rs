use std::path::PathBuf;

use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;
use mist_reference_transformer::reference_tensor_values::ReferenceTensorValues;
use mist_reference_transformer::reference_transformer::ReferenceTransformer;

use crate::qwen3_reference_model_error::Qwen3ReferenceModelError;

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3ReferenceModel {
    pub transformer: ReferenceTransformer,
}

impl Qwen3ReferenceModel {
    /// # Errors
    ///
    /// Returns the [`Qwen3ReferenceModelError`] of a checkpoint that cannot be loaded for the architecture.
    pub fn load(
        architecture: &Qwen3Architecture,
        shard_paths: &[PathBuf],
    ) -> Result<Self, Qwen3ReferenceModelError> {
        ReferenceTensorValues::read(architecture, shard_paths)
            .map_err(Qwen3ReferenceModelError::ReferenceTransformer)
            .and_then(|tensor_values| Self::from_tensor_values(architecture, tensor_values))
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3ReferenceModelError`] of a synthetic checkpoint of the architecture that cannot be generated, written or loaded.
    pub fn load_synthetic_shard(
        architecture: &Qwen3Architecture,
    ) -> Result<Self, Qwen3ReferenceModelError> {
        ReferenceTensorValues::read_synthetic_shard(architecture)
            .map_err(Qwen3ReferenceModelError::ReferenceTransformer)
            .and_then(|tensor_values| Self::from_tensor_values(architecture, tensor_values))
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3ReferenceModelError`] of a tiny synthetic checkpoint that cannot be generated, written or loaded.
    pub fn load_tiny_synthetic_shard() -> Result<Self, Qwen3ReferenceModelError> {
        Self::load_synthetic_shard(&tiny_qwen3_architecture())
    }

    fn from_tensor_values(
        architecture: &Qwen3Architecture,
        tensor_values: ReferenceTensorValues,
    ) -> Result<Self, Qwen3ReferenceModelError> {
        architecture
            .checked_decoder_layout()
            .ok_or(Qwen3ReferenceModelError::DecoderLayoutNotDerivable)
            .and_then(|decoder_layout| {
                ReferenceTransformer::from_decoder_layout(&decoder_layout, tensor_values)
                    .map_err(Qwen3ReferenceModelError::ReferenceTransformer)
            })
            .map(|transformer| Self { transformer })
    }
}
