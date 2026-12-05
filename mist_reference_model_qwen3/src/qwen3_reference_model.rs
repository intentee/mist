use std::path::PathBuf;

use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;
use mist_reference_transformer::reference_tensor_values::ReferenceTensorValues;
use mist_reference_transformer::reference_transformer::ReferenceTransformer;
use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;

use crate::qwen3_reference_model_error::Qwen3ReferenceModelError;

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3ReferenceModel {
    pub transformer: ReferenceTransformer,
}

impl Qwen3ReferenceModel {
    /// # Errors
    ///
    /// Returns the [`Qwen3ReferenceModelError`] of an architecture without a decoder layout and tensor schemas, or of a checkpoint that cannot be loaded for it.
    pub fn load(
        architecture: &Qwen3Architecture,
        shard_paths: &[PathBuf],
    ) -> Result<Self, Qwen3ReferenceModelError> {
        Self::loaded_with_tensor_values(architecture, |tensor_schemas| {
            ReferenceTensorValues::read(tensor_schemas, shard_paths)
        })
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3ReferenceModelError`] of a synthetic checkpoint of the architecture that cannot be derived, generated, written or loaded.
    pub fn load_synthetic_shard(
        architecture: &Qwen3Architecture,
    ) -> Result<Self, Qwen3ReferenceModelError> {
        Self::loaded_with_tensor_values(architecture, ReferenceTensorValues::read_synthetic_shard)
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3ReferenceModelError`] of a tiny synthetic checkpoint that cannot be generated, written or loaded.
    pub fn load_tiny_synthetic_shard() -> Result<Self, Qwen3ReferenceModelError> {
        Self::load_synthetic_shard(&tiny_qwen3_architecture())
    }

    fn loaded_with_tensor_values(
        architecture: &Qwen3Architecture,
        tensor_values_of: impl FnOnce(
            &ConsumedAndIgnoredTensorSchemas,
        )
            -> Result<ReferenceTensorValues, ReferenceTransformerError>,
    ) -> Result<Self, Qwen3ReferenceModelError> {
        architecture
            .checked_decoder_layout_and_tensor_schemas()
            .ok_or(Qwen3ReferenceModelError::LayoutAndSchemasNotDerivable)
            .and_then(
                |DecoderLayoutAndTensorSchemas {
                     decoder_layout,
                     tensor_schemas,
                 }| {
                    tensor_values_of(&tensor_schemas)
                        .and_then(|tensor_values| {
                            ReferenceTransformer::from_decoder_layout(
                                &decoder_layout,
                                tensor_values,
                            )
                        })
                        .map_err(Qwen3ReferenceModelError::ReferenceTransformer)
                },
            )
            .map(|transformer| Self { transformer })
    }
}
