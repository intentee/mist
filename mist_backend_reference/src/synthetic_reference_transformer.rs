use std::slice;

use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
use mist_decoder_layout_fixtures::tiny_full_attention_decoder::tiny_full_attention_decoder;
use mist_decoder_layout_fixtures::tiny_hybrid_decoder::tiny_hybrid_decoder;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_f64_transformer::reference_tensor_values::ReferenceTensorValues;
use mist_f64_transformer::reference_transformer::ReferenceTransformer;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::reference_backend_error::ReferenceBackendError;

#[derive(Clone, Debug, PartialEq)]
pub struct SyntheticReferenceTransformer {
    pub transformer: ReferenceTransformer,
}

impl SyntheticReferenceTransformer {
    /// # Errors
    ///
    /// Returns the [`ReferenceBackendError`] when the synthetic layout or transformer fails to load.
    pub fn load(spec: SyntheticDecoderSpec) -> Result<Self, ReferenceBackendError> {
        let DecoderLayoutAndTensorSchemas {
            decoder_layout,
            tensor_schemas,
        } = spec
            .decoder_layout_and_tensor_schemas()
            .map_err(ReferenceBackendError::DecoderLayoutFixtures)?;
        let tensor_values = ReferenceTensorValues::read_synthetic_shard(&tensor_schemas)
            .map_err(ReferenceBackendError::ReferenceTransformer)?;
        let transformer = ReferenceTransformer::from_decoder_layout(&decoder_layout, tensor_values)
            .map_err(ReferenceBackendError::ReferenceTransformer)?;

        Ok(Self { transformer })
    }

    /// # Errors
    ///
    /// Returns the [`ReferenceBackendError`] when the tiny full-attention reference transformer fails to load.
    pub fn load_tiny_full_attention() -> Result<Self, ReferenceBackendError> {
        Self::load(tiny_full_attention_decoder())
    }

    /// # Errors
    ///
    /// Returns the [`ReferenceBackendError`] when the tiny hybrid reference transformer fails to load.
    pub fn load_tiny_hybrid() -> Result<Self, ReferenceBackendError> {
        Self::load(tiny_hybrid_decoder())
    }

    /// # Errors
    ///
    /// Returns the [`ReferenceBackendError`] when the altered synthetic shard cannot be written or loaded.
    pub fn load_tiny_untied_with_non_finite_embedding_row(
        token_id: usize,
    ) -> Result<Self, ReferenceBackendError> {
        let spec = SyntheticDecoderSpec {
            tied_lm_head: false,
            ..tiny_hybrid_decoder()
        };
        let DecoderLayoutAndTensorSchemas {
            decoder_layout,
            tensor_schemas,
        } = spec
            .decoder_layout_and_tensor_schemas()
            .map_err(ReferenceBackendError::DecoderLayoutFixtures)?;
        let hidden_size = usize::try_from(spec.hidden_size.get()).unwrap_or(0);
        let non_finite_row = Bf16Dtype.encode_from_f32(&vec![f32::NAN; hidden_size]);
        let contents = SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&tensor_schemas)
            .and_then(|contents| {
                contents.with_row_replaced(
                    &decoder_layout.embedding.tensor_name,
                    token_id,
                    &non_finite_row,
                )
            })
            .map_err(ReferenceBackendError::SyntheticSafetensorsShard)?;
        let written_shard =
            WrittenShard::write(&contents).map_err(ReferenceBackendError::WrittenShard)?;
        let tensor_values =
            ReferenceTensorValues::read(&tensor_schemas, slice::from_ref(&written_shard.path))
                .map_err(ReferenceBackendError::ReferenceTransformer)?;
        let transformer = ReferenceTransformer::from_decoder_layout(&decoder_layout, tensor_values)
            .map_err(ReferenceBackendError::ReferenceTransformer)?;

        Ok(Self { transformer })
    }
}
