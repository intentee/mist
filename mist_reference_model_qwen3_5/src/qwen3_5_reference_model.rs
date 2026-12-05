use std::path::PathBuf;
use std::slice;

use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_lora_adapter::lora_adapter_tensor_schemas::LoraAdapterTensorSchemas;
use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_reference_transformer::reference_tensor_values::ReferenceTensorValues;
use mist_reference_transformer::reference_transformer::ReferenceTransformer;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;

use crate::qwen3_5_reference_model_error::Qwen3_5ReferenceModelError;

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3_5ReferenceModel {
    pub transformer: ReferenceTransformer,
}

impl Qwen3_5ReferenceModel {
    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of an architecture without a decoder layout and tensor schemas, or of a checkpoint that cannot be loaded for it.
    pub fn load(
        architecture: &Qwen3_5Architecture,
        shard_paths: &[PathBuf],
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        Self::decoder_layout_and_tensor_schemas(architecture)
            .and_then(|derived| Self::load_derived(&derived, shard_paths))
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a synthetic checkpoint of the architecture that cannot be derived, generated, written or loaded.
    pub fn load_synthetic_shard(
        architecture: &Qwen3_5Architecture,
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        Self::decoder_layout_and_tensor_schemas(architecture).and_then(
            |DecoderLayoutAndTensorSchemas {
                 decoder_layout,
                 tensor_schemas,
             }| {
                ReferenceTensorValues::read_synthetic_shard(&tensor_schemas)
                    .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)
                    .and_then(|tensor_values| {
                        Self::from_tensor_values(&decoder_layout, tensor_values)
                    })
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a tiny synthetic checkpoint that cannot be generated, written or loaded.
    pub fn load_tiny_synthetic_shard() -> Result<Self, Qwen3_5ReferenceModelError> {
        Self::load_synthetic_shard(&tiny_qwen3_5_architecture())
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a tiny untied synthetic checkpoint that cannot be derived, generated, altered, written or loaded.
    pub fn load_tiny_untied_synthetic_shard_with_non_finite_embedding_row(
        token_id: usize,
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        let architecture = Qwen3_5Architecture {
            lm_head: Qwen3_5LmHead::Untied,
            ..tiny_qwen3_5_architecture()
        };
        let derived = Self::decoder_layout_and_tensor_schemas(&architecture)?;
        let non_finite_row = derived
            .decoder_layout
            .embedding
            .dtype
            .dtype()
            .encode_from_f32(&vec![
                f32::NAN;
                Self::usize_dimension(architecture.hidden_size)?
            ]);
        let contents = SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&derived.tensor_schemas)
            .and_then(|contents| {
                contents.with_row_replaced(
                    &derived.decoder_layout.embedding.tensor_name,
                    token_id,
                    &non_finite_row,
                )
            })
            .map_err(Qwen3_5ReferenceModelError::SyntheticShardNotGenerated)?;

        WrittenShard::write(&contents)
            .map_err(Qwen3_5ReferenceModelError::SyntheticShardNotWritten)
            .and_then(|WrittenShard { path, .. }| {
                Self::load_derived(&derived, slice::from_ref(&path))
            })
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a base checkpoint or adapter that cannot be loaded for the adapted decoder.
    pub fn load_with_lora_adapter(
        backbone_tensor_schemas: &ConsumedAndIgnoredTensorSchemas,
        shard_paths: &[PathBuf],
        lora_adapter_tensor_schemas: &LoraAdapterTensorSchemas,
        adapter_shard_paths: &[PathBuf],
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            backbone_tensor_schemas,
            shard_paths,
        )
        .map_err(Qwen3_5ReferenceModelError::BackboneCheckpointNotValidated)
        .and_then(|backbone_checkpoint| {
            ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                &lora_adapter_tensor_schemas.tensor_schemas(),
                adapter_shard_paths,
            )
            .map_err(Qwen3_5ReferenceModelError::LoraAdapterCheckpointNotValidated)
            .and_then(|adapter_checkpoint| {
                backbone_checkpoint
                    .joined(adapter_checkpoint)
                    .map_err(Qwen3_5ReferenceModelError::LoraAdapterNotJoinedToBackbone)
            })
        })
        .and_then(|adapted_checkpoint| {
            ReferenceTensorValues::of_checkpoint(adapted_checkpoint)
                .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)
        })
        .and_then(|tensor_values| {
            Self::from_tensor_values(
                lora_adapter_tensor_schemas.adapted_decoder_layout,
                tensor_values,
            )
        })
    }

    fn from_tensor_values(
        decoder_layout: &DecoderLayout,
        tensor_values: ReferenceTensorValues,
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        ReferenceTransformer::from_decoder_layout(decoder_layout, tensor_values)
            .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)
            .map(|transformer| Self { transformer })
    }

    fn load_derived(
        DecoderLayoutAndTensorSchemas {
            decoder_layout,
            tensor_schemas,
        }: &DecoderLayoutAndTensorSchemas,
        shard_paths: &[PathBuf],
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        ReferenceTensorValues::read(tensor_schemas, shard_paths)
            .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)
            .and_then(|tensor_values| Self::from_tensor_values(decoder_layout, tensor_values))
    }

    fn decoder_layout_and_tensor_schemas(
        architecture: &Qwen3_5Architecture,
    ) -> Result<DecoderLayoutAndTensorSchemas, Qwen3_5ReferenceModelError> {
        architecture
            .checked_decoder_layout_and_tensor_schemas()
            .ok_or(Qwen3_5ReferenceModelError::LayoutAndSchemasNotDerivable)
    }

    fn usize_dimension(dimension: u64) -> Result<usize, Qwen3_5ReferenceModelError> {
        usize::try_from(dimension).map_err(Qwen3_5ReferenceModelError::DimensionExceedsUsize)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::slice;

    use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
    use mist_dtype_f32::f32_dtype::F32Dtype;
    use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
    use mist_lora_adapter::lora_adapter_tensor_schemas::LoraAdapterTensorSchemas;
    use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
    use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
    use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
    use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
    use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;
    use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
    use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

    use super::Qwen3_5ReferenceModel;
    use crate::qwen3_5_reference_model_error::Qwen3_5ReferenceModelError;

    fn layout_and_schemas_with_the_first_gate_adapted(
        lora_adapter_layout: &LoraAdapterLayout,
    ) -> DecoderLayoutAndTensorSchemas {
        tiny_qwen3_5_architecture()
            .checked_adapted_decoder_layout_and_tensor_schemas(&|layer_index, tensor| {
                if layer_index == 0 && tensor == Qwen3_5LayerTensor::MlpGateProj {
                    ProjectionAdaptation::LowRank(Box::new(
                        lora_adapter_layout.low_rank_adaptation_of_module("layers.0.mlp.gate_proj"),
                    ))
                } else {
                    ProjectionAdaptation::Unadapted
                }
            })
            .unwrap()
    }

    fn load_with_adapter(alpha: f64) -> Result<Qwen3_5ReferenceModel, Qwen3_5ReferenceModelError> {
        let lora_adapter_layout =
            LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), alpha, &F32Dtype);
        let DecoderLayoutAndTensorSchemas {
            decoder_layout: adapted_decoder_layout,
            tensor_schemas: backbone_tensor_schemas,
        } = layout_and_schemas_with_the_first_gate_adapted(&lora_adapter_layout);
        let lora_adapter_tensor_schemas = LoraAdapterTensorSchemas {
            lora_adapter_layout: &lora_adapter_layout,
            adapted_decoder_layout: &adapted_decoder_layout,
        };
        let base_shard = WrittenShard::write(
            &SyntheticSafetensorsShard { seed: 1 }
                .generate_contents(&backbone_tensor_schemas)
                .unwrap(),
        )
        .unwrap();
        let adapter_shard = WrittenShard::write(
            &SyntheticSafetensorsShard { seed: 2 }
                .generate_contents(&lora_adapter_tensor_schemas.tensor_schemas())
                .unwrap(),
        )
        .unwrap();

        Qwen3_5ReferenceModel::load_with_lora_adapter(
            &backbone_tensor_schemas,
            slice::from_ref(&base_shard.path),
            &lora_adapter_tensor_schemas,
            slice::from_ref(&adapter_shard.path),
        )
    }

    #[test]
    fn adapter_scaled_to_zero_loads_the_base_model() {
        assert_eq!(
            load_with_adapter(0.0).unwrap(),
            Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap()
        );
    }

    #[test]
    fn merged_adapter_changes_the_logits() {
        assert_ne!(
            load_with_adapter(2.0)
                .unwrap()
                .transformer
                .logits_per_position(&[3, 7])
                .unwrap(),
            Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
                .unwrap()
                .transformer
                .logits_per_position(&[3, 7])
                .unwrap()
        );
    }

    #[test]
    fn logits_of_a_prefix_ignore_later_tokens() {
        let model = Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap();
        let prefix = model.transformer.logits_per_position(&[3, 7]).unwrap();
        let extended = model.transformer.logits_per_position(&[3, 7, 11]).unwrap();

        assert_eq!(prefix.as_slice(), extended.get(..2).unwrap());
    }

    #[test]
    fn synthetic_checkpoint_with_fp8_e4m3_activation_quantization_is_rejected() {
        assert!(matches!(
            Qwen3_5ReferenceModel::load_synthetic_shard(&tiny_fp8_qwen3_5_architecture()),
            Err(Qwen3_5ReferenceModelError::ReferenceTransformer(
                ReferenceTransformerError::Fp8E4m3ActivationQuantizationUnsupported { .. }
            ))
        ));
    }

    #[test]
    fn synthetic_checkpoint_with_nvfp4_activation_quantization_is_rejected() {
        assert!(matches!(
            Qwen3_5ReferenceModel::load_synthetic_shard(&tiny_nvfp4_qwen3_5_architecture()),
            Err(Qwen3_5ReferenceModelError::ReferenceTransformer(
                ReferenceTransformerError::Nvfp4ActivationQuantizationUnsupported { .. }
            ))
        ));
    }

    #[test]
    fn token_id_outside_the_embedding_is_rejected() {
        assert!(matches!(
            Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
                .unwrap()
                .transformer
                .logits_per_position(&[32]),
            Err(ReferenceTransformerError::TokenIdOutsideEmbedding {
                token_id: 32,
                embedding_row_count: 32,
            })
        ));
    }
}
