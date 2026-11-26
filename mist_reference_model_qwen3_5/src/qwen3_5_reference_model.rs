use std::path::PathBuf;
use std::slice;

use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_reference_transformer::reference_tensor_values::ReferenceTensorValues;
use mist_reference_transformer::reference_transformer::ReferenceTransformer;
use mist_safetensors_checkpoint::safetensors_tensor_entry::SafetensorsTensorEntry;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

use crate::qwen3_5_reference_model_error::Qwen3_5ReferenceModelError;

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3_5ReferenceModel {
    pub transformer: ReferenceTransformer,
}

impl Qwen3_5ReferenceModel {
    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a checkpoint that cannot be loaded for the architecture.
    pub fn load(
        architecture: &Qwen3_5Architecture,
        shard_paths: &[PathBuf],
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        ReferenceTensorValues::read(architecture, shard_paths)
            .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)
            .and_then(|tensor_values| {
                Self::decoder_layout(architecture).and_then(|decoder_layout| {
                    Self::from_tensor_values(&decoder_layout, tensor_values)
                })
            })
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a synthetic checkpoint of the architecture that cannot be generated, written or loaded.
    pub fn load_synthetic_shard(
        architecture: &Qwen3_5Architecture,
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        ReferenceTensorValues::read_synthetic_shard(architecture)
            .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)
            .and_then(|tensor_values| {
                Self::decoder_layout(architecture).and_then(|decoder_layout| {
                    Self::from_tensor_values(&decoder_layout, tensor_values)
                })
            })
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a tiny synthetic checkpoint that cannot be generated, written or loaded.
    pub fn load_tiny_synthetic_shard() -> Result<Self, Qwen3_5ReferenceModelError> {
        Self::load_synthetic_shard(&tiny_qwen3_5_architecture())
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a tiny untied synthetic checkpoint that cannot be generated, altered, written or loaded.
    pub fn load_tiny_untied_synthetic_shard_with_non_finite_embedding_row(
        token_id: usize,
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        let architecture = Qwen3_5Architecture {
            tied_embeddings: false,
            ..tiny_qwen3_5_architecture()
        };
        let mut contents = SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&architecture)
            .map_err(Qwen3_5ReferenceModelError::SyntheticShardNotGenerated)?;
        let embedding_name =
            Qwen3_5TensorName::EmbedTokens.checkpoint_name(&architecture.checkpoint_layout);
        let SafetensorsTensorEntry {
            data_offsets: [embedding_begin, _],
            ..
        } = contents
            .header
            .get(&embedding_name)
            .cloned()
            .ok_or(Qwen3_5ReferenceModelError::EmbeddingHeaderEntryMissing {
                name: embedding_name,
            })
            .and_then(|entry| {
                serde_json::from_value(entry)
                    .map_err(Qwen3_5ReferenceModelError::EmbeddingHeaderEntryUnparsable)
            })?;
        let non_finite_row = architecture
            .checkpoint_weight_dtypes
            .embedding
            .encode_from_f32(&vec![
                f32::NAN;
                Self::usize_dimension(architecture.hidden_size)?
            ]);
        let row_begin = Self::usize_dimension(embedding_begin)?
            .checked_add(
                token_id
                    .checked_mul(non_finite_row.len())
                    .ok_or(Qwen3_5ReferenceModelError::DimensionArithmeticOverflow)?,
            )
            .ok_or(Qwen3_5ReferenceModelError::DimensionArithmeticOverflow)?;

        contents
            .data
            .get_mut(row_begin..row_begin.saturating_add(non_finite_row.len()))
            .ok_or(Qwen3_5ReferenceModelError::EmbeddingRowOutsideShardData { token_id })?
            .copy_from_slice(&non_finite_row);

        WrittenShard::write(&contents)
            .map_err(Qwen3_5ReferenceModelError::SyntheticShardNotWritten)
            .and_then(|WrittenShard { path, .. }| Self::load(&architecture, slice::from_ref(&path)))
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ReferenceModelError`] of a base checkpoint or adapter that cannot be loaded, or of an adapter whose targets are not projections of the decoder.
    pub fn load_with_lora_adapter(
        architecture: &Qwen3_5Architecture,
        shard_paths: &[PathBuf],
        lora_adapter_layout: &LoraAdapterLayout,
        adapter_shard_paths: &[PathBuf],
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        let mut tensor_values = ReferenceTensorValues::read(architecture, shard_paths)
            .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)?;
        let ReferenceTensorValues {
            values: adapter_values,
        } = ReferenceTensorValues::read(lora_adapter_layout, adapter_shard_paths)
            .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)?;

        tensor_values.values.extend(adapter_values);

        Self::decoder_layout(architecture)
            .and_then(|decoder_layout| {
                lora_adapter_layout
                    .adapted_decoder_layout(decoder_layout)
                    .map_err(Qwen3_5ReferenceModelError::LoraAdapterNotApplicable)
            })
            .and_then(|decoder_layout| Self::from_tensor_values(&decoder_layout, tensor_values))
    }

    fn from_tensor_values(
        decoder_layout: &DecoderLayout,
        tensor_values: ReferenceTensorValues,
    ) -> Result<Self, Qwen3_5ReferenceModelError> {
        ReferenceTransformer::from_decoder_layout(decoder_layout, tensor_values)
            .map_err(Qwen3_5ReferenceModelError::ReferenceTransformer)
            .map(|transformer| Self { transformer })
    }

    fn decoder_layout(
        architecture: &Qwen3_5Architecture,
    ) -> Result<DecoderLayout, Qwen3_5ReferenceModelError> {
        architecture
            .checked_decoder_layout()
            .ok_or(Qwen3_5ReferenceModelError::DecoderLayoutNotDerivable)
    }

    fn usize_dimension(dimension: u64) -> Result<usize, Qwen3_5ReferenceModelError> {
        usize::try_from(dimension).map_err(Qwen3_5ReferenceModelError::DimensionExceedsUsize)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;
    use std::num::NonZeroUsize;
    use std::slice;

    use mist_dtype_f32::f32_dtype::F32Dtype;
    use mist_lora_adapter::lora_adapter_error::LoraAdapterError;
    use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
    use mist_lora_adapter::lora_target::LoraTarget;
    use mist_model_architecture_qwen3_5::qwen3_5_layer_stack::Qwen3_5LayerStack;
    use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
    use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
    use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;
    use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
    use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

    use super::Qwen3_5ReferenceModel;
    use crate::qwen3_5_reference_model_error::Qwen3_5ReferenceModelError;

    fn gate_projection_adapter(alpha: f64, base_tensor_name: String) -> LoraAdapterLayout {
        let architecture = tiny_qwen3_5_architecture();

        LoraAdapterLayout {
            rank: NonZeroU16::MIN.saturating_add(1),
            alpha,
            dtype: &F32Dtype,
            targets: vec![LoraTarget {
                adapter_module_name: "layers.0.mlp.gate_proj".to_owned(),
                base_tensor_name,
                input_features: NonZeroUsize::new(
                    usize::try_from(architecture.hidden_size).unwrap(),
                )
                .unwrap(),
                output_features: NonZeroUsize::new(
                    usize::try_from(architecture.intermediate_size).unwrap(),
                )
                .unwrap(),
            }],
        }
    }

    fn gate_projection_name() -> String {
        Qwen3_5TensorName::Layer {
            stack: Qwen3_5LayerStack::LanguageModel,
            layer_index: 0,
            tensor: Qwen3_5LayerTensor::MlpGateProj,
        }
        .checkpoint_name(&tiny_qwen3_5_architecture().checkpoint_layout)
    }

    fn load_with_adapter(
        lora_adapter_layout: &LoraAdapterLayout,
    ) -> Result<Qwen3_5ReferenceModel, Qwen3_5ReferenceModelError> {
        let architecture = tiny_qwen3_5_architecture();
        let base_shard = WrittenShard::write(
            &SyntheticSafetensorsShard { seed: 1 }
                .generate_contents(&architecture)
                .unwrap(),
        )
        .unwrap();
        let adapter_shard = WrittenShard::write(
            &SyntheticSafetensorsShard { seed: 2 }
                .generate_contents(lora_adapter_layout)
                .unwrap(),
        )
        .unwrap();

        Qwen3_5ReferenceModel::load_with_lora_adapter(
            &architecture,
            slice::from_ref(&base_shard.path),
            lora_adapter_layout,
            slice::from_ref(&adapter_shard.path),
        )
    }

    #[test]
    fn adapter_scaled_to_zero_loads_the_base_model() {
        assert_eq!(
            load_with_adapter(&gate_projection_adapter(0.0, gate_projection_name())).unwrap(),
            Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap()
        );
    }

    #[test]
    fn merged_adapter_changes_the_logits() {
        assert_ne!(
            load_with_adapter(&gate_projection_adapter(2.0, gate_projection_name()))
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
    fn adapter_targeting_a_tensor_outside_the_checkpoint_is_rejected() {
        assert!(matches!(
            load_with_adapter(&gate_projection_adapter(2.0, "absent.weight".to_owned())),
            Err(Qwen3_5ReferenceModelError::LoraAdapterNotApplicable(
                LoraAdapterError::TargetWithoutProjection { base_tensor_name }
            )) if base_tensor_name == "absent.weight"
        ));
    }

    #[test]
    fn logits_of_a_prefix_ignore_later_tokens() {
        let model = Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap();
        let prefix = model.transformer.logits_per_position(&[3, 7]).unwrap();
        let extended = model.transformer.logits_per_position(&[3, 7, 11]).unwrap();

        assert_eq!(prefix.as_slice(), extended.get(..2).unwrap());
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
