use std::num::NonZeroU64;

use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::model_memory_footprint_error::ModelMemoryFootprintError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelMemoryFootprint {
    pub weight_bytes: u64,
    pub bytes_per_kv_page: NonZeroU64,
    pub recurrent_state_bytes_per_sequence: u64,
}

impl ModelMemoryFootprint {
    /// # Errors
    ///
    /// Returns the [`ModelMemoryFootprintError`] of an architecture whose layout, cache or state bytes cannot be derived or overflow, or [`ModelMemoryFootprintError::ZeroByteKvPage`] when it stores no KV bytes.
    pub fn new(
        architecture: &dyn ModelArchitecture,
        tokens_per_kv_page: NonZeroU64,
    ) -> Result<Self, ModelMemoryFootprintError> {
        let tokens_per_kv_page = tokens_per_kv_page.get();

        architecture
            .decoder_layout_and_tensor_schemas()
            .map_err(ModelMemoryFootprintError::DecoderLayoutAndTensorSchemasNotDerivable)
            .and_then(
                |DecoderLayoutAndTensorSchemas {
                     tensor_schemas: ConsumedAndIgnoredTensorSchemas { consumed, .. },
                     ..
                 }| {
                    consumed
                        .checked_total_storage_bytes()
                        .ok_or(ModelMemoryFootprintError::WeightBytesPastU64)
                },
            )
            .and_then(|weight_bytes| {
                architecture
                    .kv_cache_bytes_per_token()
                    .map_err(ModelMemoryFootprintError::KvCacheBytesPerTokenNotDerivable)
                    .and_then(|bytes_per_token| {
                        bytes_per_token.checked_mul(tokens_per_kv_page).ok_or(
                            ModelMemoryFootprintError::KvPageBytesPastU64 {
                                bytes_per_token,
                                tokens_per_kv_page,
                            },
                        )
                    })
                    .and_then(|bytes_per_kv_page| {
                        NonZeroU64::new(bytes_per_kv_page)
                            .ok_or(ModelMemoryFootprintError::ZeroByteKvPage)
                    })
                    .and_then(|bytes_per_kv_page| {
                        architecture
                            .recurrent_state_bytes_per_sequence()
                            .map_err(ModelMemoryFootprintError::RecurrentStateBytesPerSequenceNotDerivable)
                            .map(|recurrent_state_bytes_per_sequence| Self {
                                weight_bytes,
                                bytes_per_kv_page,
                                recurrent_state_bytes_per_sequence,
                            })
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
    use mist_model_architecture_qwen3_5::qwen3_5_layer_layout::Qwen3_5LayerLayout;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture_whose_tensor_sizes_exceed_u64::tiny_qwen3_5_architecture_whose_tensor_sizes_exceed_u64;
    use mist_model_variant::model_variant::ModelVariant;
    use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

    use super::ModelMemoryFootprint;
    use crate::model_memory_footprint_error::ModelMemoryFootprintError;

    fn tokens_per_kv_page() -> NonZeroU64 {
        NonZeroU64::new(64).unwrap()
    }

    #[test]
    fn qwen3_5_0_8b_footprint_has_the_expected_weight_and_cache_bytes() {
        assert_eq!(
            ModelMemoryFootprint::new(Qwen3_5_0_8b::default().architecture(), tokens_per_kv_page())
                .unwrap(),
            ModelMemoryFootprint {
                weight_bytes: 1_504_791_232,
                bytes_per_kv_page: NonZeroU64::new(786_432).unwrap(),
                recurrent_state_bytes_per_sequence: 20_201_472,
            }
        );
    }

    #[test]
    fn architecture_whose_footprint_overflows_is_rejected() {
        assert!(matches!(
            ModelMemoryFootprint::new(
                &tiny_qwen3_5_architecture_whose_tensor_sizes_exceed_u64(),
                tokens_per_kv_page()
            ),
            Err(ModelMemoryFootprintError::WeightBytesPastU64)
        ));
    }

    #[test]
    fn architecture_without_full_attention_layers_is_rejected() {
        let tiny = tiny_qwen3_5_architecture();
        let architecture = Qwen3_5Architecture {
            layer_layout: Qwen3_5LayerLayout {
                layer_count: 3,
                ..tiny.layer_layout
            },
            ..tiny
        };

        assert!(matches!(
            ModelMemoryFootprint::new(&architecture, tokens_per_kv_page()),
            Err(ModelMemoryFootprintError::ZeroByteKvPage)
        ));
    }
}
