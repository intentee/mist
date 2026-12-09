use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::low_rank_adaptation::LowRankAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::projection_weights::ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::unquantized_projection_weights::UnquantizedProjectionWeights;

use crate::lora_adapter_layout::LoraAdapterLayout;

pub struct LoraAdaptedDecoder<'layout> {
    pub lora_adapter_layout: &'layout LoraAdapterLayout,
    pub adapted_decoder_layout: &'layout DecoderLayout,
}

impl LoraAdaptedDecoder<'_> {
    #[must_use]
    pub fn adapter_tensor_schemas(&self) -> ConsumedAndIgnoredTensorSchemas {
        ConsumedAndIgnoredTensorSchemas {
            consumed: TensorSchema {
                entries: self
                    .adapted_decoder_layout
                    .projections()
                    .into_iter()
                    .flat_map(
                        |ProjectionLayout {
                             shape:
                                 ProjectionShape {
                                     input_width,
                                     output_width,
                                     ..
                                 },
                             weights,
                         }| match weights {
                            ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                                adaptation: ProjectionAdaptation::LowRank(low_rank_adaptation),
                                ..
                            }) => {
                                let LowRankAdaptation {
                                    down_tensor_name,
                                    up_tensor_name,
                                    rank,
                                    ..
                                } = low_rank_adaptation.as_ref();
                                let rank = u64::from(rank.get());

                                vec![
                                    TensorSchemaEntry::new(
                                        down_tensor_name.clone(),
                                        vec![rank, u64::from(input_width.columns().get())],
                                        self.lora_adapter_layout.dtype,
                                    ),
                                    TensorSchemaEntry::new(
                                        up_tensor_name.clone(),
                                        vec![u64::from(output_width.get()), rank],
                                        self.lora_adapter_layout.dtype,
                                    ),
                                ]
                            }
                            ProjectionWeights::Fp8E4m3PerOutputChannel(_)
                            | ProjectionWeights::Nvfp4(_)
                            | ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                                adaptation: ProjectionAdaptation::Unadapted,
                                ..
                            }) => Vec::new(),
                        },
                    )
                    .collect(),
            },
            ignored: TensorSchema {
                entries: Vec::new(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_dtype_f32::f32_dtype::F32Dtype;
    use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
    use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
    use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
    use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;

    use super::LoraAdaptedDecoder;
    use crate::lora_adapter_layout::LoraAdapterLayout;

    const LORA_ADAPTER_LAYOUT: LoraAdapterLayout = LoraAdapterLayout {
        rank: NonZeroU32::MIN.saturating_add(1),
        scale: 2.0,
        dtype: &F32Dtype,
    };

    fn decoder_layout_with_its_first_gate_adapted() -> DecoderLayout {
        tiny_qwen3_5_architecture()
            .adapted_decoder_layout_and_tensor_schemas(&|layer_index, tensor| {
                if layer_index == 0 && tensor == Qwen3_5LayerTensor::MlpGateProj {
                    ProjectionAdaptation::LowRank(Box::new(
                        LORA_ADAPTER_LAYOUT.low_rank_adaptation_of_module("layers.0.mlp.gate_proj"),
                    ))
                } else {
                    ProjectionAdaptation::Unadapted
                }
            })
            .unwrap()
            .decoder_layout
    }

    #[test]
    fn adapter_consumes_exactly_the_factors_of_its_adapted_projections() {
        assert_eq!(
            LoraAdaptedDecoder {
                lora_adapter_layout: &LORA_ADAPTER_LAYOUT,
                adapted_decoder_layout: &decoder_layout_with_its_first_gate_adapted(),
            }
            .adapter_tensor_schemas()
            .consumed
            .entries
            .into_iter()
            .map(|TensorSchemaEntry { name, shape, .. }| [name, format!("{shape:?}")])
            .collect::<Vec<[String; 2]>>(),
            vec![
                [
                    "layers.0.mlp.gate_proj.lora_A.weight".to_owned(),
                    "[2, 8]".to_owned()
                ],
                [
                    "layers.0.mlp.gate_proj.lora_B.weight".to_owned(),
                    "[16, 2]".to_owned()
                ],
            ]
        );
    }

    #[test]
    fn adapter_ignores_no_tensor() {
        assert!(
            LoraAdaptedDecoder {
                lora_adapter_layout: &LORA_ADAPTER_LAYOUT,
                adapted_decoder_layout: &decoder_layout_with_its_first_gate_adapted(),
            }
            .adapter_tensor_schemas()
            .ignored
            .entries
            .is_empty()
        );
    }
}
