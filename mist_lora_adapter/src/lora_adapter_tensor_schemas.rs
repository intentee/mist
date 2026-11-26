use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::low_rank_adaptation::LowRankAdaptation;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_dtype::dtype::Dtype;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

pub struct LoraAdapterTensorSchemas<'decoder> {
    pub adapted_decoder_layout: &'decoder DecoderLayout,
    pub dtype: &'static dyn Dtype,
}

impl CheckpointTensorSchemas for LoraAdapterTensorSchemas<'_> {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema> {
        Some(TensorSchema {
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
                             },
                         adaptation,
                         ..
                     }| match adaptation {
                        ProjectionAdaptation::LowRank(low_rank_adaptation) => {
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
                                    vec![rank, u64::from(input_width.get())],
                                    self.dtype,
                                ),
                                TensorSchemaEntry::new(
                                    up_tensor_name.clone(),
                                    vec![u64::from(output_width.get()), rank],
                                    self.dtype,
                                ),
                            ]
                        }
                        ProjectionAdaptation::Unadapted => Vec::new(),
                    },
                )
                .collect(),
        })
    }

    fn checked_ignored_tensor_schema(&self) -> Option<TensorSchema> {
        Some(TensorSchema {
            entries: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_decoder_layout::decoder_layout::DecoderLayout;
    use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
    use mist_dtype_f32::f32_dtype::F32Dtype;
    use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
    use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
    use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

    use super::LoraAdapterTensorSchemas;
    use crate::lora_adapter_layout::LoraAdapterLayout;

    fn decoder_layout_with_its_first_gate_adapted() -> DecoderLayout {
        let lora_adapter_layout =
            LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), 4.0, &F32Dtype);

        tiny_qwen3_5_architecture()
            .checked_decoder_layout_with_adaptations(&|layer_index, tensor| {
                if layer_index == 0 && tensor == Qwen3_5LayerTensor::MlpGateProj {
                    lora_adapter_layout.adaptation_of_module("layers.0.mlp.gate_proj")
                } else {
                    ProjectionAdaptation::Unadapted
                }
            })
            .unwrap()
    }

    #[test]
    fn consumed_schema_lists_both_factors_of_every_adapted_projection_only() {
        assert_eq!(
            LoraAdapterTensorSchemas {
                adapted_decoder_layout: &decoder_layout_with_its_first_gate_adapted(),
                dtype: &F32Dtype,
            }
            .checked_consumed_tensor_schema()
            .unwrap()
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
            LoraAdapterTensorSchemas {
                adapted_decoder_layout: &decoder_layout_with_its_first_gate_adapted(),
                dtype: &F32Dtype,
            }
            .checked_ignored_tensor_schema()
            .unwrap()
            .entries
            .is_empty()
        );
    }
}
