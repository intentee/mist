use std::collections::BTreeSet;
use std::num::NonZeroU16;
use std::num::NonZeroU32;

use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::low_rank_adaptation::LowRankAdaptation;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_dtype::dtype::Dtype;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::lora_adapter_error::LoraAdapterError;
use crate::lora_target::LoraTarget;

#[derive(Clone, Debug)]
pub struct LoraAdapterLayout {
    pub rank: NonZeroU16,
    pub alpha: f64,
    pub dtype: &'static dyn Dtype,
    pub targets: Vec<LoraTarget>,
}

impl LoraAdapterLayout {
    /// # Errors
    ///
    /// Returns the [`LoraAdapterError`] of a target whose projection is missing from the decoder or has another shape.
    pub fn adapted_decoder_layout(
        &self,
        decoder_layout: DecoderLayout,
    ) -> Result<DecoderLayout, LoraAdapterError> {
        let rank = NonZeroU32::from(self.rank);
        let scale = self.alpha / f64::from(self.rank.get());
        let mut adapted_tensor_names = BTreeSet::new();
        let mut shape_mismatches = Vec::new();
        let adapted_layout =
            decoder_layout.map_projections(&mut |projection| match self.targets.iter().find(
                |LoraTarget {
                     base_tensor_name, ..
                 }| *base_tensor_name == projection.tensor_name,
            ) {
                Some(target) => {
                    adapted_tensor_names.insert(target.base_tensor_name.clone());

                    if !target.matches_shape(projection.shape) {
                        shape_mismatches.push(LoraAdapterError::TargetShapeMismatch {
                            base_tensor_name: target.base_tensor_name.clone(),
                            input_features: target.input_features,
                            output_features: target.output_features,
                            projection_shape: projection.shape,
                        });
                    }

                    ProjectionLayout {
                        adaptation: ProjectionAdaptation::LowRank(Box::new(LowRankAdaptation {
                            down_tensor_name: target.lora_a_tensor_name(),
                            up_tensor_name: target.lora_b_tensor_name(),
                            rank,
                            scale,
                        })),
                        ..projection
                    }
                }
                None => projection,
            });

        shape_mismatches.into_iter().next().map_or_else(
            || {
                self.targets
                    .iter()
                    .find(
                        |LoraTarget {
                             base_tensor_name, ..
                         }| {
                            !adapted_tensor_names.contains(base_tensor_name)
                        },
                    )
                    .map_or(
                        Ok(adapted_layout),
                        |LoraTarget {
                             base_tensor_name, ..
                         }| {
                            Err(LoraAdapterError::TargetWithoutProjection {
                                base_tensor_name: base_tensor_name.clone(),
                            })
                        },
                    )
            },
            Err,
        )
    }
}

impl CheckpointTensorSchemas for LoraAdapterLayout {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema> {
        let rank = u64::from(self.rank.get());

        Some(TensorSchema {
            entries: self
                .targets
                .iter()
                .flat_map(|target| {
                    [
                        TensorSchemaEntry::new(
                            target.lora_a_tensor_name(),
                            vec![rank, target.input_features.get() as u64],
                            self.dtype,
                        ),
                        TensorSchemaEntry::new(
                            target.lora_b_tensor_name(),
                            vec![target.output_features.get() as u64, rank],
                            self.dtype,
                        ),
                    ]
                })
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
    use std::num::NonZeroU16;
    use std::num::NonZeroU32;
    use std::num::NonZeroUsize;

    use mist_decoder_layout::decoder_layer_layout::DecoderLayerLayout;
    use mist_decoder_layout::decoder_layout::DecoderLayout;
    use mist_decoder_layout::low_rank_adaptation::LowRankAdaptation;
    use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
    use mist_decoder_layout::projection_layout::ProjectionLayout;
    use mist_decoder_layout::projection_shape::ProjectionShape;
    use mist_decoder_layout::swiglu_mlp_layout::SwigluMlpLayout;
    use mist_dtype_f32::f32_dtype::F32Dtype;
    use mist_model_architecture::model_architecture::ModelArchitecture;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
    use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;
    use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
    use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

    use super::LoraAdapterLayout;
    use crate::lora_adapter_error::LoraAdapterError;
    use crate::lora_target::LoraTarget;

    fn adapter_of(
        base_tensor_name: &str,
        ProjectionShape {
            input_width,
            output_width,
        }: ProjectionShape,
    ) -> LoraAdapterLayout {
        LoraAdapterLayout {
            rank: NonZeroU16::MIN.saturating_add(1),
            alpha: 4.0,
            dtype: &F32Dtype,
            targets: vec![LoraTarget {
                adapter_module_name: "layers.0.mlp.gate_proj".to_owned(),
                base_tensor_name: base_tensor_name.to_owned(),
                input_features: NonZeroUsize::try_from(input_width).unwrap(),
                output_features: NonZeroUsize::try_from(output_width).unwrap(),
            }],
        }
    }

    fn first_mlp_gate(DecoderLayout { layers, .. }: &DecoderLayout) -> ProjectionLayout {
        let DecoderLayerLayout {
            mlp: SwigluMlpLayout { gate, .. },
            ..
        } = layers.first().unwrap();

        gate.clone()
    }

    fn adaptations(decoder_layout: DecoderLayout) -> Vec<ProjectionAdaptation> {
        let mut adaptations = Vec::new();

        drop(decoder_layout.map_projections(&mut |projection| {
            adaptations.push(projection.adaptation.clone());

            projection
        }));

        adaptations
    }

    #[test]
    fn adapter_adapts_only_the_projections_it_targets() {
        let decoder_layout = tiny_qwen3_5_architecture()
            .checked_decoder_layout()
            .unwrap();
        let gate = first_mlp_gate(&decoder_layout);
        let adapted = adapter_of(&gate.tensor_name, gate.shape)
            .adapted_decoder_layout(decoder_layout)
            .unwrap();
        let expected = ProjectionAdaptation::LowRank(Box::new(LowRankAdaptation {
            down_tensor_name: "layers.0.mlp.gate_proj.lora_A.weight".to_owned(),
            up_tensor_name: "layers.0.mlp.gate_proj.lora_B.weight".to_owned(),
            rank: NonZeroU32::MIN.saturating_add(1),
            scale: 2.0,
        }));

        assert_eq!(
            [
                vec![first_mlp_gate(&adapted).adaptation],
                adaptations(adapted)
                    .into_iter()
                    .filter(|adaptation| *adaptation != ProjectionAdaptation::Unadapted)
                    .collect()
            ],
            [vec![expected.clone()], vec![expected]]
        );
    }

    #[test]
    fn target_without_a_projection_in_the_decoder_is_rejected() {
        assert!(matches!(
            adapter_of(
                "absent.weight",
                ProjectionShape {
                    input_width: NonZeroU32::MIN,
                    output_width: NonZeroU32::MIN,
                },
            )
            .adapted_decoder_layout(tiny_qwen3_architecture().checked_decoder_layout().unwrap()),
            Err(LoraAdapterError::TargetWithoutProjection { base_tensor_name })
                if base_tensor_name == "absent.weight"
        ));
    }

    #[test]
    fn target_of_another_shape_than_its_projection_is_rejected() {
        let decoder_layout = tiny_qwen3_5_architecture()
            .checked_decoder_layout()
            .unwrap();
        let gate = first_mlp_gate(&decoder_layout);

        assert!(matches!(
            adapter_of(
                &gate.tensor_name,
                ProjectionShape {
                    input_width: gate.shape.output_width,
                    output_width: gate.shape.input_width,
                },
            )
            .adapted_decoder_layout(decoder_layout),
            Err(LoraAdapterError::TargetShapeMismatch { base_tensor_name, .. })
                if base_tensor_name == gate.tensor_name
        ));
    }

    #[test]
    fn consumed_schema_lists_both_projections_of_every_target() {
        assert_eq!(
            adapter_of(
                "model.layers.0.proj.weight",
                ProjectionShape {
                    input_width: NonZeroU32::MIN.saturating_add(2),
                    output_width: NonZeroU32::MIN.saturating_add(1),
                },
            )
            .checked_consumed_tensor_schema()
            .unwrap()
            .entries
            .into_iter()
            .map(|TensorSchemaEntry { name, shape, .. }| [name, format!("{shape:?}")])
            .collect::<Vec<[String; 2]>>(),
            vec![
                [
                    "layers.0.mlp.gate_proj.lora_A.weight".to_owned(),
                    "[2, 3]".to_owned()
                ],
                [
                    "layers.0.mlp.gate_proj.lora_B.weight".to_owned(),
                    "[2, 2]".to_owned()
                ],
            ]
        );
    }

    #[test]
    fn adapter_ignores_no_tensor() {
        assert!(
            adapter_of(
                "model.layers.0.proj.weight",
                ProjectionShape {
                    input_width: NonZeroU32::MIN,
                    output_width: NonZeroU32::MIN,
                },
            )
            .checked_ignored_tensor_schema()
            .unwrap()
            .entries
            .is_empty()
        );
    }
}
