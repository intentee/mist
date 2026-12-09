use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_weights::ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::unquantized_projection_weights::UnquantizedProjectionWeights;

use crate::quantization_plan_error::QuantizationPlanError;
use crate::quantized_projection::QuantizedProjection;
use crate::quantized_projection_target::QuantizedProjectionTarget;

pub enum ProjectionConversion {
    Copied,
    Quantized(QuantizedProjection),
}

impl ProjectionConversion {
    pub fn of_layouts(
        ProjectionLayout {
            weights: source_weights,
            shape: source_shape,
        }: &ProjectionLayout,
        ProjectionLayout {
            weights: target_weights,
            shape: target_shape,
        }: &ProjectionLayout,
    ) -> Result<Self, QuantizationPlanError> {
        let source_name = source_weights.checkpoint_name();

        if source_shape != target_shape {
            return Err(QuantizationPlanError::ProjectionShapesDiffer {
                source_name: source_name.to_owned(),
                target_name: target_weights.checkpoint_name().to_owned(),
            });
        }

        match source_weights {
            ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                tensor_name,
                adaptation: ProjectionAdaptation::Unadapted,
            }) => match target_weights {
                ProjectionWeights::Unquantized(_) => {
                    if target_weights == source_weights {
                        Ok(Self::Copied)
                    } else {
                        Err(
                            QuantizationPlanError::UnquantizedProjectionDiffersFromSource {
                                source_name: tensor_name.clone(),
                            },
                        )
                    }
                }
                ProjectionWeights::Fp8E4m3PerOutputChannel(weights) => {
                    Ok(Self::Quantized(QuantizedProjection {
                        source_weight_tensor_name: tensor_name.clone(),
                        shape: *source_shape,
                        target: QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(weights.clone()),
                    }))
                }
                ProjectionWeights::Nvfp4(weights) => Ok(Self::Quantized(QuantizedProjection {
                    source_weight_tensor_name: tensor_name.clone(),
                    shape: *source_shape,
                    target: QuantizedProjectionTarget::Nvfp4(weights.clone()),
                })),
            },
            ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                adaptation: ProjectionAdaptation::LowRank(_),
                ..
            })
            | ProjectionWeights::Fp8E4m3PerOutputChannel(_)
            | ProjectionWeights::Nvfp4(_) => Err(
                QuantizationPlanError::SourceProjectionQuantizedOrLowRankAdapted {
                    source_name: source_name.to_owned(),
                },
            ),
        }
    }
}
