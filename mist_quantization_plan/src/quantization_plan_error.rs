use thiserror::Error;

use mist_tensor_schema::tensor_schema_error::TensorSchemaError;

#[derive(Debug, Error)]
pub enum QuantizationPlanError {
    #[error("layer {layer_index} of the source is a mixture of experts, which is not quantized")]
    MixtureOfExpertsLayerUnsupported { layer_index: usize },
    #[error("the source holds {source_layer_count} layers but the target {target_layer_count}")]
    LayerCountsDiffer {
        source_layer_count: usize,
        target_layer_count: usize,
    },
    #[error(
        "projection {source_name} of the source and {target_name} of the target differ in shape"
    )]
    ProjectionShapesDiffer {
        source_name: String,
        target_name: String,
    },
    #[error("layer {layer_index} of the source already holds static KV-cache scales")]
    SourceKvCacheAlreadyScaled { layer_index: usize },
    #[error("the source architecture has no decoder layout")]
    SourceDecoderLayoutNotDerivable,
    #[error(
        "projection {source_name} of the source is already quantized or carries a low-rank adapter"
    )]
    SourceProjectionQuantizedOrLowRankAdapted { source_name: String },
    #[error("the tensor schemas of the source architecture cannot be derived")]
    SourceSchemasNotDerived(#[source] TensorSchemaError),
    #[error("source tensor {name} is neither quantized nor copied into the target")]
    SourceTensorUnused { name: String },
    #[error("the source and the target decoder stacks are of different kinds")]
    DecoderStackKindsDiffer,
    #[error("the target architecture has no decoder layout")]
    TargetDecoderLayoutNotDerivable,
    #[error("the tensor schemas of the target architecture cannot be derived")]
    TargetSchemasNotDerived(#[source] TensorSchemaError),
    #[error(
        "target tensor {name} is copied but differs in shape or dtype from the source tensor of that name"
    )]
    CopiedTensorDiffersFromSource { name: String },
    #[error("target tensor {name} is neither quantized nor held by the source")]
    TargetTensorWithoutSource { name: String },
    #[error("layer {layer_index} mixes tokens differently in the source and the target")]
    TokenMixerKindsDiffer { layer_index: usize },
    #[error("unquantized target projection {source_name} differs from its source")]
    UnquantizedProjectionDiffersFromSource { source_name: String },
}
