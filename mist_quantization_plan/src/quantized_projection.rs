use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;

use crate::quantized_projection_target::QuantizedProjectionTarget;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuantizedProjection {
    pub source_weight_tensor_name: String,
    pub shape: ProjectionShape,
    pub target: QuantizedProjectionTarget,
}
