use std::num::NonZeroUsize;

use thiserror::Error;

use mist_decoder_layout::projection_shape::ProjectionShape;

#[derive(Debug, Error)]
pub enum LoraAdapterError {
    #[error(
        "the adapter target {base_tensor_name} maps {input_features} input features to {output_features} output features, but its projection has the shape {projection_shape:?}"
    )]
    TargetShapeMismatch {
        base_tensor_name: String,
        input_features: NonZeroUsize,
        output_features: NonZeroUsize,
        projection_shape: ProjectionShape,
    },
    #[error("the adapter target {base_tensor_name} is not a projection of the decoder")]
    TargetWithoutProjection { base_tensor_name: String },
}
