use crate::projection_shape::ProjectionShape;
use crate::projection_weights::ProjectionWeights;

#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionLayout {
    pub weights: ProjectionWeights,
    pub shape: ProjectionShape,
}
