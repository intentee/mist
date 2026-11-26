use crate::projection_adaptation::ProjectionAdaptation;
use crate::projection_shape::ProjectionShape;

#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionLayout {
    pub tensor_name: String,
    pub shape: ProjectionShape,
    pub adaptation: ProjectionAdaptation,
}
