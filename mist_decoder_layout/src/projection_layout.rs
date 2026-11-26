use crate::projection_shape::ProjectionShape;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectionLayout {
    pub tensor_name: String,
    pub shape: ProjectionShape,
}
