use crate::projection_adaptation::ProjectionAdaptation;

#[derive(Clone, Debug, PartialEq)]
pub struct UnquantizedProjectionWeights {
    pub tensor_name: String,
    pub adaptation: ProjectionAdaptation,
}
