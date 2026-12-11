use crate::nvfp4_projection_weights::Nvfp4ProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Nvfp4SwigluExpert {
    pub gate: Nvfp4ProjectionWeights,
    pub up: Nvfp4ProjectionWeights,
    pub down: Nvfp4ProjectionWeights,
}
