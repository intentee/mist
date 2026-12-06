use std::num::NonZeroU32;

use crate::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use crate::projection_layout::ProjectionLayout;
use crate::projection_shape::ProjectionShape;
use crate::swiglu_mlp_layout::SwigluMlpLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct MixtureOfExpertsLayout {
    pub router_tensor_name: String,
    pub experts_per_token: NonZeroU32,
    pub expert_gate_or_up_shape: ProjectionShape,
    pub expert_down_shape: ProjectionShape,
    pub experts: Vec<Nvfp4SwigluExpert>,
    pub shared_expert: SwigluMlpLayout,
    pub shared_expert_gate_tensor_name: String,
}

impl MixtureOfExpertsLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        self.shared_expert.projections()
    }
}
