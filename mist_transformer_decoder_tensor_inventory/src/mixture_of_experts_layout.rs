use std::num::NonZeroU32;

use crate::expert_projection_widths::ExpertProjectionWidths;
use crate::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use crate::projection_layout::ProjectionLayout;
use crate::swiglu_mlp_layout::SwigluMlpLayout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixtureOfExpertsLayout {
    pub router_tensor_name: String,
    pub experts_per_token: NonZeroU32,
    pub expert_widths: ExpertProjectionWidths,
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
