use std::num::NonZeroU32;

use crate::expert_projection_widths::ExpertProjectionWidths;
use crate::map_tensor_names::MapTensorNames;
use crate::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use crate::projection_layout::ProjectionLayout;
use crate::swiglu_mlp_layout::SwigluMlpLayout;

#[derive(Clone, Debug, PartialEq)]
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

impl MapTensorNames for MixtureOfExpertsLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .router_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|router_tensor_name| Self {
                        router_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .experts
                    .with_mapped_tensor_names(map)
                    .map(|experts| Self { experts, ..value })
            })
            .and_then(|value| {
                value
                    .shared_expert
                    .with_mapped_tensor_names(map)
                    .map(|shared_expert| Self {
                        shared_expert,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .shared_expert_gate_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|shared_expert_gate_tensor_name| Self {
                        shared_expert_gate_tensor_name,
                        ..value
                    })
            })
    }
}
