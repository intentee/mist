#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MixtureOfExpertsWidths {
    pub expert_count: u32,
    pub experts_per_token: u32,
    pub expert_intermediate_width: u32,
    pub router_and_shared_expert_gate_width: u32,
}

impl MixtureOfExpertsWidths {
    #[must_use]
    pub fn widest(
        self,
        Self {
            expert_count,
            experts_per_token,
            expert_intermediate_width,
            router_and_shared_expert_gate_width,
        }: Self,
    ) -> Self {
        Self {
            expert_count: self.expert_count.max(expert_count),
            experts_per_token: self.experts_per_token.max(experts_per_token),
            expert_intermediate_width: self
                .expert_intermediate_width
                .max(expert_intermediate_width),
            router_and_shared_expert_gate_width: self
                .router_and_shared_expert_gate_width
                .max(router_and_shared_expert_gate_width),
        }
    }
}
