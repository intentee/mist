#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MixtureOfExpertsWidths {
    pub routed_and_shared_expert_count: u32,
    pub routed_and_shared_experts_per_token: u32,
    pub expert_intermediate_width: u32,
    pub expert_gate_and_up_width: u32,
}

impl MixtureOfExpertsWidths {
    #[must_use]
    pub fn widest(
        self,
        Self {
            routed_and_shared_expert_count,
            routed_and_shared_experts_per_token,
            expert_intermediate_width,
            expert_gate_and_up_width,
        }: Self,
    ) -> Self {
        Self {
            routed_and_shared_expert_count: self
                .routed_and_shared_expert_count
                .max(routed_and_shared_expert_count),
            routed_and_shared_experts_per_token: self
                .routed_and_shared_experts_per_token
                .max(routed_and_shared_experts_per_token),
            expert_intermediate_width: self
                .expert_intermediate_width
                .max(expert_intermediate_width),
            expert_gate_and_up_width: self.expert_gate_and_up_width.max(expert_gate_and_up_width),
        }
    }
}
