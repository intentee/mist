use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MixtureOfExpertsWidths {
    pub routed_and_shared_expert_count: u32,
    pub routed_and_shared_experts_per_token: u32,
    pub expert_down_input_row_bytes: Option<Nvfp4RowBytes>,
    pub expert_gate_and_up_width: u32,
}

impl MixtureOfExpertsWidths {
    #[must_use]
    pub fn widest(
        self,
        Self {
            routed_and_shared_expert_count,
            routed_and_shared_experts_per_token,
            expert_down_input_row_bytes,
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
            expert_down_input_row_bytes: self.expert_down_input_row_bytes.map_or(
                expert_down_input_row_bytes,
                |widest| {
                    Some(
                        expert_down_input_row_bytes
                            .map_or(widest, |row_bytes| widest.widest(row_bytes)),
                    )
                },
            ),
            expert_gate_and_up_width: self.expert_gate_and_up_width.max(expert_gate_and_up_width),
        }
    }
}
