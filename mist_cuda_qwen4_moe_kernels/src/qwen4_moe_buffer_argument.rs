use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::Result as FmtResult;

/// Buffer argument names for `mist_cuda_qwen4_moe_kernels` validation diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4MoeBufferArgument {
    AddGatedCombinedOutput,
    AddGatedRoutedOutput,
    AddGatedSharedExpertGateScales,
    AddGatedSharedOutput,
    Bf16ExpertGroupedInputRows,
    Bf16ExpertGroupedRowTokenIndices,
    Bf16ExpertOutputRows,
    Bf16ExpertTileCount,
    Bf16ExpertTileExperts,
    Bf16ExpertTileFirstRows,
    Bf16ExpertTileRowCounts,
    Bf16ExpertTokenInputRows,
    Bf16ExpertWeights,
    RouteRouterLogits,
    RouteSharedExpertGateScales,
    RouteSharedExpertGateWeight,
    RouteTokenExpertRoutingWeights,
    RouteTokenExperts,
    RouteTokenInputRows,
}

impl Display for Qwen4MoeBufferArgument {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.write_str(match self {
            Self::AddGatedCombinedOutput => "qwen4_add_gated_shared_expert.combined_output",
            Self::AddGatedRoutedOutput => "qwen4_add_gated_shared_expert.routed_output",
            Self::AddGatedSharedExpertGateScales => {
                "qwen4_add_gated_shared_expert.shared_expert_gate_scales"
            }
            Self::AddGatedSharedOutput => "qwen4_add_gated_shared_expert.shared_output",
            Self::Bf16ExpertGroupedInputRows => "qwen4_bf16_expert.grouped_input_rows",
            Self::Bf16ExpertGroupedRowTokenIndices => "qwen4_bf16_expert.grouped_row_token_indices",
            Self::Bf16ExpertOutputRows => "qwen4_bf16_expert.output_rows",
            Self::Bf16ExpertTileCount => "qwen4_bf16_expert.tile_count",
            Self::Bf16ExpertTileExperts => "qwen4_bf16_expert.tile_experts",
            Self::Bf16ExpertTileFirstRows => "qwen4_bf16_expert.tile_first_rows",
            Self::Bf16ExpertTileRowCounts => "qwen4_bf16_expert.tile_row_counts",
            Self::Bf16ExpertTokenInputRows => "qwen4_bf16_expert.token_input_rows",
            Self::Bf16ExpertWeights => "qwen4_bf16_expert.expert_weights",
            Self::RouteRouterLogits => "qwen4_route_tokens.router_logits",
            Self::RouteSharedExpertGateScales => "qwen4_route_tokens.shared_expert_gate_scales",
            Self::RouteSharedExpertGateWeight => "qwen4_route_tokens.shared_expert_gate_weight",
            Self::RouteTokenExpertRoutingWeights => {
                "qwen4_route_tokens.token_expert_routing_weights"
            }
            Self::RouteTokenExperts => "qwen4_route_tokens.token_experts",
            Self::RouteTokenInputRows => "qwen4_route_tokens.token_input_rows",
        })
    }
}
