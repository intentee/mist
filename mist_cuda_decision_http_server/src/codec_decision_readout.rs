use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;

pub enum CodecDecisionReadout {
    HiddenStates(CudaHiddenStateReadout),
    LastTokenLogits,
}

impl CodecDecisionReadout {
    pub fn hidden_state_readout(self) -> CudaHiddenStateReadout {
        match self {
            Self::HiddenStates(hidden_state_readout) => hidden_state_readout,
            Self::LastTokenLogits => CudaHiddenStateReadout::FinalHiddenStates,
        }
    }

    pub const fn logit_readout(&self) -> CudaLogitReadout {
        match self {
            Self::HiddenStates(_) => CudaLogitReadout::Disabled,
            Self::LastTokenLogits => CudaLogitReadout::Enabled,
        }
    }

    pub fn warmup_row_readout(&self) -> DecisionRowReadout {
        match self {
            Self::HiddenStates(_) => DecisionRowReadout::FinalHiddenStates {
                row_token_offsets: vec![1],
            },
            Self::LastTokenLogits => DecisionRowReadout::LastTokenLogits,
        }
    }
}
