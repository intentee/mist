use std::sync::Arc;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LogProbabilityRequest {
    Omitted,
    Included { top_count: usize },
    SelectedLogits { token_ids: Arc<[u32]> },
}

impl LogProbabilityRequest {
    #[must_use]
    pub const fn is_selected_logits(&self) -> bool {
        matches!(self, Self::SelectedLogits { .. })
    }

    #[must_use]
    pub const fn requests_top_log_probabilities(&self) -> bool {
        matches!(self, Self::Included { .. })
    }
}
