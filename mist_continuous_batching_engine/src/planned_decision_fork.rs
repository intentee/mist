use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

#[derive(Clone, Copy, Debug)]
pub enum PlannedDecisionFork {
    Forked { snapshot_kv_page_count: usize },
    Unforked,
}

impl PlannedDecisionFork {
    pub const fn of_request(
        DecisionRowsRequest {
            shared_prefix_token_ids,
            later_rows,
            ..
        }: &DecisionRowsRequest,
        snapshot_kv_page_count: usize,
    ) -> Self {
        if !shared_prefix_token_ids.is_empty() && !later_rows.is_empty() {
            Self::Forked {
                snapshot_kv_page_count,
            }
        } else {
            Self::Unforked
        }
    }

    pub const fn snapshot_kv_page_count(self) -> usize {
        match self {
            Self::Forked {
                snapshot_kv_page_count,
            } => snapshot_kv_page_count,
            Self::Unforked => 0,
        }
    }
}
