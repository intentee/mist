use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

#[derive(Clone, Copy, Debug)]
pub enum PlannedDecisionFork {
    Forked { fork_kv_page_count: usize },
    Unforked,
}

impl PlannedDecisionFork {
    pub const fn of_request(
        DecisionRowsRequest {
            shared_prefix_token_ids,
            later_rows,
            ..
        }: &DecisionRowsRequest,
        fork_kv_page_count: usize,
    ) -> Self {
        if !shared_prefix_token_ids.is_empty() && !later_rows.is_empty() {
            Self::Forked { fork_kv_page_count }
        } else {
            Self::Unforked
        }
    }

    pub const fn fork_kv_page_count(self) -> usize {
        match self {
            Self::Forked { fork_kv_page_count } => fork_kv_page_count,
            Self::Unforked => 0,
        }
    }
}
