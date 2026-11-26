#[derive(Clone, Copy)]
pub enum PlannedDecisionFork {
    Forked { fork_kv_page_count: usize },
    Unforked,
}

impl PlannedDecisionFork {
    pub const fn of_rows(
        shared_prefix_token_count: usize,
        later_row_count: usize,
        fork_kv_page_count: usize,
    ) -> Self {
        if shared_prefix_token_count > 0 && later_row_count > 0 {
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
