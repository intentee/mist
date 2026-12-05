use mist_backend::recurrent_state_source::RecurrentStateSource;

use crate::planned_decision_fork::PlannedDecisionFork;

pub enum DecisionFork {
    Forked { fork_kv_pages: Vec<u32> },
    Unforked,
}

impl DecisionFork {
    pub fn carved_out_of(
        reserved_recurrent_state_pages: &mut Vec<u32>,
        planned_fork: PlannedDecisionFork,
    ) -> Self {
        match planned_fork {
            PlannedDecisionFork::Forked { fork_kv_page_count } => Self::Forked {
                fork_kv_pages: reserved_recurrent_state_pages.split_off(
                    reserved_recurrent_state_pages
                        .len()
                        .saturating_sub(fork_kv_page_count),
                ),
            },
            PlannedDecisionFork::Unforked => Self::Unforked,
        }
    }

    pub fn row_start_recurrent_state_source(&self) -> RecurrentStateSource {
        match self {
            Self::Forked { fork_kv_pages } => RecurrentStateSource::Snapshot {
                snapshot_kv_pages: fork_kv_pages.clone(),
            },
            Self::Unforked => RecurrentStateSource::Zeroed,
        }
    }
}
