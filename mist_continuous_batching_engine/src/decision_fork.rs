use std::mem;

use mist_backend::recurrent_state_source::RecurrentStateSource;

use crate::planned_decision_fork::PlannedDecisionFork;

pub enum DecisionFork {
    Forked { snapshot_kv_pages: Vec<u32> },
    Unforked,
}

impl DecisionFork {
    pub fn taking_private_snapshot_kv_pages(
        planned_fork: PlannedDecisionFork,
        private_snapshot_kv_pages: &mut Vec<u32>,
    ) -> Self {
        match planned_fork {
            PlannedDecisionFork::Forked { .. } => Self::Forked {
                snapshot_kv_pages: mem::take(private_snapshot_kv_pages),
            },
            PlannedDecisionFork::Unforked => Self::Unforked,
        }
    }

    pub fn row_start_recurrent_state_source(&self) -> RecurrentStateSource {
        match self {
            Self::Forked { snapshot_kv_pages } => RecurrentStateSource::Snapshot {
                snapshot_kv_pages: snapshot_kv_pages.clone(),
            },
            Self::Unforked => RecurrentStateSource::Zeroed,
        }
    }
}
