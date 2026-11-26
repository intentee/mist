use mist_backend::recurrent_state_source::RecurrentStateSource;

pub enum DecisionFork {
    Forked { fork_kv_pages: Vec<u32> },
    Unforked,
}

impl DecisionFork {
    pub fn row_start_recurrent_state_source(&self) -> RecurrentStateSource {
        match self {
            Self::Forked { fork_kv_pages } => RecurrentStateSource::Snapshot {
                state_pages: fork_kv_pages.clone(),
            },
            Self::Unforked => RecurrentStateSource::Zeroed,
        }
    }
}
