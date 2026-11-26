use std::collections::VecDeque;
use std::mem;
use std::num::NonZeroUsize;
use std::num::TryFromIntError;

use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_vectors::SequenceReadoutVectors;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_kv_memory::kv_memory::KvMemory;
use mist_kv_memory::sequence_memory::SequenceMemory;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;

use crate::decision_fork::DecisionFork;
use crate::decision_id::DecisionId;
use crate::engine_event::EngineEvent;
use crate::finished_sequence_memory::FinishedSequenceMemory;
use crate::resident_sequence::ResidentSequence;
use crate::resident_sequence_step::ResidentSequenceStep;
use crate::sequence_advance::SequenceAdvance;
use crate::sequence_step_commit::SequenceStepCommit;
use crate::sequence_step_plan::SequenceStepPlan;

pub struct AdmittedDecision {
    pub decision_id: DecisionId,
    resident_sequence: ResidentSequence,
    shared_prefix_token_count: usize,
    known_token_ids: Vec<u32>,
    readout: DecisionRowReadout,
    readout_vectors: Vec<Vec<f64>>,
    remaining_rows: VecDeque<DecisionRow>,
    row_readout_vectors: Vec<DecisionRowReadoutVectors>,
    fork: DecisionFork,
}

impl AdmittedDecision {
    pub fn new(
        decision_id: DecisionId,
        DecisionRowsRequest {
            shared_prefix_token_ids,
            first_row:
                DecisionRow {
                    suffix_token_ids: token_ids,
                    readout,
                },
            later_rows,
        }: DecisionRowsRequest,
        SequenceMemory {
            reservation:
                SequenceReservation {
                    state_slot,
                    mut kv_pages,
                },
            resumable_prefix,
        }: SequenceMemory,
        fork_kv_page_count: usize,
    ) -> Self {
        let shared_prefix_token_count = shared_prefix_token_ids.len();
        let fork = if Self::forks(shared_prefix_token_count, later_rows.len()) {
            DecisionFork::Forked {
                fork_kv_pages: kv_pages
                    .split_off(kv_pages.len().saturating_sub(fork_kv_page_count)),
            }
        } else {
            DecisionFork::Unforked
        };

        Self {
            decision_id,
            resident_sequence: ResidentSequence::new(SequenceMemory {
                reservation: SequenceReservation {
                    state_slot,
                    kv_pages,
                },
                resumable_prefix,
            }),
            shared_prefix_token_count,
            known_token_ids: shared_prefix_token_ids
                .into_iter()
                .chain(token_ids)
                .collect(),
            readout,
            readout_vectors: Vec::new(),
            remaining_rows: later_rows.into(),
            row_readout_vectors: Vec::new(),
            fork,
        }
    }

    pub fn advance<TTokenConstraintError>(
        mut self,
        SequenceStepCommit {
            next_cached_token_count,
            planned_state_snapshots,
            ..
        }: SequenceStepCommit,
        SequenceReadoutVectors { vectors }: SequenceReadoutVectors,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
        events: &mut Vec<EngineEvent<TTokenConstraintError>>,
    ) -> SequenceAdvance<Self> {
        self.resident_sequence.advance(
            next_cached_token_count,
            &self.known_token_ids,
            self.shared_prefix_token_count,
            planned_state_snapshots,
            kv_memory,
            tokens_per_kv_page,
        );
        self.readout_vectors.extend(vectors);

        if self.resident_sequence.cached_token_count() < self.known_token_ids.len() {
            return SequenceAdvance::Continuing(self);
        }

        self.row_readout_vectors.push(DecisionRowReadoutVectors {
            vectors: mem::take(&mut self.readout_vectors),
        });

        if let Some(DecisionRow {
            suffix_token_ids: token_ids,
            readout,
        }) = self.remaining_rows.pop_front()
        {
            self.known_token_ids
                .truncate(self.shared_prefix_token_count);
            self.known_token_ids.extend(token_ids);
            self.readout = readout;
            self.resident_sequence.rewind_to(
                self.shared_prefix_token_count,
                self.fork.row_start_recurrent_state_source(),
            );

            SequenceAdvance::Continuing(self)
        } else {
            events.push(EngineEvent::DecisionRowsCompleted {
                decision_id: self.decision_id,
                row_readout_vectors: mem::take(&mut self.row_readout_vectors),
            });

            SequenceAdvance::Ended(self.end())
        }
    }

    pub const fn forks(shared_prefix_token_count: usize, later_row_count: usize) -> bool {
        shared_prefix_token_count > 0 && later_row_count > 0
    }

    pub fn plan_step(
        &self,
        token_count: usize,
        state_snapshot_interval_tokens: NonZeroUsize,
        kv_memory: &mut KvMemory,
    ) -> Result<SequenceStepPlan, TryFromIntError> {
        let first_new_token_index = self.resident_sequence.cached_token_count();
        let next_cached_token_count = first_new_token_index.saturating_add(token_count);

        self.step_readout(first_new_token_index, next_cached_token_count)
            .and_then(|readout| {
                self.fork_snapshot_saves(first_new_token_index, next_cached_token_count)
                    .and_then(|fork_snapshot_saves| {
                        self.resident_sequence.plan_step(
                            &self.known_token_ids,
                            ResidentSequenceStep {
                                token_count,
                                cacheable_token_count: self.shared_prefix_token_count,
                                readout,
                                fork_snapshot_saves,
                            },
                            state_snapshot_interval_tokens,
                            kv_memory,
                        )
                    })
            })
    }

    pub const fn token_counts(&self) -> SequenceTokenCounts {
        SequenceTokenCounts {
            prompt: self.known_token_ids.len(),
            known: self.known_token_ids.len(),
            cached: self.resident_sequence.cached_token_count(),
        }
    }

    fn end(self) -> FinishedSequenceMemory {
        let FinishedSequenceMemory {
            private_reservation:
                SequenceReservation {
                    state_slot,
                    kv_pages,
                },
            referenced_node_path,
        } = self.resident_sequence.end();

        FinishedSequenceMemory {
            private_reservation: SequenceReservation {
                state_slot,
                kv_pages: match self.fork {
                    DecisionFork::Forked { fork_kv_pages } => {
                        kv_pages.into_iter().chain(fork_kv_pages).collect()
                    }
                    DecisionFork::Unforked => kv_pages,
                },
            },
            referenced_node_path,
        }
    }

    fn fork_snapshot_saves(
        &self,
        first_new_token_index: usize,
        next_cached_token_count: usize,
    ) -> Result<Vec<RecurrentStateSnapshotSave>, TryFromIntError> {
        match &self.fork {
            DecisionFork::Forked { fork_kv_pages }
                if first_new_token_index < self.shared_prefix_token_count
                    && self.shared_prefix_token_count <= next_cached_token_count =>
            {
                u32::try_from(self.shared_prefix_token_count).map(|token_count| {
                    vec![RecurrentStateSnapshotSave {
                        token_count,
                        state_pages: fork_kv_pages.clone(),
                    }]
                })
            }
            DecisionFork::Forked { .. } | DecisionFork::Unforked => Ok(Vec::new()),
        }
    }

    fn step_readout(
        &self,
        first_new_token_index: usize,
        next_cached_token_count: usize,
    ) -> Result<SequenceReadout, TryFromIntError> {
        match &self.readout {
            DecisionRowReadout::FinalHiddenStates {
                suffix_token_offsets,
            } => suffix_token_offsets
                .iter()
                .map(|row_token_offset| {
                    self.shared_prefix_token_count
                        .saturating_add(*row_token_offset)
                })
                .filter(|token_index| {
                    (first_new_token_index..next_cached_token_count).contains(token_index)
                })
                .map(|token_index| u32::try_from(token_index.saturating_sub(first_new_token_index)))
                .collect::<Result<Vec<u32>, TryFromIntError>>()
                .map(|new_token_offsets| SequenceReadout::FinalHiddenStates { new_token_offsets }),
            DecisionRowReadout::LastTokenLogits => {
                Ok(if next_cached_token_count == self.known_token_ids.len() {
                    SequenceReadout::LastNewTokenLogits
                } else {
                    SequenceReadout::Nothing
                })
            }
        }
    }
}
