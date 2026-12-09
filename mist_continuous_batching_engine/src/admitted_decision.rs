use std::collections::VecDeque;
use std::error::Error;
use std::mem;
use std::num::NonZeroUsize;
use std::num::TryFromIntError;

use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_kv_memory::kv_memory::KvMemory;
use mist_kv_memory::sequence_memory::SequenceMemory;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::admitted_sequence_memory::AdmittedSequenceMemory;
use crate::admitted_sequence_memory_step::AdmittedSequenceMemoryStep;
use crate::completed_decision_rows::CompletedDecisionRows;
use crate::decision_fork::DecisionFork;
use crate::decision_id::DecisionId;
use crate::finished_sequence_memory::FinishedSequenceMemory;
use crate::inference_engine_error::InferenceEngineError;
use crate::planned_decision_fork::PlannedDecisionFork;
use crate::sequence_advance::SequenceAdvance;
use crate::sequence_step_commit::SequenceStepCommit;
use crate::sequence_step_plan::SequenceStepPlan;
use crate::step_token_span::StepTokenSpan;

pub struct AdmittedDecision {
    pub decision_id: DecisionId,
    admitted_sequence_memory: AdmittedSequenceMemory,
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
                    sequence_slot,
                    kv_pages,
                    recurrent_state_pages,
                    mut private_snapshot_kv_pages,
                },
            resumable_prefix,
        }: SequenceMemory,
        planned_fork: PlannedDecisionFork,
    ) -> Self {
        let shared_prefix_token_count = shared_prefix_token_ids.len();
        let fork = DecisionFork::taking_private_snapshot_kv_pages(
            planned_fork,
            &mut private_snapshot_kv_pages,
        );

        Self {
            decision_id,
            admitted_sequence_memory: AdmittedSequenceMemory::new(SequenceMemory {
                reservation: SequenceReservation {
                    sequence_slot,
                    kv_pages,
                    recurrent_state_pages,
                    private_snapshot_kv_pages,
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

    pub fn advance<TBackendError: Error + 'static>(
        mut self,
        SequenceStepCommit {
            next_cached_token_count,
            planned_state_snapshots,
            ..
        }: SequenceStepCommit,
        SequenceReadoutOutput { vectors, .. }: SequenceReadoutOutput,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
        completed_decision_rows: &mut Vec<CompletedDecisionRows>,
    ) -> Result<SequenceAdvance<Self>, InferenceEngineError<TBackendError>> {
        self.admitted_sequence_memory
            .advance(
                next_cached_token_count,
                &self.known_token_ids,
                self.shared_prefix_token_count,
                planned_state_snapshots,
                kv_memory,
                tokens_per_kv_page,
            )
            .map(|()| self.advance_with_readout_vectors(vectors, completed_decision_rows))
    }

    pub fn plan_step(
        &self,
        token_count: usize,
        state_snapshot_interval_tokens: NonZeroUsize,
        kv_memory: &mut KvMemory,
    ) -> Result<SequenceStepPlan, TryFromIntError> {
        let token_span = self.admitted_sequence_memory.step_token_span(token_count);

        self.step_readout(token_span).and_then(|readout| {
            self.fork_snapshot_saves(token_span)
                .and_then(|fork_snapshot_saves| {
                    self.admitted_sequence_memory.plan_step(
                        &self.known_token_ids,
                        AdmittedSequenceMemoryStep {
                            token_span,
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
            cached: self.admitted_sequence_memory.cached_token_count(),
        }
    }

    fn advance_with_readout_vectors(
        mut self,
        vectors: Vec<Vec<f64>>,
        completed_decision_rows: &mut Vec<CompletedDecisionRows>,
    ) -> SequenceAdvance<Self> {
        self.readout_vectors.extend(vectors);

        if self.admitted_sequence_memory.cached_token_count() < self.known_token_ids.len() {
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
            self.admitted_sequence_memory.rewind_to(
                self.shared_prefix_token_count,
                self.fork.row_start_recurrent_state_source(),
            );

            SequenceAdvance::Continuing(self)
        } else {
            completed_decision_rows.push(CompletedDecisionRows {
                decision_id: self.decision_id,
                row_readout_vectors: mem::take(&mut self.row_readout_vectors),
            });

            SequenceAdvance::Ended(self.end())
        }
    }

    fn end(self) -> FinishedSequenceMemory {
        let FinishedSequenceMemory {
            private_reservation:
                SequenceReservation {
                    sequence_slot,
                    kv_pages,
                    recurrent_state_pages,
                    private_snapshot_kv_pages,
                },
            referenced_node_path,
        } = self.admitted_sequence_memory.end();

        FinishedSequenceMemory {
            private_reservation: SequenceReservation {
                sequence_slot,
                kv_pages,
                recurrent_state_pages,
                private_snapshot_kv_pages: match self.fork {
                    DecisionFork::Forked { snapshot_kv_pages } => private_snapshot_kv_pages
                        .into_iter()
                        .chain(snapshot_kv_pages)
                        .collect(),
                    DecisionFork::Unforked => private_snapshot_kv_pages,
                },
            },
            referenced_node_path,
        }
    }

    fn fork_snapshot_saves(
        &self,
        StepTokenSpan {
            first_new_token_index,
            next_cached_token_count,
            ..
        }: StepTokenSpan,
    ) -> Result<Vec<RecurrentStateSnapshotSave>, TryFromIntError> {
        match &self.fork {
            DecisionFork::Forked { snapshot_kv_pages }
                if first_new_token_index < self.shared_prefix_token_count
                    && self.shared_prefix_token_count <= next_cached_token_count =>
            {
                u32::try_from(self.shared_prefix_token_count).map(|token_count| {
                    vec![RecurrentStateSnapshotSave {
                        token_count,
                        snapshot_kv_pages: snapshot_kv_pages.clone(),
                    }]
                })
            }
            DecisionFork::Forked { .. } | DecisionFork::Unforked => Ok(Vec::new()),
        }
    }

    fn step_readout(
        &self,
        StepTokenSpan {
            first_new_token_index,
            next_cached_token_count,
            ..
        }: StepTokenSpan,
    ) -> Result<SequenceReadout, TryFromIntError> {
        match &self.readout {
            DecisionRowReadout::FinalHiddenStates { row_token_offsets } => row_token_offsets
                .iter()
                .filter(|row_token_offset| {
                    (first_new_token_index..next_cached_token_count).contains(row_token_offset)
                })
                .map(|row_token_offset| {
                    u32::try_from(row_token_offset.saturating_sub(first_new_token_index))
                })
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
