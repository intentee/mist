use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::error::Error;
use std::mem;
use std::num::NonZeroUsize;

use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::speculative_verify_row::SpeculativeVerifyRow;
use mist_kv_memory::kv_memory::KvMemory;
use mist_kv_memory::sequence_memory::SequenceMemory;
use mist_prefix_cache::kv_page_insertion::KvPageInsertion;
use mist_prefix_cache::prefix_node_id::PrefixNodeId;
use mist_prefix_cache::prefix_parent::PrefixParent;
use mist_prefix_cache::resumable_prefix::ResumablePrefix;
use mist_sequence_memory_reservations::kv_pages_reservation_outcome::KvPagesReservationOutcome;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;

use crate::admitted_sequence_memory_step::AdmittedSequenceMemoryStep;
use crate::inference_engine_error::InferenceEngineError;
use crate::planned_state_snapshot::PlannedStateSnapshot;
use crate::releasable_sequence_memory::ReleasableSequenceMemory;
use crate::sequence_pages_residency::SequencePagesResidency;
use crate::sequence_step_commit::SequenceStepCommit;
use crate::sequence_step_plan::SequenceStepPlan;
use crate::step_token_span::StepTokenSpan;

pub struct AdmittedSequenceMemory {
    sequence_slot: u32,
    kv_page_table: Vec<u32>,
    recurrent_state_pages: Vec<u32>,
    untaken_private_snapshot_kv_pages: Vec<u32>,
    sequence_pages_residency: SequencePagesResidency,
    unshared_kv_pages: BTreeSet<u32>,
    referenced_node_path: Vec<PrefixNodeId>,
    retained_resume_snapshot_node: Option<PrefixNodeId>,
    next_recurrent_state_source: RecurrentStateSource,
    cached_token_count: usize,
}

impl AdmittedSequenceMemory {
    pub fn new(
        SequenceMemory {
            reservation:
                SequenceReservation {
                    sequence_slot,
                    kv_pages,
                    recurrent_state_pages,
                    private_snapshot_kv_pages: untaken_private_snapshot_kv_pages,
                },
            resumable_prefix:
                ResumablePrefix {
                    token_count,
                    node_path,
                    kv_page_table,
                    resume_snapshot_pages,
                },
        }: SequenceMemory,
    ) -> Self {
        let retained_resume_snapshot_node = (token_count > 0)
            .then(|| node_path.last().copied())
            .flatten();

        Self {
            sequence_slot,
            kv_page_table: kv_page_table.into_iter().chain(kv_pages.clone()).collect(),
            recurrent_state_pages,
            untaken_private_snapshot_kv_pages,
            sequence_pages_residency: SequencePagesResidency::NotResident,
            unshared_kv_pages: kv_pages.into_iter().collect(),
            referenced_node_path: node_path,
            retained_resume_snapshot_node,
            next_recurrent_state_source: if token_count == 0 {
                RecurrentStateSource::Zeroed
            } else {
                RecurrentStateSource::Snapshot {
                    snapshot_kv_pages: resume_snapshot_pages,
                }
            },
            cached_token_count: token_count,
        }
    }

    pub fn advance<TBackendError: Error + 'static>(
        &mut self,
        next_cached_token_count: usize,
        known_token_ids: &[u32],
        cacheable_token_count: usize,
        planned_state_snapshots: Vec<PlannedStateSnapshot>,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
    ) -> Result<bool, InferenceEngineError<TBackendError>> {
        self.cached_token_count = next_cached_token_count;
        self.sequence_pages_residency = SequencePagesResidency::Resident;
        self.next_recurrent_state_source = RecurrentStateSource::Resident;

        self.retained_resume_snapshot_node
            .take()
            .map_or(Ok(()), |resume_snapshot_node| {
                kv_memory
                    .release_resume_snapshot_retain(resume_snapshot_node)
                    .map_err(InferenceEngineError::KvMemoryOperationFailed)
            })
            .and_then(|()| {
                self.cache_filled_kv_pages(
                    known_token_ids,
                    cacheable_token_count,
                    planned_state_snapshots,
                    kv_memory,
                    tokens_per_kv_page,
                )
            })
    }

    pub const fn allocated_kv_page_count(&self) -> usize {
        self.kv_page_table.len()
    }

    pub fn append_kv_page(&mut self, kv_page: u32) {
        self.kv_page_table.push(kv_page);
        self.unshared_kv_pages.insert(kv_page);
        self.sequence_pages_residency = SequencePagesResidency::NotResident;
    }

    pub const fn cached_token_count(&self) -> usize {
        self.cached_token_count
    }

    pub fn end(self) -> ReleasableSequenceMemory {
        ReleasableSequenceMemory {
            private_reservation: SequenceReservation {
                sequence_slot: self.sequence_slot,
                kv_pages: self.unshared_kv_pages.into_iter().collect(),
                recurrent_state_pages: self.recurrent_state_pages,
                private_snapshot_kv_pages: self.untaken_private_snapshot_kv_pages,
            },
            referenced_node_path: self.referenced_node_path,
            retained_resume_snapshot_node: self.retained_resume_snapshot_node,
        }
    }

    pub fn pages_source(&self) -> SequencePagesSource {
        match self.sequence_pages_residency {
            SequencePagesResidency::NotResident => SequencePagesSource::Assigned {
                kv_pages: self.kv_page_table.clone(),
                recurrent_state_pages: self.recurrent_state_pages.clone(),
            },
            SequencePagesResidency::Resident => SequencePagesSource::Resident,
        }
    }

    pub fn plan_speculative_verify_step<TBackendError: Error + 'static>(
        &self,
        confirmed_token_id: u32,
        draft_token_ids: Vec<u32>,
        verify_rows: Vec<SpeculativeVerifyRow>,
    ) -> Result<SequenceStepPlan, InferenceEngineError<TBackendError>> {
        let first_new_token_index = self.cached_token_count;
        let next_cached_token_count = first_new_token_index.saturating_add(1);
        u32::try_from(first_new_token_index)
            .and_then(|first_new_token_position| {
                u32::try_from(next_cached_token_count)
                    .map(|next_token_position| (first_new_token_position, next_token_position))
            })
            .map_err(InferenceEngineError::SequencePositionExceedsU32)
            .map(|(first_new_token_position, next_token_position)| {
                let mut new_token_ids = Vec::with_capacity(draft_token_ids.len().saturating_add(1));
                new_token_ids.push(confirmed_token_id);
                new_token_ids.extend_from_slice(&draft_token_ids);

                SequenceStepPlan {
                    scheduled_sequence: ScheduledSequence {
                        sequence_slot: self.sequence_slot,
                        pages_source: self.pages_source(),
                        first_new_token_position,
                        new_token_ids,
                        readout: SequenceReadout::EveryNewTokenSpeculativeVerify {
                            rows: verify_rows,
                        },
                        recurrent_state_source: self.next_recurrent_state_source.clone(),
                        recurrent_state_snapshot_saves: Vec::new(),
                    },
                    commit: SequenceStepCommit {
                        sequence_slot: self.sequence_slot,
                        next_cached_token_count,
                        next_token_position,
                        planned_state_snapshots: Vec::new(),
                        draft_token_ids,
                    },
                }
            })
    }

    pub fn plan_step<TBackendError: Error + 'static>(
        &self,
        known_token_ids: &[u32],
        AdmittedSequenceMemoryStep {
            token_span:
                StepTokenSpan {
                    first_new_token_index,
                    new_token_count,
                    next_cached_token_count,
                },
            prompt_last_full_page_tokens,
            explicit_snapshot_prefix_token_counts,
            fork_snapshot_saves,
            in_progress_snapshots,
        }: AdmittedSequenceMemoryStep<'_>,
        plan_readout: impl FnOnce(u32) -> SequenceReadout,
        tokens_per_kv_page: NonZeroUsize,
        state_snapshot_interval_tokens: NonZeroUsize,
        kv_memory: &mut KvMemory,
    ) -> Result<SequenceStepPlan, InferenceEngineError<TBackendError>> {
        u32::try_from(first_new_token_index)
            .and_then(|first_new_token_position| {
                u32::try_from(next_cached_token_count)
                    .map(|next_token_position| (first_new_token_position, next_token_position))
            })
            .map_err(InferenceEngineError::SequencePositionExceedsU32)
            .and_then(|(first_new_token_position, next_token_position)| {
                Self::requested_state_snapshots(
                    first_new_token_index,
                    next_cached_token_count,
                    prompt_last_full_page_tokens,
                    explicit_snapshot_prefix_token_counts,
                    tokens_per_kv_page,
                    state_snapshot_interval_tokens,
                )
                .into_iter()
                .try_for_each(|(prefix_token_count, protect_from_superseding)| {
                    kv_memory
                        .try_reserve_state_snapshot_storage()
                        .map_err(InferenceEngineError::KvMemoryOperationFailed)
                        .map(|reservation_outcome| {
                            if let KvPagesReservationOutcome::Reserved { kv_pages } =
                                reservation_outcome
                            {
                                in_progress_snapshots.push(PlannedStateSnapshot {
                                    prefix_token_count,
                                    snapshot_pages: kv_pages,
                                    protect_from_superseding,
                                });
                            }
                        })
                })
                .map(|()| {
                    let planned_state_snapshots = mem::take(in_progress_snapshots);
                    let cache_snapshot_saves = planned_state_snapshots.iter().map(
                        |PlannedStateSnapshot {
                             prefix_token_count,
                             snapshot_pages,
                             ..
                         }| {
                            let tokens_before_step_end =
                                next_cached_token_count.saturating_sub(*prefix_token_count);
                            let snapshot_token_count = next_token_position
                                .saturating_sub(u32::try_from(tokens_before_step_end).unwrap_or(0));

                            RecurrentStateSnapshotSave {
                                token_count: snapshot_token_count,
                                snapshot_kv_pages: snapshot_pages.clone(),
                            }
                        },
                    );

                    SequenceStepPlan {
                        scheduled_sequence: ScheduledSequence {
                            sequence_slot: self.sequence_slot,
                            pages_source: match self.sequence_pages_residency {
                                SequencePagesResidency::NotResident => {
                                    SequencePagesSource::Assigned {
                                        kv_pages: self.kv_page_table.clone(),
                                        recurrent_state_pages: self.recurrent_state_pages.clone(),
                                    }
                                }
                                SequencePagesResidency::Resident => SequencePagesSource::Resident,
                            },
                            first_new_token_position,
                            new_token_ids: known_token_ids
                                .iter()
                                .skip(first_new_token_index)
                                .take(new_token_count)
                                .copied()
                                .collect(),
                            readout: plan_readout(next_token_position),
                            recurrent_state_source: self.next_recurrent_state_source.clone(),
                            recurrent_state_snapshot_saves: cache_snapshot_saves
                                .chain(fork_snapshot_saves)
                                .collect(),
                        },
                        commit: SequenceStepCommit {
                            sequence_slot: self.sequence_slot,
                            next_cached_token_count,
                            next_token_position,
                            planned_state_snapshots,
                            draft_token_ids: Vec::new(),
                        },
                    }
                })
            })
    }

    pub const fn sequence_slot(&self) -> u32 {
        self.sequence_slot
    }

    pub const fn step_token_span(&self, new_token_count: usize) -> StepTokenSpan {
        StepTokenSpan {
            first_new_token_index: self.cached_token_count,
            new_token_count,
            next_cached_token_count: self.cached_token_count.saturating_add(new_token_count),
        }
    }

    fn cache_filled_kv_pages<TBackendError: Error + 'static>(
        &mut self,
        known_token_ids: &[u32],
        cacheable_token_count: usize,
        planned_state_snapshots: Vec<PlannedStateSnapshot>,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
    ) -> Result<bool, InferenceEngineError<TBackendError>> {
        let page_token_count = tokens_per_kv_page.get();
        let cached_page_count = self.referenced_node_path.len();
        let full_page_count =
            self.cached_token_count.min(cacheable_token_count) / tokens_per_kv_page;
        let mut planned_state_snapshots = planned_state_snapshots.into_iter().peekable();
        let mut released_duplicate_kv_pages = false;

        self.kv_page_table
            .iter_mut()
            .enumerate()
            .take(full_page_count)
            .skip(cached_page_count)
            .try_for_each(|(page_index, kv_page_slot)| {
                let kv_page = *kv_page_slot;
                let page_token_ids: Vec<u32> = known_token_ids
                    .iter()
                    .skip(page_index.saturating_mul(page_token_count))
                    .take(page_token_count)
                    .copied()
                    .collect();
                let parent = self
                    .referenced_node_path
                    .last()
                    .map_or(PrefixParent::Root, |&node_id| PrefixParent::Node {
                        node_id,
                    });

                kv_memory
                    .cache_filled_kv_page(parent, page_token_ids, kv_page)
                    .and_then(|kv_page_insertion| {
                        let node_id = match kv_page_insertion {
                            KvPageInsertion::Inserted { node_id } => {
                                self.unshared_kv_pages.remove(&kv_page);

                                node_id
                            }
                            KvPageInsertion::AlreadyCached {
                                node_id,
                                cached_kv_page,
                            } => {
                                self.unshared_kv_pages.remove(&kv_page);
                                *kv_page_slot = cached_kv_page;
                                kv_memory.release_deduplicated_kv_page(kv_page);
                                self.sequence_pages_residency = SequencePagesResidency::NotResident;
                                released_duplicate_kv_pages = true;

                                node_id
                            }
                        };

                        self.referenced_node_path.push(node_id);

                        match planned_state_snapshots.next_if(
                            |PlannedStateSnapshot {
                                 prefix_token_count, ..
                             }| {
                                *prefix_token_count
                                    == page_index
                                        .saturating_add(1)
                                        .saturating_mul(page_token_count)
                            },
                        ) {
                            Some(PlannedStateSnapshot {
                                snapshot_pages,
                                protect_from_superseding: true,
                                ..
                            }) => kv_memory.cache_protected_state_snapshot(node_id, snapshot_pages),
                            Some(PlannedStateSnapshot {
                                snapshot_pages,
                                protect_from_superseding: false,
                                ..
                            }) => kv_memory.cache_state_snapshot(node_id, snapshot_pages),
                            None => Ok(()),
                        }
                    })
            })
            .map(|()| released_duplicate_kv_pages)
            .map_err(InferenceEngineError::KvMemoryOperationFailed)
    }

    fn requested_state_snapshots(
        first_new_token_index: usize,
        next_cached_token_count: usize,
        prompt_last_full_page_tokens: usize,
        explicit_snapshot_prefix_token_counts: &[usize],
        tokens_per_kv_page: NonZeroUsize,
        state_snapshot_interval_tokens: NonZeroUsize,
    ) -> BTreeMap<usize, bool> {
        let mut requested_snapshots = BTreeMap::new();
        for &prefix_tokens in explicit_snapshot_prefix_token_counts {
            if prefix_tokens > first_new_token_index
                && prefix_tokens <= next_cached_token_count
                && prefix_tokens <= prompt_last_full_page_tokens
                && prefix_tokens.is_multiple_of(tokens_per_kv_page.get())
            {
                requested_snapshots.insert(prefix_tokens, true);
            }
        }
        if prompt_last_full_page_tokens > first_new_token_index
            && prompt_last_full_page_tokens <= next_cached_token_count
        {
            requested_snapshots
                .entry(prompt_last_full_page_tokens)
                .or_insert(false);
        }
        let interval = state_snapshot_interval_tokens.get();
        let upper_bound = next_cached_token_count.min(prompt_last_full_page_tokens);
        if upper_bound > first_new_token_index {
            let mut next_multiple = (first_new_token_index / state_snapshot_interval_tokens)
                .checked_add(1)
                .and_then(|next_index| next_index.checked_mul(interval));
            while let Some(prefix) = next_multiple.filter(|&prefix| prefix <= upper_bound) {
                requested_snapshots.entry(prefix).or_insert(false);
                next_multiple = prefix.checked_add(interval);
            }
        }
        requested_snapshots
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::AdmittedSequenceMemory;

    #[test]
    fn multi_token_chunk_emits_all_crossed_snapshot_intervals_and_explicit_boundaries() {
        let page = NonZeroUsize::new(64).unwrap();
        let interval = NonZeroUsize::new(128).unwrap();

        let snapshots = AdmittedSequenceMemory::requested_state_snapshots(
            64,
            448,
            512,
            &[192, 256],
            page,
            interval,
        );
        assert_eq!(
            snapshots.into_iter().collect::<Vec<(usize, bool)>>(),
            vec![(128, false), (192, true), (256, true), (384, false)]
        );

        let final_chunk =
            AdmittedSequenceMemory::requested_state_snapshots(384, 576, 576, &[], page, interval);
        assert_eq!(
            final_chunk.into_iter().collect::<Vec<(usize, bool)>>(),
            vec![(512, false), (576, false)]
        );
    }
}
