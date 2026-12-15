use std::num::NonZeroUsize;

use mist_prefix_cache::kv_page_insertion::KvPageInsertion;
use mist_prefix_cache::prefix_cache::PrefixCache;
use mist_prefix_cache::prefix_node_id::PrefixNodeId;
use mist_prefix_cache::prefix_parent::PrefixParent;
use mist_prefix_cache::reclaimed_cache_pages::ReclaimedCachePages;
use mist_prefix_cache::resumable_prefix::ResumablePrefix;
use mist_prefix_cache::state_snapshot_attachment::StateSnapshotAttachment;
use mist_sequence_memory_reservations::kv_page_demand::KvPageDemand;
use mist_sequence_memory_reservations::kv_pages_reservation_outcome::KvPagesReservationOutcome;
use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
use mist_sequence_memory_reservations::sequence_reservation_outcome::SequenceReservationOutcome;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::kv_memory_error::KvMemoryError;
use crate::kv_memory_occupancy::KvMemoryOccupancy;
use crate::sequence_memory::SequenceMemory;
use crate::sequence_memory_reservation_outcome::SequenceMemoryReservationOutcome;

#[derive(Clone, Debug)]
pub struct KvMemory {
    reservations: SequenceMemoryReservations,
    prefix_cache: PrefixCache,
    kv_pages_per_recurrent_state: u64,
    uses_dedicated_snapshot_slots: bool,
}

impl KvMemory {
    #[must_use]
    pub const fn new(
        reservations: SequenceMemoryReservations,
        &CapacityPlan {
            kv_pages_per_recurrent_state,
            recurrent_state_snapshot_slot_count,
            ..
        }: &CapacityPlan,
        tokens_per_kv_page: NonZeroUsize,
    ) -> Self {
        Self {
            reservations,
            prefix_cache: PrefixCache::new(tokens_per_kv_page),
            kv_pages_per_recurrent_state,
            uses_dedicated_snapshot_slots: kv_pages_per_recurrent_state == 0
                && recurrent_state_snapshot_slot_count > 0,
        }
    }

    /// # Errors
    ///
    /// Returns [`KvMemoryError::FilledKvPageNotCached`] when the prefix cache cannot retain the page.
    pub fn cache_filled_kv_page(
        &mut self,
        parent: PrefixParent,
        page_token_ids: Vec<u32>,
        kv_page: u32,
    ) -> Result<KvPageInsertion, KvMemoryError> {
        self.prefix_cache
            .cache_and_retain_kv_page(parent, page_token_ids, kv_page)
            .map_err(KvMemoryError::FilledKvPageNotCached)
    }

    /// Attaches a checkpoint snapshot protected from ancestor superseding.
    ///
    /// # Errors
    ///
    /// Returns [`KvMemoryError::StateSnapshotNotAttached`] when the prefix cache cannot attach the checkpoint to the page.
    pub fn cache_protected_state_snapshot(
        &mut self,
        node_id: PrefixNodeId,
        snapshot_pages: Vec<u32>,
    ) -> Result<(), KvMemoryError> {
        self.attach_state_snapshot(node_id, snapshot_pages, true)
    }

    /// # Errors
    ///
    /// Returns [`KvMemoryError::StateSnapshotNotAttached`] when the prefix cache cannot attach the snapshot to the page.
    pub fn cache_state_snapshot(
        &mut self,
        node_id: PrefixNodeId,
        snapshot_pages: Vec<u32>,
    ) -> Result<(), KvMemoryError> {
        self.attach_state_snapshot(node_id, snapshot_pages, false)
    }

    #[must_use]
    pub fn occupancy(&self) -> KvMemoryOccupancy {
        KvMemoryOccupancy {
            unreserved_kv_pages: self.reservations.unreserved_kv_page_count(),
            evictable_kv_pages: self.evictable_kv_pool_pages(),
            unreserved_sequence_slots: self.reservations.unreserved_sequence_slot_count(),
        }
    }

    /// # Errors
    ///
    /// Returns [`KvMemoryError::SequencePagesNotReleased`] when the prefix cache cannot release a referenced page or resume snapshot retain.
    pub fn release(
        &mut self,
        reservation: SequenceReservation,
        referenced_node_path: &[PrefixNodeId],
        retained_resume_snapshot_node: Option<PrefixNodeId>,
    ) -> Result<(), KvMemoryError> {
        let snapshot_release = retained_resume_snapshot_node.map_or(Ok(()), |node_id| {
            self.prefix_cache
                .release_snapshot(node_id)
                .map_err(KvMemoryError::SequencePagesNotReleased)
        });
        let path_release = self
            .prefix_cache
            .release(referenced_node_path)
            .map_err(KvMemoryError::SequencePagesNotReleased);

        self.reservations.release_sequence(reservation);
        snapshot_release.and(path_release)
    }

    /// Returns a duplicate private KV page freed by prefix-cache deduplication to the unreserved pool.
    pub fn release_deduplicated_kv_page(&mut self, kv_page: u32) {
        self.reservations.release_kv_pages(vec![kv_page]);
    }

    /// Releases the resume-snapshot retain held by an admitted sequence once its first step has copied the snapshot into its active slot.
    ///
    /// # Errors
    ///
    /// Returns [`KvMemoryError::SequencePagesNotReleased`] when the prefix cache cannot release the snapshot retain.
    pub fn release_resume_snapshot_retain(
        &mut self,
        node_id: PrefixNodeId,
    ) -> Result<(), KvMemoryError> {
        self.prefix_cache
            .release_snapshot(node_id)
            .map_err(KvMemoryError::SequencePagesNotReleased)
    }

    /// # Errors
    ///
    /// Returns the [`KvMemoryError`] of a resumable prefix the prefix cache cannot look up, retain or release, or of evictable pages it cannot reclaim.
    pub fn reserve_sequence(
        &mut self,
        prompt_token_ids: &[u32],
        demand: KvPageDemand,
    ) -> Result<SequenceMemoryReservationOutcome, KvMemoryError> {
        self.prefix_cache
            .longest_resumable_prefix(prompt_token_ids)
            .map_err(KvMemoryError::ResumablePrefixLookupFailed)
            .and_then(|resumable_prefix| {
                let had_resumable_prefix = resumable_prefix.token_count > 0;

                self.try_reserve_with_prefix(resumable_prefix, demand)
                    .and_then(|outcome| match outcome {
                        SequenceMemoryReservationOutcome::NotEnoughKvPages { .. }
                            if had_resumable_prefix =>
                        {
                            self.try_reserve_with_prefix(ResumablePrefix::default(), demand)
                        }
                        other_outcome => Ok(other_outcome),
                    })
            })
    }

    /// Returns uncommitted snapshot storage pages or slots back to the reservation pool.
    pub fn return_uncommitted_snapshot_storage(&mut self, snapshot_pages: Vec<u32>) {
        self.release_snapshot_storage(snapshot_pages);
    }

    /// Allocates one KV page on demand, reclaiming evictable cache entries if needed.
    ///
    /// # Errors
    ///
    /// Returns [`KvMemoryError::EvictablePagesNotReclaimed`] when evictable entries cannot be reclaimed.
    pub fn try_reserve_kv_page(&mut self) -> Result<Option<u32>, KvMemoryError> {
        let reclaimed = if self.reservations.unreserved_kv_page_count() == 0
            && self.evictable_kv_pool_pages() > 0
        {
            self.reclaim_kv_pool_pages(1)
        } else {
            Ok(())
        };

        reclaimed.map(|()| self.reservations.reserve_single_kv_page())
    }

    /// Reserves storage for one recurrent-state snapshot, reclaiming superseded or LRU unretained snapshots first when full.
    ///
    /// # Errors
    ///
    /// Returns [`KvMemoryError::EvictablePagesNotReclaimed`] when evictable cache entries cannot be reclaimed.
    pub fn try_reserve_state_snapshot_storage(
        &mut self,
    ) -> Result<KvPagesReservationOutcome, KvMemoryError> {
        if self.uses_dedicated_snapshot_slots {
            let reclaimed = if self.reservations.unreserved_snapshot_slot_count() == 0
                && self.prefix_cache.evictable_snapshot_page_count() > 0
            {
                self.prefix_cache
                    .reclaim_snapshots(1)
                    .map_err(KvMemoryError::EvictablePagesNotReclaimed)
                    .map(|reclaimed_slots| self.release_snapshot_storage(reclaimed_slots))
            } else {
                Ok(())
            };

            return reclaimed.map(|()| {
                self.reservations.reserve_snapshot_slot().map_or(
                    KvPagesReservationOutcome::NotEnoughUnreservedKvPages {
                        required: 1,
                        unreserved: 0,
                    },
                    |snapshot_slot| KvPagesReservationOutcome::Reserved {
                        kv_pages: vec![snapshot_slot],
                    },
                )
            });
        }

        let shortfall = self
            .kv_pages_per_recurrent_state
            .saturating_sub(self.reservations.unreserved_kv_page_count());
        let reclaimed =
            if shortfall > 0 && shortfall <= self.prefix_cache.evictable_total_page_count() {
                self.reclaim_kv_pool_pages(shortfall)
            } else {
                Ok(())
            };

        reclaimed.map(|()| {
            self.reservations
                .reserve_kv_pages(self.kv_pages_per_recurrent_state)
        })
    }

    fn attach_state_snapshot(
        &mut self,
        node_id: PrefixNodeId,
        snapshot_pages: Vec<u32>,
        protect_from_superseding: bool,
    ) -> Result<(), KvMemoryError> {
        let attachment = if protect_from_superseding {
            self.prefix_cache
                .attach_protected_snapshot(node_id, snapshot_pages)
        } else {
            self.prefix_cache.attach_snapshot(node_id, snapshot_pages)
        };

        attachment
            .map_err(KvMemoryError::StateSnapshotNotAttached)
            .map(|outcome| {
                if let StateSnapshotAttachment::NotNeeded {
                    unused_snapshot_pages,
                } = outcome
                {
                    self.release_snapshot_storage(unused_snapshot_pages);
                }
            })
    }

    const fn evictable_kv_pool_pages(&self) -> u64 {
        if self.uses_dedicated_snapshot_slots {
            self.prefix_cache.evictable_kv_page_count()
        } else {
            self.prefix_cache.evictable_total_page_count()
        }
    }

    fn reclaim_kv_pool_pages(&mut self, min_kv_pool_pages: u64) -> Result<(), KvMemoryError> {
        let remaining_after_snapshots = if self.uses_dedicated_snapshot_slots {
            Ok(min_kv_pool_pages)
        } else {
            self.prefix_cache
                .reclaim_snapshots(min_kv_pool_pages)
                .map_err(KvMemoryError::EvictablePagesNotReclaimed)
                .map(|reclaimed_snapshot_pages| {
                    let reclaimed_count = reclaimed_snapshot_pages.len() as u64;

                    self.reservations.release_kv_pages(reclaimed_snapshot_pages);

                    min_kv_pool_pages.saturating_sub(reclaimed_count)
                })
        };

        remaining_after_snapshots.and_then(|remaining| {
            if remaining > 0 {
                self.prefix_cache
                    .reclaim_kv_pages(remaining)
                    .map_err(KvMemoryError::EvictablePagesNotReclaimed)
                    .map(
                        |ReclaimedCachePages {
                             kv_pages,
                             snapshot_pages,
                         }| {
                            self.reservations.release_kv_pages(kv_pages);
                            self.release_snapshot_storage(snapshot_pages);
                        },
                    )
            } else {
                Ok(())
            }
        })
    }

    fn release_snapshot_storage(&mut self, snapshot_pages: Vec<u32>) {
        if self.uses_dedicated_snapshot_slots {
            self.reservations.release_snapshot_slots(snapshot_pages);
        } else {
            self.reservations.release_kv_pages(snapshot_pages);
        }
    }

    fn release_unreserved_prefix(
        &mut self,
        node_path: &[PrefixNodeId],
        retained_resume_snapshot_node: Option<PrefixNodeId>,
    ) -> Result<(), KvMemoryError> {
        let snapshot_release = retained_resume_snapshot_node.map_or(Ok(()), |node_id| {
            self.prefix_cache
                .release_snapshot(node_id)
                .map_err(KvMemoryError::ResumablePrefixNotReleased)
        });
        let path_release = self
            .prefix_cache
            .release(node_path)
            .map_err(KvMemoryError::ResumablePrefixNotReleased);

        snapshot_release.and(path_release)
    }

    fn try_reserve_with_prefix(
        &mut self,
        resumable_prefix: ResumablePrefix,
        demand: KvPageDemand,
    ) -> Result<SequenceMemoryReservationOutcome, KvMemoryError> {
        let retained_resume_snapshot_node = (resumable_prefix.token_count > 0)
            .then(|| resumable_prefix.node_path.last().copied())
            .flatten();

        self.prefix_cache
            .retain(&resumable_prefix.node_path)
            .and_then(|()| {
                retained_resume_snapshot_node
                    .map_or(Ok(()), |node_id| self.prefix_cache.retain_snapshot(node_id))
            })
            .map_err(KvMemoryError::ResumablePrefixNotRetained)
            .and_then(|()| {
                let net_demand =
                    demand.without_shared_kv_pages(resumable_prefix.kv_page_table.len() as u64);
                let evictable_total_page_count = self.evictable_kv_pool_pages();
                let shortfall = net_demand
                    .page_count()
                    .saturating_sub(self.reservations.unreserved_kv_page_count());
                let reclaimed = if shortfall > 0
                    && shortfall <= evictable_total_page_count
                    && self.reservations.unreserved_sequence_slot_count() > 0
                {
                    self.reclaim_kv_pool_pages(shortfall)
                } else {
                    Ok(())
                };

                reclaimed.and_then(|()| match self.reservations.reserve_sequence(net_demand) {
                    SequenceReservationOutcome::Reserved(reservation) => {
                        Ok(SequenceMemoryReservationOutcome::Reserved(SequenceMemory {
                            reservation,
                            resumable_prefix,
                        }))
                    }
                    SequenceReservationOutcome::NotEnoughUnreservedKvPages {
                        required,
                        unreserved,
                    } => self
                        .release_unreserved_prefix(
                            &resumable_prefix.node_path,
                            retained_resume_snapshot_node,
                        )
                        .map(|()| SequenceMemoryReservationOutcome::NotEnoughKvPages {
                            required,
                            available: unreserved.saturating_add(evictable_total_page_count),
                        }),
                    SequenceReservationOutcome::NoUnreservedSequenceSlot => self
                        .release_unreserved_prefix(
                            &resumable_prefix.node_path,
                            retained_resume_snapshot_node,
                        )
                        .map(|()| SequenceMemoryReservationOutcome::NoUnreservedSequenceSlot),
                })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_prefix_cache::kv_page_insertion::KvPageInsertion;
    use mist_prefix_cache::prefix_node_id::PrefixNodeId;
    use mist_prefix_cache::prefix_parent::PrefixParent;
    use mist_prefix_cache::resumable_prefix::ResumablePrefix;
    use mist_sequence_memory_reservations::kv_page_demand::KvPageDemand;
    use mist_sequence_memory_reservations::kv_pages_reservation_outcome::KvPagesReservationOutcome;
    use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
    use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
    use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
    use mist_serving_capacity_plan_tests::tiny_backend_profile::tiny_backend_profile;
    use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;

    use super::KvMemory;
    use crate::sequence_memory::SequenceMemory;
    use crate::sequence_memory_reservation_outcome::SequenceMemoryReservationOutcome;

    fn kv_memory() -> KvMemory {
        KvMemory::new(
            SequenceMemoryReservations::new(&tiny_capacity_plan(), &tiny_backend_profile())
                .unwrap(),
            &tiny_capacity_plan(),
            NonZeroUsize::try_from(tiny_backend_profile().tokens_per_kv_page).unwrap(),
        )
    }

    fn dual_pool_kv_memory(kv_page_count: u64, snapshot_slot_count: u64) -> KvMemory {
        let capacity_plan = CapacityPlan {
            kv_page_count,
            kv_pages_per_recurrent_state: 0,
            recurrent_state_slot_count: 2,
            recurrent_state_snapshot_slot_count: snapshot_slot_count,
            ..tiny_capacity_plan()
        };
        let mut backend_profile = tiny_backend_profile();
        backend_profile.kv_pages_per_recurrent_state = 0;

        KvMemory::new(
            SequenceMemoryReservations::new(&capacity_plan, &backend_profile).unwrap(),
            &capacity_plan,
            NonZeroUsize::try_from(backend_profile.tokens_per_kv_page).unwrap(),
        )
    }

    fn demand(worst_case_sequence_tokens: u64) -> KvPageDemand {
        SequenceMemoryReservations::new(&tiny_capacity_plan(), &tiny_backend_profile())
            .unwrap()
            .kv_page_demand(worst_case_sequence_tokens, 0)
            .unwrap()
    }

    fn dual_pool_demand(kv_page_count: u64, snapshot_slot_count: u64, tokens: u64) -> KvPageDemand {
        let capacity_plan = CapacityPlan {
            kv_page_count,
            kv_pages_per_recurrent_state: 0,
            recurrent_state_slot_count: 2,
            recurrent_state_snapshot_slot_count: snapshot_slot_count,
            ..tiny_capacity_plan()
        };
        let mut backend_profile = tiny_backend_profile();
        backend_profile.kv_pages_per_recurrent_state = 0;

        SequenceMemoryReservations::new(&capacity_plan, &backend_profile)
            .unwrap()
            .kv_page_demand(tokens, 0)
            .unwrap()
    }

    fn admitted(admission: SequenceMemoryReservationOutcome) -> SequenceMemory {
        match admission {
            SequenceMemoryReservationOutcome::Reserved(sequence_memory) => Some(sequence_memory),
            SequenceMemoryReservationOutcome::NotEnoughKvPages { .. }
            | SequenceMemoryReservationOutcome::NoUnreservedSequenceSlot => None,
        }
        .unwrap()
    }

    fn cached_node(insertion: KvPageInsertion) -> PrefixNodeId {
        match insertion {
            KvPageInsertion::Inserted { node_id }
            | KvPageInsertion::AlreadyCached { node_id, .. } => node_id,
        }
    }

    fn snapshot_pages(reservation: KvPagesReservationOutcome) -> Vec<u32> {
        match reservation {
            KvPagesReservationOutcome::Reserved { kv_pages } => Some(kv_pages),
            KvPagesReservationOutcome::NotEnoughUnreservedKvPages { .. } => None,
        }
        .unwrap()
    }

    fn memory_with_a_finished_resumable_prefix() -> KvMemory {
        let mut memory = kv_memory();
        let first = admitted(
            memory
                .reserve_sequence(&[1, 2, 3, 4, 5], demand(6))
                .unwrap(),
        );
        let node_id = cached_node(
            memory
                .cache_filled_kv_page(PrefixParent::Root, vec![1, 2], 0)
                .unwrap(),
        );
        let snapshot_pages = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());

        memory
            .cache_state_snapshot(node_id, snapshot_pages)
            .unwrap();
        memory
            .release(
                SequenceReservation {
                    sequence_slot: first.reservation.sequence_slot,
                    kv_pages: vec![1, 2],
                    recurrent_state_pages: first.reservation.recurrent_state_pages,
                    private_snapshot_kv_pages: Vec::new(),
                },
                &[node_id],
                None,
            )
            .unwrap();

        memory
    }

    #[test]
    fn admission_resumes_from_a_resumable_prefix_and_its_snapshot() {
        let mut memory = memory_with_a_finished_resumable_prefix();

        assert_eq!(
            memory
                .reserve_sequence(&[1, 2, 3, 4, 5], demand(6))
                .unwrap(),
            SequenceMemoryReservationOutcome::Reserved(SequenceMemory {
                reservation: SequenceReservation {
                    sequence_slot: 0,
                    kv_pages: vec![1, 2],
                    recurrent_state_pages: vec![3],
                    private_snapshot_kv_pages: Vec::new(),
                },
                resumable_prefix: ResumablePrefix {
                    token_count: 2,
                    node_path: vec![PrefixNodeId { creation_serial: 0 }],
                    kv_page_table: vec![0],
                    resume_snapshot_pages: vec![4],
                },
            })
        );
    }

    #[test]
    fn admission_evicts_the_unretained_cached_pages_it_needs() {
        let mut memory = memory_with_a_finished_resumable_prefix();
        let _occupying = admitted(memory.reserve_sequence(&[9], demand(1)).unwrap());

        assert_eq!(
            admitted(memory.reserve_sequence(&[7, 8, 9], demand(6)).unwrap()).reservation,
            SequenceReservation {
                sequence_slot: 1,
                kv_pages: vec![0, 3, 4],
                recurrent_state_pages: vec![5],
                private_snapshot_kv_pages: Vec::new(),
            }
        );
    }

    #[test]
    fn admission_falls_back_cold_when_resumable_prefix_would_pin_needed_pages() {
        let capacity_plan = CapacityPlan {
            kv_page_count: 8,
            kv_pages_per_recurrent_state: 2,
            max_kv_pages_per_sequence: 5,
            ..tiny_capacity_plan()
        };
        let mut backend_profile = tiny_backend_profile();
        backend_profile.kv_pages_per_recurrent_state = 2;
        backend_profile.max_kv_pages_per_sequence = 5;
        let reservations =
            SequenceMemoryReservations::new(&capacity_plan, &backend_profile).unwrap();
        let demand_two = reservations.kv_page_demand(2, 0).unwrap();
        let demand_four = reservations.kv_page_demand(4, 0).unwrap();
        let demand_ten = reservations.kv_page_demand(10, 0).unwrap();
        let mut memory = KvMemory::new(
            reservations,
            &capacity_plan,
            NonZeroUsize::try_from(backend_profile.tokens_per_kv_page).unwrap(),
        );
        let first = admitted(memory.reserve_sequence(&[1, 2], demand_two).unwrap());
        let node_one = cached_node(
            memory
                .cache_filled_kv_page(
                    PrefixParent::Root,
                    vec![1, 2],
                    *first.reservation.kv_pages.first().unwrap(),
                )
                .unwrap(),
        );
        let snapshot_one = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        memory.cache_state_snapshot(node_one, snapshot_one).unwrap();
        memory
            .release(
                SequenceReservation {
                    sequence_slot: first.reservation.sequence_slot,
                    kv_pages: Vec::new(),
                    recurrent_state_pages: first.reservation.recurrent_state_pages,
                    private_snapshot_kv_pages: Vec::new(),
                },
                &[node_one],
                None,
            )
            .unwrap();

        let second = admitted(memory.reserve_sequence(&[1, 2, 3, 4], demand_four).unwrap());
        memory.release_resume_snapshot_retain(node_one).unwrap();
        let node_two = cached_node(
            memory
                .cache_filled_kv_page(
                    PrefixParent::Node { node_id: node_one },
                    vec![3, 4],
                    *second.reservation.kv_pages.first().unwrap(),
                )
                .unwrap(),
        );
        let snapshot_two = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        memory.cache_state_snapshot(node_two, snapshot_two).unwrap();
        memory
            .release(
                SequenceReservation {
                    sequence_slot: second.reservation.sequence_slot,
                    kv_pages: Vec::new(),
                    recurrent_state_pages: second.reservation.recurrent_state_pages,
                    private_snapshot_kv_pages: Vec::new(),
                },
                &[node_one, node_two],
                None,
            )
            .unwrap();

        let fallback = admitted(
            memory
                .reserve_sequence(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], demand_ten)
                .unwrap(),
        );

        assert_eq!(fallback.resumable_prefix, ResumablePrefix::default());
        assert_eq!(fallback.reservation.kv_pages.len(), 5);
    }

    #[test]
    fn request_that_does_not_fit_even_after_eviction_is_not_admitted() {
        let mut memory = kv_memory();
        let _first = memory.reserve_sequence(&[1], demand(6)).unwrap();

        assert_eq!(
            memory.reserve_sequence(&[7], demand(6)).unwrap(),
            SequenceMemoryReservationOutcome::NotEnoughKvPages {
                required: 4,
                available: 2,
            }
        );
    }

    #[test]
    fn snapshot_reservation_reclaims_evictable_entries_when_unified_cache_is_full() {
        let mut memory = memory_with_a_finished_resumable_prefix();
        let _occupying = admitted(memory.reserve_sequence(&[9], demand(6)).unwrap());

        assert_eq!(memory.occupancy().unreserved_kv_pages, 0);
        assert_eq!(
            snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap()).len(),
            1
        );
    }

    #[test]
    fn dual_pool_allocates_kv_pages_and_snapshot_slots_independently() {
        let mut memory = dual_pool_kv_memory(3, 1);
        let first = admitted(
            memory
                .reserve_sequence(&[1, 2, 3], dual_pool_demand(3, 1, 2))
                .unwrap(),
        );
        let first_kv_page = *first.reservation.kv_pages.first().unwrap();
        let node_one = cached_node(
            memory
                .cache_filled_kv_page(PrefixParent::Root, vec![1, 2], first_kv_page)
                .unwrap(),
        );
        let slot_zero = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        assert_eq!(slot_zero, vec![0]);

        assert_eq!(
            memory.try_reserve_state_snapshot_storage().unwrap(),
            KvPagesReservationOutcome::NotEnoughUnreservedKvPages {
                required: 1,
                unreserved: 0,
            }
        );

        memory.cache_state_snapshot(node_one, slot_zero).unwrap();
        memory.cache_state_snapshot(node_one, vec![99]).unwrap();
        let recycled_unused = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        assert_eq!(recycled_unused, vec![99]);

        memory
            .release(
                SequenceReservation {
                    sequence_slot: first.reservation.sequence_slot,
                    kv_pages: Vec::new(),
                    recurrent_state_pages: Vec::new(),
                    private_snapshot_kv_pages: Vec::new(),
                },
                &[node_one],
                None,
            )
            .unwrap();

        assert_eq!(memory.occupancy().evictable_kv_pages, 1);
        assert_eq!(
            snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap()),
            vec![0]
        );

        let extra_one = memory.try_reserve_kv_page().unwrap().unwrap();
        let extra_two = memory.try_reserve_kv_page().unwrap().unwrap();
        let reclaimed_page = memory.try_reserve_kv_page().unwrap().unwrap();
        assert_eq!(
            [extra_one, extra_two, reclaimed_page],
            [1, 2, first_kv_page]
        );
        assert_eq!(memory.try_reserve_kv_page().unwrap(), None);
    }

    #[test]
    fn unneeded_snapshot_pages_return_to_the_unreserved_pages() {
        let mut memory = kv_memory();
        let node_id = cached_node(
            memory
                .cache_filled_kv_page(PrefixParent::Root, vec![1, 2], 0)
                .unwrap(),
        );
        let first_pages = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        let second_pages = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());

        memory.cache_state_snapshot(node_id, first_pages).unwrap();
        memory
            .cache_state_snapshot(node_id, second_pages.clone())
            .unwrap();

        assert_eq!(
            snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap()),
            second_pages
        );
    }

    #[test]
    fn dual_pool_reclaims_superseded_snapshot_while_sequence_stays_retained_unless_resume_pinned() {
        let mut memory = dual_pool_kv_memory(4, 2);
        let first = admitted(
            memory
                .reserve_sequence(&[1, 2, 3, 4, 5, 6], dual_pool_demand(4, 2, 6))
                .unwrap(),
        );
        let page_zero = *first.reservation.kv_pages.first().unwrap();
        let page_one = *first.reservation.kv_pages.get(1).unwrap();
        let page_two = *first.reservation.kv_pages.get(2).unwrap();

        let node_one = cached_node(
            memory
                .cache_filled_kv_page(PrefixParent::Root, vec![1, 2], page_zero)
                .unwrap(),
        );
        let slot_zero = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        memory.cache_state_snapshot(node_one, slot_zero).unwrap();

        let resuming = admitted(
            memory
                .reserve_sequence(&[1, 2, 9], dual_pool_demand(4, 2, 2))
                .unwrap(),
        );
        assert_eq!(resuming.resumable_prefix.node_path, vec![node_one]);

        let node_two = cached_node(
            memory
                .cache_filled_kv_page(
                    PrefixParent::Node { node_id: node_one },
                    vec![3, 4],
                    page_one,
                )
                .unwrap(),
        );
        let slot_one = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        memory.cache_state_snapshot(node_two, slot_one).unwrap();

        assert!(matches!(
            memory.try_reserve_state_snapshot_storage().unwrap(),
            KvPagesReservationOutcome::NotEnoughUnreservedKvPages { .. }
        ));

        memory.release_resume_snapshot_retain(node_one).unwrap();
        let recycled_slot = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        assert_eq!(recycled_slot, vec![0]);
        memory.return_uncommitted_snapshot_storage(recycled_slot);
        let recycled_slot = snapshot_pages(memory.try_reserve_state_snapshot_storage().unwrap());
        assert_eq!(recycled_slot, vec![0]);

        let node_three = cached_node(
            memory
                .cache_filled_kv_page(
                    PrefixParent::Node { node_id: node_two },
                    vec![5, 6],
                    page_two,
                )
                .unwrap(),
        );
        memory
            .cache_state_snapshot(node_three, recycled_slot)
            .unwrap();
        memory
            .release(
                resuming.reservation,
                &resuming.resumable_prefix.node_path,
                None,
            )
            .unwrap();
        memory
            .release(
                SequenceReservation {
                    sequence_slot: first.reservation.sequence_slot,
                    kv_pages: Vec::new(),
                    recurrent_state_pages: Vec::new(),
                    private_snapshot_kv_pages: Vec::new(),
                },
                &[node_one, node_two, node_three],
                None,
            )
            .unwrap();
    }

    #[test]
    fn release_deduplicated_kv_page_returns_page_to_unreserved_pool() {
        let mut memory = kv_memory();
        let page = memory.try_reserve_kv_page().unwrap().unwrap();
        let before_release = memory.occupancy().unreserved_kv_pages;

        memory.release_deduplicated_kv_page(page);

        assert_eq!(memory.occupancy().unreserved_kv_pages, before_release + 1);
    }
}
