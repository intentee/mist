use std::num::NonZeroUsize;

use mist_backend::backend_profile::BackendProfile;
use mist_prefix_cache::kv_page_insertion::KvPageInsertion;
use mist_prefix_cache::prefix_cache::PrefixCache;
use mist_prefix_cache::prefix_node_id::PrefixNodeId;
use mist_prefix_cache::prefix_parent::PrefixParent;
use mist_prefix_cache::state_snapshot_attachment::StateSnapshotAttachment;
use mist_sequence_memory_reservations::kv_page_demand::KvPageDemand;
use mist_sequence_memory_reservations::kv_pages_reservation_outcome::KvPagesReservationOutcome;
use mist_sequence_memory_reservations::reservation_outcome::ReservationOutcome;
use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::kv_memory_error::KvMemoryError;
use crate::kv_memory_occupancy::KvMemoryOccupancy;
use crate::sequence_memory::SequenceMemory;
use crate::sequence_memory_reservation::SequenceMemoryReservation;

#[derive(Clone, Debug)]
pub struct KvMemory {
    reservations: SequenceMemoryReservations,
    prefix_cache: PrefixCache,
    kv_pages_per_state_snapshot: u64,
}

impl KvMemory {
    /// # Errors
    ///
    /// Returns [`KvMemoryError::TokensPerKvPageExceedsUsize`] when the backend's KV page size does not fit `usize`.
    pub fn new(
        reservations: SequenceMemoryReservations,
        &CapacityPlan {
            kv_pages_per_state_snapshot,
            ..
        }: &CapacityPlan,
        &BackendProfile {
            tokens_per_kv_page, ..
        }: &BackendProfile,
    ) -> Result<Self, KvMemoryError> {
        NonZeroUsize::try_from(tokens_per_kv_page)
            .map(|tokens_per_kv_page| Self {
                reservations,
                prefix_cache: PrefixCache::new(tokens_per_kv_page),
                kv_pages_per_state_snapshot,
            })
            .map_err(KvMemoryError::TokensPerKvPageExceedsUsize)
    }

    pub fn cache_filled_kv_page(
        &mut self,
        parent: PrefixParent,
        page_token_ids: Vec<u32>,
        kv_page: u32,
    ) -> KvPageInsertion {
        let insertion = self
            .prefix_cache
            .insert_kv_page(parent, page_token_ids, kv_page);

        match insertion {
            KvPageInsertion::Inserted { node_id } | KvPageInsertion::AlreadyCached { node_id } => {
                self.prefix_cache.retain(&[node_id]);
            }
        }

        insertion
    }

    pub fn cache_state_snapshot(&mut self, node_id: PrefixNodeId, state_pages: Vec<u32>) {
        if let StateSnapshotAttachment::NotNeeded { unused_state_pages } =
            self.prefix_cache.attach_snapshot(node_id, state_pages)
        {
            self.reservations.release_kv_pages(unused_state_pages);
        }
    }

    #[must_use]
    pub fn occupancy(&self) -> KvMemoryOccupancy {
        KvMemoryOccupancy {
            unreserved_kv_pages: self.reservations.unreserved_kv_page_count(),
            evictable_kv_pages: self.prefix_cache.evictable_page_count(),
            unreserved_state_slots: self.reservations.unreserved_state_slot_count(),
        }
    }

    pub fn release(
        &mut self,
        reservation: SequenceReservation,
        referenced_node_path: &[PrefixNodeId],
    ) {
        self.prefix_cache.release(referenced_node_path);
        self.reservations.release(reservation);
    }

    pub fn reserve_sequence(
        &mut self,
        prompt_token_ids: &[u32],
        demand: KvPageDemand,
    ) -> SequenceMemoryReservation {
        let resumable_prefix = self.prefix_cache.longest_resumable_prefix(prompt_token_ids);

        self.prefix_cache.retain(&resumable_prefix.node_path);

        let demand = demand.without_shared_kv_pages(resumable_prefix.kv_page_table.len() as u64);
        let evictable_page_count = self.prefix_cache.evictable_page_count();
        let shortfall = demand
            .kv_pages()
            .saturating_sub(self.reservations.unreserved_kv_page_count());

        if shortfall > 0
            && shortfall <= evictable_page_count
            && self.reservations.unreserved_state_slot_count() > 0
        {
            self.reservations
                .release_kv_pages(self.prefix_cache.reclaim_pages(shortfall));
        }

        match self.reservations.reserve(demand) {
            ReservationOutcome::Reserved(reservation) => {
                SequenceMemoryReservation::Reserved(SequenceMemory {
                    reservation,
                    resumable_prefix,
                })
            }
            ReservationOutcome::NotEnoughUnreservedKvPages {
                required,
                unreserved,
            } => {
                self.prefix_cache.release(&resumable_prefix.node_path);

                SequenceMemoryReservation::NotEnoughKvPages {
                    required,
                    available: unreserved.saturating_add(evictable_page_count),
                }
            }
            ReservationOutcome::NoUnreservedStateSlot => {
                self.prefix_cache.release(&resumable_prefix.node_path);

                SequenceMemoryReservation::NoUnreservedStateSlot
            }
        }
    }

    pub fn try_reserve_state_snapshot_pages(&mut self) -> KvPagesReservationOutcome {
        self.reservations
            .reserve_kv_pages(self.kv_pages_per_state_snapshot)
    }
}

#[cfg(test)]
mod tests {
    use mist_prefix_cache::kv_page_insertion::KvPageInsertion;
    use mist_prefix_cache::prefix_node_id::PrefixNodeId;
    use mist_prefix_cache::prefix_parent::PrefixParent;
    use mist_prefix_cache::resumable_prefix::ResumablePrefix;
    use mist_sequence_memory_reservations::kv_page_demand::KvPageDemand;
    use mist_sequence_memory_reservations::kv_pages_reservation_outcome::KvPagesReservationOutcome;
    use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
    use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
    use mist_serving_capacity_plan_tests::tiny_backend_profile::tiny_backend_profile;
    use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;

    use super::KvMemory;
    use crate::sequence_memory::SequenceMemory;
    use crate::sequence_memory_reservation::SequenceMemoryReservation;

    fn kv_memory() -> KvMemory {
        KvMemory::new(
            SequenceMemoryReservations::new(&tiny_capacity_plan(), &tiny_backend_profile())
                .unwrap(),
            &tiny_capacity_plan(),
            &tiny_backend_profile(),
        )
        .unwrap()
    }

    fn demand(worst_case_sequence_tokens: u64) -> KvPageDemand {
        SequenceMemoryReservations::new(&tiny_capacity_plan(), &tiny_backend_profile())
            .unwrap()
            .kv_page_demand(worst_case_sequence_tokens)
            .unwrap()
    }

    fn admitted(admission: SequenceMemoryReservation) -> SequenceMemory {
        match admission {
            SequenceMemoryReservation::Reserved(sequence_memory) => Some(sequence_memory),
            SequenceMemoryReservation::NotEnoughKvPages { .. }
            | SequenceMemoryReservation::NoUnreservedStateSlot => None,
        }
        .unwrap()
    }

    fn cached_node(insertion: KvPageInsertion) -> PrefixNodeId {
        match insertion {
            KvPageInsertion::Inserted { node_id } | KvPageInsertion::AlreadyCached { node_id } => {
                node_id
            }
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
        let first = admitted(memory.reserve_sequence(&[1, 2, 3, 4, 5], demand(6)));
        let node_id = cached_node(memory.cache_filled_kv_page(PrefixParent::Root, vec![1, 2], 0));
        let state_pages = snapshot_pages(memory.try_reserve_state_snapshot_pages());

        memory.cache_state_snapshot(node_id, state_pages);
        memory.release(
            SequenceReservation {
                state_slot: first.reservation.state_slot,
                kv_pages: vec![1, 2],
            },
            &[node_id],
        );

        memory
    }

    #[test]
    fn admission_resumes_from_a_resumable_prefix_and_its_snapshot() {
        let mut memory = memory_with_a_finished_resumable_prefix();

        assert_eq!(
            memory.reserve_sequence(&[1, 2, 3, 4, 5], demand(6)),
            SequenceMemoryReservation::Reserved(SequenceMemory {
                reservation: SequenceReservation {
                    state_slot: 0,
                    kv_pages: vec![1, 2],
                },
                resumable_prefix: ResumablePrefix {
                    token_count: 2,
                    node_path: vec![PrefixNodeId { creation_serial: 0 }],
                    kv_page_table: vec![0],
                    resume_state_pages: vec![3],
                },
            })
        );
    }

    #[test]
    fn admission_evicts_the_unretained_cached_pages_it_needs() {
        let mut memory = memory_with_a_finished_resumable_prefix();

        assert_eq!(
            admitted(memory.reserve_sequence(&[7, 8, 9], demand(6))).reservation,
            SequenceReservation {
                state_slot: 0,
                kv_pages: vec![0, 1, 2],
            }
        );
    }

    #[test]
    fn request_that_does_not_fit_even_after_eviction_is_not_admitted() {
        let mut memory = kv_memory();
        let _first = memory.reserve_sequence(&[1], demand(6));

        assert_eq!(
            memory.reserve_sequence(&[7], demand(6)),
            SequenceMemoryReservation::NotEnoughKvPages {
                required: 3,
                available: 1,
            }
        );
    }

    #[test]
    fn unneeded_snapshot_pages_return_to_the_unreserved_pages() {
        let mut memory = kv_memory();
        let node_id = cached_node(memory.cache_filled_kv_page(PrefixParent::Root, vec![1, 2], 0));
        let first_pages = snapshot_pages(memory.try_reserve_state_snapshot_pages());
        let second_pages = snapshot_pages(memory.try_reserve_state_snapshot_pages());

        memory.cache_state_snapshot(node_id, first_pages);
        memory.cache_state_snapshot(node_id, second_pages.clone());

        assert_eq!(
            snapshot_pages(memory.try_reserve_state_snapshot_pages()),
            second_pages
        );
    }
}
