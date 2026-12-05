use std::num::NonZeroUsize;

use mist_prefix_cache::kv_page_insertion::KvPageInsertion;
use mist_prefix_cache::prefix_cache::PrefixCache;
use mist_prefix_cache::prefix_node_id::PrefixNodeId;
use mist_prefix_cache::prefix_parent::PrefixParent;
use mist_prefix_cache::state_snapshot_attachment::StateSnapshotAttachment;
use mist_sequence_memory_reservations::kv_page_demand::KvPageDemand;
use mist_sequence_memory_reservations::kv_pages_reservation_outcome::KvPagesReservationOutcome;
use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
use mist_sequence_memory_reservations::sequence_reservation_outcome::SequenceReservationOutcome;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::kv_memory_occupancy::KvMemoryOccupancy;
use crate::sequence_memory::SequenceMemory;
use crate::sequence_memory_reservation_outcome::SequenceMemoryReservationOutcome;

#[derive(Clone, Debug)]
pub struct KvMemory {
    reservations: SequenceMemoryReservations,
    prefix_cache: PrefixCache,
    kv_pages_per_recurrent_state: u64,
}

impl KvMemory {
    #[must_use]
    pub const fn new(
        reservations: SequenceMemoryReservations,
        &CapacityPlan {
            kv_pages_per_recurrent_state,
            ..
        }: &CapacityPlan,
        tokens_per_kv_page: NonZeroUsize,
    ) -> Self {
        Self {
            reservations,
            prefix_cache: PrefixCache::new(tokens_per_kv_page),
            kv_pages_per_recurrent_state,
        }
    }

    pub fn cache_filled_kv_page(
        &mut self,
        parent: PrefixParent,
        page_token_ids: Vec<u32>,
        kv_page: u32,
    ) -> KvPageInsertion {
        self.prefix_cache
            .retain_kv_page(parent, page_token_ids, kv_page)
    }

    pub fn cache_state_snapshot(&mut self, node_id: PrefixNodeId, snapshot_kv_pages: Vec<u32>) {
        if let StateSnapshotAttachment::NotNeeded {
            unused_snapshot_kv_pages,
        } = self
            .prefix_cache
            .attach_snapshot(node_id, snapshot_kv_pages)
        {
            self.reservations.release_kv_pages(unused_snapshot_kv_pages);
        }
    }

    #[must_use]
    pub fn occupancy(&self) -> KvMemoryOccupancy {
        KvMemoryOccupancy {
            unreserved_kv_pages: self.reservations.unreserved_kv_page_count(),
            evictable_kv_pages: self.prefix_cache.evictable_page_count(),
            unreserved_sequence_slots: self.reservations.unreserved_sequence_slot_count(),
        }
    }

    pub fn release(
        &mut self,
        reservation: SequenceReservation,
        referenced_node_path: &[PrefixNodeId],
    ) {
        self.prefix_cache.release(referenced_node_path);
        self.reservations.release_sequence(reservation);
    }

    pub fn reserve_sequence(
        &mut self,
        prompt_token_ids: &[u32],
        demand: KvPageDemand,
    ) -> SequenceMemoryReservationOutcome {
        let resumable_prefix = self.prefix_cache.longest_resumable_prefix(prompt_token_ids);

        self.prefix_cache.retain(&resumable_prefix.node_path);

        let demand = demand.without_shared_kv_pages(resumable_prefix.kv_page_table.len() as u64);
        let evictable_page_count = self.prefix_cache.evictable_page_count();
        let shortfall = demand
            .page_count()
            .saturating_sub(self.reservations.unreserved_kv_page_count());

        if shortfall > 0
            && shortfall <= evictable_page_count
            && self.reservations.unreserved_sequence_slot_count() > 0
        {
            self.reservations
                .release_kv_pages(self.prefix_cache.reclaim_pages(shortfall));
        }

        match self.reservations.reserve_sequence(demand) {
            SequenceReservationOutcome::Reserved(reservation) => {
                SequenceMemoryReservationOutcome::Reserved(SequenceMemory {
                    reservation,
                    resumable_prefix,
                })
            }
            SequenceReservationOutcome::NotEnoughUnreservedKvPages {
                required,
                unreserved,
            } => {
                self.prefix_cache.release(&resumable_prefix.node_path);

                SequenceMemoryReservationOutcome::NotEnoughKvPages {
                    required,
                    available: unreserved.saturating_add(evictable_page_count),
                }
            }
            SequenceReservationOutcome::NoUnreservedSequenceSlot => {
                self.prefix_cache.release(&resumable_prefix.node_path);

                SequenceMemoryReservationOutcome::NoUnreservedSequenceSlot
            }
        }
    }

    pub fn try_reserve_state_snapshot_pages(&mut self) -> KvPagesReservationOutcome {
        self.reservations
            .reserve_kv_pages(self.kv_pages_per_recurrent_state)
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

    fn demand(worst_case_sequence_tokens: u64) -> KvPageDemand {
        SequenceMemoryReservations::new(&tiny_capacity_plan(), &tiny_backend_profile())
            .unwrap()
            .kv_page_demand(worst_case_sequence_tokens, 0)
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
        let snapshot_kv_pages = snapshot_pages(memory.try_reserve_state_snapshot_pages());

        memory.cache_state_snapshot(node_id, snapshot_kv_pages);
        memory.release(
            SequenceReservation {
                sequence_slot: first.reservation.sequence_slot,
                kv_pages: vec![1, 2],
                recurrent_state_pages: first.reservation.recurrent_state_pages,
                private_snapshot_kv_pages: Vec::new(),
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
                    resume_snapshot_kv_pages: vec![4],
                },
            })
        );
    }

    #[test]
    fn admission_evicts_the_unretained_cached_pages_it_needs() {
        let mut memory = memory_with_a_finished_resumable_prefix();
        let _occupying = admitted(memory.reserve_sequence(&[9], demand(1)));

        assert_eq!(
            admitted(memory.reserve_sequence(&[7, 8, 9], demand(6))).reservation,
            SequenceReservation {
                sequence_slot: 1,
                kv_pages: vec![0, 3, 4],
                recurrent_state_pages: vec![5],
                private_snapshot_kv_pages: Vec::new(),
            }
        );
    }

    #[test]
    fn request_that_does_not_fit_even_after_eviction_is_not_admitted() {
        let mut memory = kv_memory();
        let _first = memory.reserve_sequence(&[1], demand(6));

        assert_eq!(
            memory.reserve_sequence(&[7], demand(6)),
            SequenceMemoryReservationOutcome::NotEnoughKvPages {
                required: 4,
                available: 2,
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
