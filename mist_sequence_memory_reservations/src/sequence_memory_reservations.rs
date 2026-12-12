use std::collections::BTreeSet;
use std::num::NonZeroU64;

use mist_backend::backend_profile::BackendProfile;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::kv_page_demand::KvPageDemand;
use crate::kv_pages_reservation_outcome::KvPagesReservationOutcome;
use crate::sequence_memory_reservations_error::SequenceMemoryReservationsError;
use crate::sequence_reservation::SequenceReservation;
use crate::sequence_reservation_outcome::SequenceReservationOutcome;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SequenceMemoryReservations {
    unreserved_kv_pages: BTreeSet<u32>,
    unreserved_sequence_slots: BTreeSet<u32>,
    unreserved_snapshot_slots: BTreeSet<u32>,
    kv_page_count: u64,
    tokens_per_kv_page: NonZeroU64,
    max_kv_pages_per_sequence: u64,
    kv_pages_per_recurrent_state: u64,
}

impl SequenceMemoryReservations {
    /// # Errors
    ///
    /// Returns [`SequenceMemoryReservationsError`] when any pool count does not fit 32-bit indices.
    pub fn new(
        &CapacityPlan {
            kv_page_count,
            batch_row_capacity,
            kv_pages_per_recurrent_state,
            max_kv_pages_per_sequence,
            recurrent_state_snapshot_slot_count,
            ..
        }: &CapacityPlan,
        &BackendProfile {
            tokens_per_kv_page, ..
        }: &BackendProfile,
    ) -> Result<Self, SequenceMemoryReservationsError> {
        let kv_page_index_count = u32::try_from(kv_page_count)
            .map_err(SequenceMemoryReservationsError::KvPageCountExceedsU32)?;
        let batch_row_capacity = u32::try_from(batch_row_capacity)
            .map_err(SequenceMemoryReservationsError::BatchRowCapacityExceedsU32)?;
        let snapshot_slot_count = u32::try_from(recurrent_state_snapshot_slot_count)
            .map_err(SequenceMemoryReservationsError::RecurrentStateSnapshotSlotCountExceedsU32)?;

        Ok(Self {
            unreserved_kv_pages: (0..kv_page_index_count).collect(),
            unreserved_sequence_slots: (0..batch_row_capacity).collect(),
            unreserved_snapshot_slots: (0..snapshot_slot_count).collect(),
            kv_page_count,
            tokens_per_kv_page,
            max_kv_pages_per_sequence,
            kv_pages_per_recurrent_state,
        })
    }

    /// # Errors
    ///
    /// Returns [`SequenceMemoryReservationsError::WorstCaseExceedsMaxKvPagesPerSequence`] when one sequence can never hold that many tokens, or [`SequenceMemoryReservationsError::DemandExceedsKvPageCount`] when the device cannot hold its KV pages, recurrent state and private snapshots together.
    pub const fn kv_page_demand(
        &self,
        worst_case_sequence_tokens: u64,
        private_snapshot_kv_page_count: u64,
    ) -> Result<KvPageDemand, SequenceMemoryReservationsError> {
        let worst_case_kv_pages =
            worst_case_sequence_tokens.div_ceil(self.tokens_per_kv_page.get());

        if worst_case_kv_pages > self.max_kv_pages_per_sequence {
            return Err(
                SequenceMemoryReservationsError::WorstCaseExceedsMaxKvPagesPerSequence {
                    worst_case_kv_pages,
                    max_kv_pages_per_sequence: self.max_kv_pages_per_sequence,
                },
            );
        }

        let demand = KvPageDemand::new(
            worst_case_kv_pages,
            self.kv_pages_per_recurrent_state,
            private_snapshot_kv_page_count,
        );

        if demand.page_count() > self.kv_page_count {
            return Err(SequenceMemoryReservationsError::DemandExceedsKvPageCount {
                demand_page_count: demand.page_count(),
                kv_page_count: self.kv_page_count,
            });
        }

        Ok(demand)
    }

    pub fn release_kv_pages(&mut self, kv_pages: Vec<u32>) {
        self.unreserved_kv_pages.extend(kv_pages);
    }

    pub fn release_sequence(
        &mut self,
        SequenceReservation {
            sequence_slot,
            kv_pages,
            recurrent_state_pages,
            private_snapshot_kv_pages,
        }: SequenceReservation,
    ) {
        self.unreserved_sequence_slots.insert(sequence_slot);
        self.release_kv_pages(kv_pages);
        self.release_kv_pages(recurrent_state_pages);
        self.release_kv_pages(private_snapshot_kv_pages);
    }

    pub fn release_snapshot_slots(&mut self, snapshot_slots: Vec<u32>) {
        self.unreserved_snapshot_slots.extend(snapshot_slots);
    }

    pub fn reserve_kv_pages(&mut self, required: u64) -> KvPagesReservationOutcome {
        let unreserved = self.unreserved_kv_page_count();

        if required > unreserved {
            return KvPagesReservationOutcome::NotEnoughUnreservedKvPages {
                required,
                unreserved,
            };
        }

        KvPagesReservationOutcome::Reserved {
            kv_pages: self.lowest_unreserved_kv_pages(required),
        }
    }

    pub fn reserve_sequence(&mut self, demand: KvPageDemand) -> SequenceReservationOutcome {
        let required = demand.page_count();
        let unreserved = self.unreserved_kv_page_count();

        if required > unreserved {
            return SequenceReservationOutcome::NotEnoughUnreservedKvPages {
                required,
                unreserved,
            };
        }

        self.unreserved_sequence_slots.pop_first().map_or(
            SequenceReservationOutcome::NoUnreservedSequenceSlot,
            |sequence_slot| {
                SequenceReservationOutcome::Reserved(SequenceReservation {
                    sequence_slot,
                    kv_pages: self.lowest_unreserved_kv_pages(demand.kv_cache_page_count()),
                    recurrent_state_pages: self
                        .lowest_unreserved_kv_pages(demand.recurrent_state_page_count()),
                    private_snapshot_kv_pages: self
                        .lowest_unreserved_kv_pages(demand.private_snapshot_kv_page_count()),
                })
            },
        )
    }

    pub fn reserve_single_kv_page(&mut self) -> Option<u32> {
        self.unreserved_kv_pages.pop_first()
    }

    pub fn reserve_snapshot_slot(&mut self) -> Option<u32> {
        self.unreserved_snapshot_slots.pop_first()
    }

    #[must_use]
    pub fn unreserved_kv_page_count(&self) -> u64 {
        self.unreserved_kv_pages.len() as u64
    }

    #[must_use]
    pub fn unreserved_sequence_slot_count(&self) -> u64 {
        self.unreserved_sequence_slots.len() as u64
    }

    #[must_use]
    pub fn unreserved_snapshot_slot_count(&self) -> u64 {
        self.unreserved_snapshot_slots.len() as u64
    }

    fn lowest_unreserved_kv_pages(&mut self, count: u64) -> Vec<u32> {
        (0..count)
            .map_while(|_| self.unreserved_kv_pages.pop_first())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
    use mist_serving_capacity_plan_tests::tiny_backend_profile::tiny_backend_profile;
    use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;

    use super::SequenceMemoryReservations;
    use crate::kv_pages_reservation_outcome::KvPagesReservationOutcome;
    use crate::sequence_memory_reservations_error::SequenceMemoryReservationsError;
    use crate::sequence_reservation::SequenceReservation;
    use crate::sequence_reservation_outcome::SequenceReservationOutcome;

    fn reservations() -> SequenceMemoryReservations {
        SequenceMemoryReservations::new(&tiny_capacity_plan(), &tiny_backend_profile()).unwrap()
    }

    fn reserve_tokens(
        reservations: &mut SequenceMemoryReservations,
        worst_case_sequence_tokens: u64,
    ) -> SequenceReservationOutcome {
        let demand = reservations
            .kv_page_demand(worst_case_sequence_tokens, 0)
            .unwrap();

        reservations.reserve_sequence(demand)
    }

    #[test]
    fn reservations_take_the_lowest_unreserved_pages_and_slot_with_the_kv_pages_before_the_recurrent_state_pages()
     {
        let mut reservations = reservations();

        assert_eq!(
            [
                reserve_tokens(&mut reservations, 3),
                reserve_tokens(&mut reservations, 1),
            ],
            [
                SequenceReservationOutcome::Reserved(SequenceReservation {
                    sequence_slot: 0,
                    kv_pages: vec![0, 1],
                    recurrent_state_pages: vec![2],
                    private_snapshot_kv_pages: Vec::new(),
                }),
                SequenceReservationOutcome::Reserved(SequenceReservation {
                    sequence_slot: 1,
                    kv_pages: vec![3],
                    recurrent_state_pages: vec![4],
                    private_snapshot_kv_pages: Vec::new(),
                }),
            ]
        );
    }

    #[test]
    fn released_reservation_makes_its_pages_and_slot_reservable_again() {
        let mut reservations = reservations();
        let outcome = reserve_tokens(&mut reservations, 3);
        let while_reserved = (
            reservations.unreserved_kv_page_count(),
            reservations.unreserved_sequence_slot_count(),
        );

        if let SequenceReservationOutcome::Reserved(reservation) = outcome {
            reservations.release_sequence(reservation);
        }

        assert_eq!(
            (
                while_reserved,
                (
                    reservations.unreserved_kv_page_count(),
                    reservations.unreserved_sequence_slot_count()
                )
            ),
            ((3, 1), (6, 2))
        );
    }

    #[test]
    fn page_reservation_takes_the_lowest_unreserved_pages() {
        let mut reservations = reservations();
        let _first = reserve_tokens(&mut reservations, 2);

        assert_eq!(
            reservations.reserve_kv_pages(2),
            KvPagesReservationOutcome::Reserved {
                kv_pages: vec![2, 3]
            }
        );
    }

    #[test]
    fn page_reservation_beyond_the_unreserved_pages_does_not_fit() {
        assert_eq!(
            reservations().reserve_kv_pages(7),
            KvPagesReservationOutcome::NotEnoughUnreservedKvPages {
                required: 7,
                unreserved: 6,
            }
        );
    }

    #[test]
    fn demand_beyond_the_kv_page_count_is_rejected() {
        assert!(matches!(
            reservations().kv_page_demand(6, 3),
            Err(SequenceMemoryReservationsError::DemandExceedsKvPageCount {
                demand_page_count: 7,
                kv_page_count: 6,
            })
        ));
    }

    #[test]
    fn worst_case_beyond_the_kv_pages_of_one_sequence_is_rejected() {
        assert!(matches!(
            reservations().kv_page_demand(7, 0),
            Err(
                SequenceMemoryReservationsError::WorstCaseExceedsMaxKvPagesPerSequence {
                    worst_case_kv_pages: 4,
                    max_kv_pages_per_sequence: 3,
                }
            )
        ));
    }

    #[test]
    fn worst_case_beyond_the_unreserved_pages_does_not_fit_yet() {
        let mut reservations = reservations();
        let _first = reserve_tokens(&mut reservations, 6);

        assert_eq!(
            reserve_tokens(&mut reservations, 6),
            SequenceReservationOutcome::NotEnoughUnreservedKvPages {
                required: 4,
                unreserved: 2,
            }
        );
    }

    #[test]
    fn reservation_does_not_fit_yet_when_every_sequence_slot_is_reserved() {
        let mut reservations = reservations();
        let _first = reserve_tokens(&mut reservations, 1);
        let _second = reserve_tokens(&mut reservations, 1);

        assert_eq!(
            reserve_tokens(&mut reservations, 1),
            SequenceReservationOutcome::NoUnreservedSequenceSlot
        );
    }

    #[test]
    fn kv_page_count_beyond_the_32_bit_indices_is_rejected() {
        let capacity_plan = CapacityPlan {
            kv_page_count: u64::MAX,
            ..tiny_capacity_plan()
        };

        assert!(matches!(
            SequenceMemoryReservations::new(&capacity_plan, &tiny_backend_profile()),
            Err(SequenceMemoryReservationsError::KvPageCountExceedsU32(_))
        ));
    }

    #[test]
    fn batch_row_capacity_beyond_the_32_bit_indices_is_rejected() {
        let capacity_plan = CapacityPlan {
            batch_row_capacity: u64::MAX,
            ..tiny_capacity_plan()
        };

        assert!(matches!(
            SequenceMemoryReservations::new(&capacity_plan, &tiny_backend_profile()),
            Err(SequenceMemoryReservationsError::BatchRowCapacityExceedsU32(
                _
            ))
        ));
    }

    #[test]
    fn snapshot_slot_count_beyond_32_bit_indices_is_rejected() {
        let capacity_plan = CapacityPlan {
            recurrent_state_snapshot_slot_count: u64::MAX,
            ..tiny_capacity_plan()
        };

        assert!(matches!(
            SequenceMemoryReservations::new(&capacity_plan, &tiny_backend_profile()),
            Err(SequenceMemoryReservationsError::RecurrentStateSnapshotSlotCountExceedsU32(_))
        ));
    }

    #[test]
    fn snapshot_slots_and_single_kv_pages_reserve_and_release_independently() {
        let capacity_plan = CapacityPlan {
            recurrent_state_snapshot_slot_count: 2,
            ..tiny_capacity_plan()
        };
        let mut reservations =
            SequenceMemoryReservations::new(&capacity_plan, &tiny_backend_profile()).unwrap();

        assert_eq!(reservations.unreserved_snapshot_slot_count(), 2);
        assert_eq!(reservations.reserve_snapshot_slot(), Some(0));
        assert_eq!(reservations.reserve_snapshot_slot(), Some(1));
        assert_eq!(reservations.reserve_snapshot_slot(), None);
        reservations.release_snapshot_slots(vec![0, 1]);
        assert_eq!(reservations.unreserved_snapshot_slot_count(), 2);

        let page = reservations.reserve_single_kv_page().unwrap();
        assert_eq!(page, 0);
        reservations.release_kv_pages(vec![page]);
        assert_eq!(reservations.unreserved_kv_page_count(), 6);
    }
}
