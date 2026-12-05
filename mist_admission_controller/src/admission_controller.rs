use std::collections::VecDeque;
use std::num::NonZeroUsize;

use mist_backend::backend_profile::BackendProfile;
use mist_kv_memory::kv_memory::KvMemory;
use mist_kv_memory::sequence_memory_reservation_outcome::SequenceMemoryReservationOutcome;
use mist_prefix_cache::prefix_node_id::PrefixNodeId;
use mist_sequence_memory_reservations::kv_page_demand::KvPageDemand;
use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
use mist_sequence_memory_reservations::sequence_reservation_outcome::SequenceReservationOutcome;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::admission_controller_error::AdmissionControllerError;
use crate::admitted_request::AdmittedRequest;
use crate::prompt_token_ids::PromptTokenIds;
use crate::submission_outcome::SubmissionOutcome;

#[derive(Debug)]
struct QueuedRequest<TRequest> {
    request: TRequest,
    demand: KvPageDemand,
    queue_reservation: SequenceReservation,
}

#[derive(Debug)]
pub struct AdmissionController<TRequest> {
    pub kv_memory: KvMemory,
    queue_reservations: SequenceMemoryReservations,
    queued_requests: VecDeque<QueuedRequest<TRequest>>,
}

impl<TRequest: PromptTokenIds> AdmissionController<TRequest> {
    /// # Errors
    ///
    /// Returns [`AdmissionControllerError::SequenceMemoryReservationsNotCreatable`] when the capacity plan does not fit the reservation indices.
    pub fn new(
        capacity_plan: &CapacityPlan,
        backend_profile: &BackendProfile,
        tokens_per_kv_page: NonZeroUsize,
    ) -> Result<Self, AdmissionControllerError> {
        SequenceMemoryReservations::new(capacity_plan, backend_profile)
            .map_err(AdmissionControllerError::SequenceMemoryReservationsNotCreatable)
            .map(|queue_reservations| Self {
                kv_memory: KvMemory::new(
                    queue_reservations.clone(),
                    capacity_plan,
                    tokens_per_kv_page,
                ),
                queue_reservations,
                queued_requests: VecDeque::new(),
            })
    }

    pub fn finish_sequence(
        &mut self,
        reservation: SequenceReservation,
        referenced_node_path: &[PrefixNodeId],
    ) -> Vec<AdmittedRequest<TRequest>> {
        let mut admitted = Vec::new();

        self.kv_memory.release(reservation, referenced_node_path);

        while let Some(QueuedRequest {
            request,
            demand,
            queue_reservation,
        }) = self.queued_requests.pop_front()
        {
            if let SequenceMemoryReservationOutcome::Reserved(sequence_memory) = self
                .kv_memory
                .reserve_sequence(request.prompt_token_ids(), demand)
            {
                self.queue_reservations.release_sequence(queue_reservation);
                admitted.push(AdmittedRequest {
                    request,
                    sequence_memory,
                });
            } else {
                self.queued_requests.push_front(QueuedRequest {
                    request,
                    demand,
                    queue_reservation,
                });

                break;
            }
        }

        admitted
    }

    #[must_use]
    pub fn queued_request_count(&self) -> usize {
        self.queued_requests.len()
    }

    /// # Errors
    ///
    /// Returns [`AdmissionControllerError::RequestCanNeverStart`] when one sequence can never hold the request, or a queue over-capacity error when the queue already holds a device's worth of work.
    pub fn submit(
        &mut self,
        request: TRequest,
        worst_case_sequence_tokens: u64,
        private_snapshot_kv_page_count: u64,
    ) -> Result<SubmissionOutcome<TRequest>, AdmissionControllerError> {
        let demand = self
            .queue_reservations
            .kv_page_demand(worst_case_sequence_tokens, private_snapshot_kv_page_count)
            .map_err(AdmissionControllerError::RequestCanNeverStart)?;

        if self.queued_requests.is_empty()
            && let SequenceMemoryReservationOutcome::Reserved(sequence_memory) = self
                .kv_memory
                .reserve_sequence(request.prompt_token_ids(), demand)
        {
            return Ok(SubmissionOutcome::Admitted(AdmittedRequest {
                request,
                sequence_memory,
            }));
        }

        match self.queue_reservations.reserve_sequence(demand) {
            SequenceReservationOutcome::Reserved(queue_reservation) => {
                self.queued_requests.push_back(QueuedRequest {
                    request,
                    demand,
                    queue_reservation,
                });

                Ok(SubmissionOutcome::Queued)
            }
            SequenceReservationOutcome::NotEnoughUnreservedKvPages {
                required,
                unreserved,
            } => Err(AdmissionControllerError::QueueOverCapacityKvPages {
                required,
                queue_unreserved: unreserved,
            }),
            SequenceReservationOutcome::NoUnreservedSequenceSlot => {
                Err(AdmissionControllerError::QueueOverCapacityBatchRows)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_kv_memory::sequence_memory::SequenceMemory;
    use mist_prefix_cache::resumable_prefix::ResumablePrefix;
    use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
    use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
    use mist_serving_capacity_plan_tests::tiny_backend_profile::tiny_backend_profile;
    use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;

    use super::AdmissionController;
    use crate::admission_controller_error::AdmissionControllerError;
    use crate::admitted_request::AdmittedRequest;
    use crate::prompt_token_ids::PromptTokenIds;
    use crate::submission_outcome::SubmissionOutcome;

    fn controller() -> AdmissionController<&'static str> {
        AdmissionController::new(
            &tiny_capacity_plan(),
            &tiny_backend_profile(),
            NonZeroUsize::try_from(tiny_backend_profile().tokens_per_kv_page).unwrap(),
        )
        .unwrap()
    }

    fn admitted_reservation(submission: SubmissionOutcome<&'static str>) -> SequenceReservation {
        match submission {
            SubmissionOutcome::Admitted(AdmittedRequest {
                sequence_memory: SequenceMemory { reservation, .. },
                ..
            }) => Some(reservation),
            SubmissionOutcome::Queued => None,
        }
        .unwrap()
    }

    fn admitted_requests(admitted: Vec<AdmittedRequest<&'static str>>) -> Vec<&'static str> {
        admitted
            .into_iter()
            .map(|AdmittedRequest { request, .. }| request)
            .collect()
    }

    impl PromptTokenIds for &'static str {
        fn prompt_token_ids(&self) -> &[u32] {
            &[]
        }
    }

    #[test]
    fn request_that_fits_is_admitted_at_once() {
        assert_eq!(
            controller().submit("first", 3, 0).unwrap(),
            SubmissionOutcome::Admitted(AdmittedRequest {
                request: "first",
                sequence_memory: SequenceMemory {
                    reservation: SequenceReservation {
                        sequence_slot: 0,
                        kv_pages: vec![0, 1],
                        recurrent_state_pages: vec![2],
                        private_snapshot_kv_pages: Vec::new(),
                    },
                    resumable_prefix: ResumablePrefix::default(),
                },
            })
        );
    }

    #[test]
    fn request_that_does_not_fit_yet_is_queued() {
        let mut controller = controller();
        let _first = controller.submit("first", 6, 0).unwrap();

        assert_eq!(
            controller.submit("second", 6, 0).unwrap(),
            SubmissionOutcome::Queued
        );
    }

    #[test]
    fn finishing_a_sequence_admits_queued_requests_in_arrival_order() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 0).unwrap());
        let _second = controller.submit("second", 6, 0).unwrap();
        let _third = controller.submit("third", 1, 0).unwrap();

        assert_eq!(
            admitted_requests(controller.finish_sequence(first, &[])),
            ["second", "third"]
        );
    }

    #[test]
    fn request_beyond_the_queue_kv_page_budget_is_rejected() {
        let mut controller = controller();
        let _first = controller.submit("first", 6, 0).unwrap();
        let _second = controller.submit("second", 6, 0).unwrap();

        assert!(matches!(
            controller.submit("third", 4, 0),
            Err(AdmissionControllerError::QueueOverCapacityKvPages {
                required: 3,
                queue_unreserved: 2,
            })
        ));
    }

    #[test]
    fn request_beyond_the_queue_batch_row_budget_is_rejected() {
        let mut controller = controller();
        let _first = controller.submit("first", 1, 0).unwrap();
        let _second = controller.submit("second", 1, 0).unwrap();
        let _third = controller.submit("third", 1, 0).unwrap();
        let _fourth = controller.submit("fourth", 1, 0).unwrap();

        assert!(matches!(
            controller.submit("fifth", 1, 0),
            Err(AdmissionControllerError::QueueOverCapacityBatchRows)
        ));
    }

    #[test]
    fn request_that_can_never_fit_is_rejected_at_once() {
        assert!(matches!(
            controller().submit("first", 7, 0),
            Err(AdmissionControllerError::RequestCanNeverStart(_))
        ));
    }

    #[test]
    fn queue_drains_completely_once_the_running_sequences_finish() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 0).unwrap());
        let second = admitted_reservation(controller.submit("second", 2, 0).unwrap());
        let _third = controller.submit("third", 6, 0).unwrap();
        let _fourth = controller.submit("fourth", 2, 0).unwrap();
        let after_first = admitted_requests(controller.finish_sequence(first, &[]));
        let after_second = admitted_requests(controller.finish_sequence(second, &[]));

        assert_eq!([after_first, after_second].concat(), ["third", "fourth"]);
    }

    #[test]
    fn capacity_plan_too_large_for_the_32_bit_reservation_indices_fails_construction() {
        let capacity_plan = CapacityPlan {
            kv_page_count: u64::MAX,
            ..tiny_capacity_plan()
        };

        assert!(matches!(
            AdmissionController::<&'static str>::new(
                &capacity_plan,
                &tiny_backend_profile(),
                NonZeroUsize::try_from(tiny_backend_profile().tokens_per_kv_page).unwrap(),
            ),
            Err(AdmissionControllerError::SequenceMemoryReservationsNotCreatable(_))
        ));
    }
}
