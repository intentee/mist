use std::collections::VecDeque;
use std::iter;
use std::num::NonZeroUsize;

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
use crate::queued_request_admission::QueuedRequestAdmission;
use crate::submission_outcome::SubmissionOutcome;

const MAX_HEAD_BACKFILL_BYPASSES: usize = 16;

#[derive(Debug)]
struct QueuedRequest<TRequest> {
    request: TRequest,
    demand: KvPageDemand,
    queue_reservation: Option<SequenceReservation>,
    bypass_count: usize,
}

#[derive(Debug)]
pub struct AdmissionController<TRequest> {
    pub kv_memory: KvMemory,
    queue_reservations: SequenceMemoryReservations,
    queued_requests: VecDeque<QueuedRequest<TRequest>>,
}

impl<TRequest: PromptTokenIds> AdmissionController<TRequest> {
    #[must_use]
    pub fn new(
        unreserved_sequence_memory: SequenceMemoryReservations,
        capacity_plan: &CapacityPlan,
        tokens_per_kv_page: NonZeroUsize,
    ) -> Self {
        Self {
            kv_memory: KvMemory::new(
                unreserved_sequence_memory.clone(),
                capacity_plan,
                tokens_per_kv_page,
            ),
            queue_reservations: unreserved_sequence_memory,
            queued_requests: VecDeque::new(),
        }
    }

    /// Admits queued requests that currently fit in KV memory, allowing aging-bounded backfilling behind a blocked head.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionControllerError::QueuedRequestKvMemoryFailed`] when KV memory fails while reserving memory for a queued request.
    pub fn admit_queued_requests(
        &mut self,
    ) -> Result<Vec<AdmittedRequest<TRequest>>, AdmissionControllerError> {
        let mut admitted = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.queued_requests.len());

        let outcome = iter::from_fn(|| {
            if remaining
                .front()
                .is_some_and(|&QueuedRequest { bypass_count, .. }| {
                    bypass_count >= MAX_HEAD_BACKFILL_BYPASSES
                })
            {
                return None;
            }

            self.queued_requests.pop_front().map(|queued_request| {
                self.try_admit_queued_request(queued_request, &mut remaining, &mut admitted)
            })
        })
        .find(|admission| !matches!(admission, Ok(QueuedRequestAdmission::Continue)))
        .map_or(Ok(()), |admission| admission.map(drop));

        remaining.append(&mut self.queued_requests);
        self.queued_requests = remaining;

        outcome.map(|()| admitted)
    }

    /// # Errors
    ///
    /// Returns [`AdmissionControllerError::QueuedRequestKvMemoryFailed`] when KV memory cannot reserve memory for a queued request unblocked by cancellation.
    pub fn cancel_queued_request(
        &mut self,
        mut matches_request: impl FnMut(&TRequest) -> bool,
    ) -> Result<Vec<AdmittedRequest<TRequest>>, AdmissionControllerError> {
        let Some(QueuedRequest {
            queue_reservation, ..
        }) = self
            .queued_requests
            .iter()
            .position(|QueuedRequest { request, .. }| matches_request(request))
            .and_then(|position| self.queued_requests.remove(position))
        else {
            return Ok(Vec::new());
        };

        if let Some(reservation) = queue_reservation {
            self.queue_reservations.release_sequence(reservation);
        }

        self.admit_queued_requests()
    }

    /// # Errors
    ///
    /// Returns [`AdmissionControllerError::SequenceReleaseFailed`] when the KV memory cannot release the finished sequence, or [`AdmissionControllerError::QueuedRequestKvMemoryFailed`] when it cannot reserve memory for a queued request.
    pub fn finish_sequence(
        &mut self,
        reservation: SequenceReservation,
        referenced_node_path: &[PrefixNodeId],
        retained_resume_snapshot_node: Option<PrefixNodeId>,
    ) -> Result<Vec<AdmittedRequest<TRequest>>, AdmissionControllerError> {
        self.kv_memory
            .release(
                reservation,
                referenced_node_path,
                retained_resume_snapshot_node,
            )
            .map_err(AdmissionControllerError::SequenceReleaseFailed)
            .and_then(|()| self.admit_queued_requests())
    }

    /// Releases a preempted sequence's memory and re-queues it at the front for deterministic re-admission.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionControllerError::SequenceReleaseFailed`] when KV memory cannot release the preempted sequence, or [`AdmissionControllerError::RequestExceedsSequenceCapacity`] if its current token count exceeds sequence bounds.
    pub fn preempt_sequence(
        &mut self,
        request: TRequest,
        reservation: SequenceReservation,
        referenced_node_path: &[PrefixNodeId],
        retained_resume_snapshot_node: Option<PrefixNodeId>,
        current_token_count: u64,
    ) -> Result<(), AdmissionControllerError> {
        self.queue_reservations
            .kv_page_demand(current_token_count, 0)
            .map_err(AdmissionControllerError::RequestExceedsSequenceCapacity)
            .and_then(|demand| {
                self.kv_memory
                    .release(
                        reservation,
                        referenced_node_path,
                        retained_resume_snapshot_node,
                    )
                    .map_err(AdmissionControllerError::SequenceReleaseFailed)
                    .map(|()| {
                        self.queued_requests.push_front(QueuedRequest {
                            request,
                            demand,
                            queue_reservation: None,
                            bypass_count: MAX_HEAD_BACKFILL_BYPASSES,
                        });
                    })
            })
    }

    #[must_use]
    pub fn queued_request_count(&self) -> usize {
        self.queued_requests.len()
    }

    /// # Errors
    ///
    /// Returns [`AdmissionControllerError::SubmittedRequestKvMemoryFailed`] when the KV memory cannot reserve memory for the request, which leaves the controller inconsistent. Otherwise returns, inside it, [`AdmissionControllerError::RequestExceedsSequenceCapacity`] when one sequence can never hold the request, or a queue over-capacity error when the queue already holds a device's worth of work.
    pub fn submit(
        &mut self,
        request: TRequest,
        worst_case_token_count: u64,
        initial_token_count: u64,
        private_snapshot_kv_page_count: u64,
    ) -> Result<
        Result<SubmissionOutcome<TRequest>, AdmissionControllerError>,
        AdmissionControllerError,
    > {
        match self
            .queue_reservations
            .kv_page_demand(worst_case_token_count, private_snapshot_kv_page_count)
            .and_then(|_| {
                self.queue_reservations
                    .kv_page_demand(initial_token_count, private_snapshot_kv_page_count)
            }) {
            Err(demand_rejection) => Ok(Err(
                AdmissionControllerError::RequestExceedsSequenceCapacity(demand_rejection),
            )),
            Ok(initial_demand) => self.submit_with_demand(request, initial_demand),
        }
    }

    fn enqueue(
        &mut self,
        request: TRequest,
        demand: KvPageDemand,
    ) -> Result<SubmissionOutcome<TRequest>, AdmissionControllerError> {
        match self.queue_reservations.reserve_sequence(demand) {
            SequenceReservationOutcome::Reserved(queue_reservation) => {
                self.queued_requests.push_back(QueuedRequest {
                    request,
                    demand,
                    queue_reservation: Some(queue_reservation),
                    bypass_count: 0,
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

    fn submit_with_demand(
        &mut self,
        request: TRequest,
        demand: KvPageDemand,
    ) -> Result<
        Result<SubmissionOutcome<TRequest>, AdmissionControllerError>,
        AdmissionControllerError,
    > {
        let can_try_immediate =
            self.queued_requests
                .front()
                .is_none_or(|&QueuedRequest { bypass_count, .. }| {
                    bypass_count < MAX_HEAD_BACKFILL_BYPASSES
                });
        let immediate_reservation = if can_try_immediate {
            self.kv_memory
                .reserve_sequence(request.prompt_token_ids(), demand)
                .map_err(AdmissionControllerError::SubmittedRequestKvMemoryFailed)
                .map(Some)
        } else {
            Ok(None)
        };

        immediate_reservation.map(|immediate_reservation| match immediate_reservation {
            Some(SequenceMemoryReservationOutcome::Reserved(sequence_memory)) => {
                if let Some(head) = self.queued_requests.front_mut() {
                    head.bypass_count = head.bypass_count.saturating_add(1);
                }

                Ok(SubmissionOutcome::Admitted(AdmittedRequest {
                    request,
                    sequence_memory,
                }))
            }
            Some(
                SequenceMemoryReservationOutcome::NotEnoughKvPages { .. }
                | SequenceMemoryReservationOutcome::NoUnreservedSequenceSlot,
            )
            | None => self.enqueue(request, demand),
        })
    }

    fn try_admit_queued_request(
        &mut self,
        QueuedRequest {
            request,
            demand,
            queue_reservation,
            bypass_count,
        }: QueuedRequest<TRequest>,
        remaining: &mut VecDeque<QueuedRequest<TRequest>>,
        admitted: &mut Vec<AdmittedRequest<TRequest>>,
    ) -> Result<QueuedRequestAdmission, AdmissionControllerError> {
        self.kv_memory
            .reserve_sequence(request.prompt_token_ids(), demand)
            .map_err(AdmissionControllerError::QueuedRequestKvMemoryFailed)
            .map(|outcome| match outcome {
                SequenceMemoryReservationOutcome::Reserved(sequence_memory) => {
                    if let Some(reservation) = queue_reservation {
                        self.queue_reservations.release_sequence(reservation);
                    }
                    if let Some(head) = remaining.front_mut() {
                        head.bypass_count = head.bypass_count.saturating_add(1);
                    }
                    admitted.push(AdmittedRequest {
                        request,
                        sequence_memory,
                    });

                    QueuedRequestAdmission::Continue
                }
                SequenceMemoryReservationOutcome::NotEnoughKvPages { .. } => {
                    remaining.push_back(QueuedRequest {
                        request,
                        demand,
                        queue_reservation,
                        bypass_count,
                    });

                    QueuedRequestAdmission::Continue
                }
                SequenceMemoryReservationOutcome::NoUnreservedSequenceSlot => {
                    remaining.push_back(QueuedRequest {
                        request,
                        demand,
                        queue_reservation,
                        bypass_count,
                    });

                    QueuedRequestAdmission::Stop
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_kv_memory::sequence_memory::SequenceMemory;
    use mist_prefix_cache::resumable_prefix::ResumablePrefix;
    use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
    use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;
    use mist_serving_capacity_plan_tests::tiny_backend_profile::tiny_backend_profile;
    use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;

    use super::AdmissionController;
    use super::MAX_HEAD_BACKFILL_BYPASSES;
    use crate::admission_controller_error::AdmissionControllerError;
    use crate::admitted_request::AdmittedRequest;
    use crate::prompt_token_ids::PromptTokenIds;
    use crate::submission_outcome::SubmissionOutcome;

    fn controller() -> AdmissionController<&'static str> {
        AdmissionController::new(
            SequenceMemoryReservations::new(&tiny_capacity_plan(), &tiny_backend_profile())
                .unwrap(),
            &tiny_capacity_plan(),
            NonZeroUsize::try_from(tiny_backend_profile().tokens_per_kv_page).unwrap(),
        )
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
            controller().submit("first", 3, 3, 0).unwrap().unwrap(),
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
        let _first = controller.submit("first", 6, 6, 0).unwrap().unwrap();

        assert_eq!(
            controller.submit("second", 6, 6, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
    }

    #[test]
    fn finishing_a_sequence_admits_queued_requests_in_arrival_order() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 6, 0).unwrap().unwrap());
        let second = admitted_reservation(controller.submit("second", 1, 1, 0).unwrap().unwrap());

        assert_eq!(
            controller.submit("third", 6, 6, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        assert_eq!(
            controller.submit("fourth", 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );

        assert_eq!(
            admitted_requests(controller.finish_sequence(first, &[], None).unwrap()),
            ["third"]
        );
        assert_eq!(
            admitted_requests(controller.finish_sequence(second, &[], None).unwrap()),
            ["fourth"]
        );
    }

    #[test]
    fn request_beyond_the_queue_kv_page_budget_is_rejected() {
        let mut controller = controller();
        let _first = controller.submit("first", 6, 6, 0).unwrap().unwrap();
        let _second = controller.submit("second", 6, 6, 0).unwrap().unwrap();

        assert!(matches!(
            controller.submit("third", 4, 4, 0),
            Ok(Err(AdmissionControllerError::QueueOverCapacityKvPages {
                required: 3,
                queue_unreserved: 2,
            }))
        ));
    }

    #[test]
    fn request_beyond_the_queue_batch_row_budget_is_rejected() {
        let mut controller = controller();
        let _first = controller.submit("first", 1, 1, 0).unwrap().unwrap();
        let _second = controller.submit("second", 1, 1, 0).unwrap().unwrap();
        let _third = controller.submit("third", 1, 1, 0).unwrap().unwrap();
        let _fourth = controller.submit("fourth", 1, 1, 0).unwrap().unwrap();

        assert!(matches!(
            controller.submit("fifth", 1, 1, 0),
            Ok(Err(AdmissionControllerError::QueueOverCapacityBatchRows))
        ));
    }

    #[test]
    fn request_that_can_never_fit_is_rejected_at_once() {
        assert!(matches!(
            controller().submit("first", 7, 1, 0),
            Ok(Err(
                AdmissionControllerError::RequestExceedsSequenceCapacity(_)
            ))
        ));
    }

    #[test]
    fn cancelling_a_queued_request_releases_its_reservation_and_admits_unblocked_requests() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 6, 0).unwrap().unwrap());
        assert_eq!(
            controller.submit("second", 6, 6, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        for _ in 0..MAX_HEAD_BACKFILL_BYPASSES {
            let bypass =
                admitted_reservation(controller.submit("bypass", 1, 1, 0).unwrap().unwrap());
            drop(controller.finish_sequence(bypass, &[], None).unwrap());
        }
        assert_eq!(
            controller.submit("third", 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );

        assert_eq!(
            admitted_requests(
                controller
                    .cancel_queued_request(|request| *request == "second")
                    .unwrap()
            ),
            ["third"]
        );
        assert_eq!(controller.queued_request_count(), 0);
        assert_eq!(
            admitted_requests(
                controller
                    .cancel_queued_request(|request| *request == "missing")
                    .unwrap()
            ),
            Vec::<&str>::new()
        );
        drop(controller.finish_sequence(first, &[], None).unwrap());
    }

    #[test]
    fn preempted_request_returns_to_front_of_queue_and_is_re_admitted_first() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 4, 0).unwrap().unwrap());
        let second = admitted_reservation(controller.submit("second", 6, 4, 0).unwrap().unwrap());

        controller
            .preempt_sequence("second", second, &[], None, 4)
            .unwrap();
        assert_eq!(controller.queued_request_count(), 1);
        assert_eq!(
            admitted_requests(controller.finish_sequence(first, &[], None).unwrap()),
            ["second"]
        );

        let third = admitted_reservation(controller.submit("third", 6, 4, 0).unwrap().unwrap());
        controller
            .preempt_sequence("third", third, &[], None, 4)
            .unwrap();
        assert_eq!(
            admitted_requests(
                controller
                    .cancel_queued_request(|request| *request == "third")
                    .unwrap()
            ),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn queue_drains_completely_once_the_running_sequences_finish() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 6, 0).unwrap().unwrap());
        let second = admitted_reservation(controller.submit("second", 2, 2, 0).unwrap().unwrap());
        let _third = controller.submit("third", 6, 6, 0).unwrap().unwrap();
        let _fourth = controller.submit("fourth", 2, 2, 0).unwrap().unwrap();
        let after_first = admitted_requests(controller.finish_sequence(first, &[], None).unwrap());
        let after_second =
            admitted_requests(controller.finish_sequence(second, &[], None).unwrap());

        assert_eq!([after_first, after_second].concat(), ["third", "fourth"]);
    }

    #[test]
    fn short_request_backfills_immediately_ahead_of_blocked_large_head() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 6, 0).unwrap().unwrap());

        assert_eq!(
            controller.submit("large", 6, 6, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        assert!(matches!(
            controller.submit("short", 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Admitted(AdmittedRequest {
                request: "short",
                ..
            })
        ));
        assert_eq!(controller.queued_request_count(), 1);
        drop(first);
    }

    #[test]
    fn queued_short_request_backfills_when_pages_free_up_while_head_is_still_blocked() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 6, 0).unwrap().unwrap());
        let second = admitted_reservation(controller.submit("second", 1, 1, 0).unwrap().unwrap());

        assert_eq!(
            controller.submit("large", 6, 6, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        assert_eq!(
            controller.submit("short", 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );

        let backfilled = controller.finish_sequence(second, &[], None).unwrap();
        assert_eq!(
            backfilled
                .iter()
                .map(|AdmittedRequest { request, .. }| *request)
                .collect::<Vec<_>>(),
            ["short"]
        );
        let short_reservation = backfilled
            .into_iter()
            .next()
            .unwrap()
            .sequence_memory
            .reservation;

        assert_eq!(
            admitted_requests(controller.finish_sequence(first, &[], None).unwrap()),
            ["large"]
        );
        assert_eq!(
            admitted_requests(
                controller
                    .finish_sequence(short_reservation, &[], None)
                    .unwrap()
            ),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn backfill_stops_once_head_bypass_limit_is_reached_preventing_starvation() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 6, 6, 0).unwrap().unwrap());

        assert_eq!(
            controller.submit("large", 6, 6, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );

        for _ in 0..MAX_HEAD_BACKFILL_BYPASSES {
            let short = admitted_reservation(controller.submit("short", 1, 1, 0).unwrap().unwrap());
            assert_eq!(
                admitted_requests(controller.finish_sequence(short, &[], None).unwrap()),
                Vec::<&str>::new()
            );
        }

        assert_eq!(
            controller
                .submit("blocked_short", 1, 1, 0)
                .unwrap()
                .unwrap(),
            SubmissionOutcome::Queued
        );
        assert_eq!(
            admitted_requests(controller.admit_queued_requests().unwrap()),
            Vec::<&str>::new()
        );
        assert_eq!(
            admitted_requests(controller.finish_sequence(first, &[], None).unwrap()),
            ["large", "blocked_short"]
        );
    }

    #[test]
    fn admit_queued_requests_stops_scanning_when_sequence_slots_are_full() {
        let mut controller = controller();
        let first = admitted_reservation(controller.submit("first", 1, 1, 0).unwrap().unwrap());
        let second = admitted_reservation(controller.submit("second", 1, 1, 0).unwrap().unwrap());

        assert_eq!(
            controller.submit("third", 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        assert_eq!(
            controller.submit("fourth", 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );

        assert_eq!(
            admitted_requests(controller.finish_sequence(first, &[], None).unwrap()),
            ["third"]
        );
        assert_eq!(controller.queued_request_count(), 1);
        assert_eq!(
            admitted_requests(controller.finish_sequence(second, &[], None).unwrap()),
            ["fourth"]
        );
    }
}
