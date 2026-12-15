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
use crate::admission_request::AdmissionRequest;
use crate::admission_workload_class::AdmissionWorkloadClass;
use crate::admitted_request::AdmittedRequest;
use crate::queued_request_admission::QueuedRequestAdmission;
use crate::submission_outcome::SubmissionOutcome;

const MAX_HEAD_BACKFILL_BYPASSES: usize = 16;

#[derive(Debug)]
struct QueuedRequest<TRequest> {
    request: TRequest,
    demand: KvPageDemand,
    queue_reservation: Option<SequenceReservation>,
    times_bypassed_at_head: usize,
}

#[derive(Debug)]
pub struct AdmissionController<TRequest> {
    pub kv_memory: KvMemory,
    queue_reservations: SequenceMemoryReservations,
    queued_requests: VecDeque<QueuedRequest<TRequest>>,
    max_mixed_load_decision_slots: Option<NonZeroUsize>,
    admitted_completion_count: usize,
    admitted_decision_count: usize,
}

impl<TRequest: AdmissionRequest> AdmissionController<TRequest> {
    #[must_use]
    pub fn new(
        unreserved_sequence_memory: SequenceMemoryReservations,
        capacity_plan: &CapacityPlan,
        tokens_per_kv_page: NonZeroUsize,
        max_mixed_load_decision_slots: Option<NonZeroUsize>,
    ) -> Self {
        Self {
            kv_memory: KvMemory::new(
                unreserved_sequence_memory.clone(),
                capacity_plan,
                tokens_per_kv_page,
            ),
            queue_reservations: unreserved_sequence_memory,
            queued_requests: VecDeque::new(),
            max_mixed_load_decision_slots,
            admitted_completion_count: 0,
            admitted_decision_count: 0,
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
        let mut remaining: VecDeque<QueuedRequest<TRequest>> =
            VecDeque::with_capacity(self.queued_requests.len());

        let outcome = iter::from_fn(|| {
            let has_remaining_completion =
                remaining.iter().any(|QueuedRequest { request, .. }| {
                    request.workload_class() == AdmissionWorkloadClass::Completion
                });
            let head_blocked_by_decision_cap = self
                .mixed_load_decision_slot_cap_reached(has_remaining_completion)
                && remaining
                    .front()
                    .is_some_and(|QueuedRequest { request, .. }| {
                        request.workload_class() == AdmissionWorkloadClass::Decision
                    });
            if !head_blocked_by_decision_cap
                && remaining.front().is_some_and(
                    |&QueuedRequest {
                         times_bypassed_at_head,
                         ..
                     }| times_bypassed_at_head >= MAX_HEAD_BACKFILL_BYPASSES,
                )
            {
                return None;
            }

            self.queued_requests.pop_front().map(|queued_request| {
                self.try_admit_queued_request(
                    queued_request,
                    &mut remaining,
                    &mut admitted,
                    has_remaining_completion,
                )
            })
        })
        .find(|admission| !matches!(admission, Ok(QueuedRequestAdmission::Continue)))
        .map_or(Ok(()), |admission| admission.map(drop));

        remaining.append(&mut self.queued_requests);
        self.queued_requests = remaining;

        outcome.map(|()| admitted)
    }

    #[must_use]
    pub const fn admitted_completion_count(&self) -> usize {
        self.admitted_completion_count
    }

    #[must_use]
    pub const fn admitted_decision_count(&self) -> usize {
        self.admitted_decision_count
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
        workload_class: AdmissionWorkloadClass,
    ) -> Result<Vec<AdmittedRequest<TRequest>>, AdmissionControllerError> {
        self.kv_memory
            .release(
                reservation,
                referenced_node_path,
                retained_resume_snapshot_node,
            )
            .map_err(AdmissionControllerError::SequenceReleaseFailed)
            .and_then(|()| {
                self.record_released(workload_class);
                self.admit_queued_requests()
            })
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
        let workload_class = request.workload_class();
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
                        self.record_released(workload_class);
                        self.queued_requests.push_front(QueuedRequest {
                            request,
                            demand,
                            queue_reservation: None,
                            times_bypassed_at_head: MAX_HEAD_BACKFILL_BYPASSES,
                        });
                    })
            })
    }

    #[must_use]
    pub fn queued_completion_count(&self) -> usize {
        self.queued_requests
            .len()
            .saturating_sub(self.queued_decision_count())
    }

    #[must_use]
    pub fn queued_decision_count(&self) -> usize {
        self.queued_requests
            .iter()
            .filter(|QueuedRequest { request, .. }| {
                request.workload_class() == AdmissionWorkloadClass::Decision
            })
            .count()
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
                    times_bypassed_at_head: 0,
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

    fn mixed_load_decision_slot_cap_reached(&self, extra_completion_present: bool) -> bool {
        let Some(limit) = self.max_mixed_load_decision_slots else {
            return false;
        };
        let completions_present = extra_completion_present
            || self.admitted_completion_count > 0
            || self
                .queued_requests
                .iter()
                .any(|QueuedRequest { request, .. }| {
                    request.workload_class() == AdmissionWorkloadClass::Completion
                });
        completions_present && self.admitted_decision_count >= limit.get()
    }

    const fn record_admitted(&mut self, workload_class: AdmissionWorkloadClass) {
        match workload_class {
            AdmissionWorkloadClass::Completion => {
                self.admitted_completion_count = self.admitted_completion_count.saturating_add(1);
            }
            AdmissionWorkloadClass::Decision => {
                self.admitted_decision_count = self.admitted_decision_count.saturating_add(1);
            }
        }
    }

    const fn record_released(&mut self, workload_class: AdmissionWorkloadClass) {
        match workload_class {
            AdmissionWorkloadClass::Completion => {
                self.admitted_completion_count = self.admitted_completion_count.saturating_sub(1);
            }
            AdmissionWorkloadClass::Decision => {
                self.admitted_decision_count = self.admitted_decision_count.saturating_sub(1);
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
        let workload_class = request.workload_class();
        let extra_completion_present = workload_class == AdmissionWorkloadClass::Completion;
        let decision_cap_active =
            self.mixed_load_decision_slot_cap_reached(extra_completion_present);
        let decision_capped =
            workload_class == AdmissionWorkloadClass::Decision && decision_cap_active;
        let head_blocked_by_decision_cap = decision_cap_active
            && self
                .queued_requests
                .front()
                .is_some_and(|QueuedRequest { request, .. }| {
                    request.workload_class() == AdmissionWorkloadClass::Decision
                });
        let can_try_immediate = !decision_capped
            && (head_blocked_by_decision_cap
                || self.queued_requests.front().is_none_or(
                    |&QueuedRequest {
                         times_bypassed_at_head,
                         ..
                     }| times_bypassed_at_head < MAX_HEAD_BACKFILL_BYPASSES,
                ));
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
                self.record_admitted(workload_class);
                let head_is_capped_decision = self.mixed_load_decision_slot_cap_reached(false)
                    && self.queued_requests.front().is_some_and(
                        |QueuedRequest { request, .. }| {
                            request.workload_class() == AdmissionWorkloadClass::Decision
                        },
                    );
                if !head_is_capped_decision && let Some(head) = self.queued_requests.front_mut() {
                    head.times_bypassed_at_head = head.times_bypassed_at_head.saturating_add(1);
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
            times_bypassed_at_head,
        }: QueuedRequest<TRequest>,
        remaining: &mut VecDeque<QueuedRequest<TRequest>>,
        admitted: &mut Vec<AdmittedRequest<TRequest>>,
        has_remaining_completion: bool,
    ) -> Result<QueuedRequestAdmission, AdmissionControllerError> {
        let workload_class = request.workload_class();
        if workload_class == AdmissionWorkloadClass::Decision
            && self.mixed_load_decision_slot_cap_reached(has_remaining_completion)
        {
            remaining.push_back(QueuedRequest {
                request,
                demand,
                queue_reservation,
                times_bypassed_at_head,
            });
            return Ok(QueuedRequestAdmission::Continue);
        }
        self.kv_memory
            .reserve_sequence(request.prompt_token_ids(), demand)
            .map_err(AdmissionControllerError::QueuedRequestKvMemoryFailed)
            .map(|outcome| match outcome {
                SequenceMemoryReservationOutcome::Reserved(sequence_memory) => {
                    self.record_admitted(workload_class);
                    if let Some(reservation) = queue_reservation {
                        self.queue_reservations.release_sequence(reservation);
                    }
                    let head_is_capped_decision = self
                        .mixed_load_decision_slot_cap_reached(has_remaining_completion)
                        && remaining
                            .front()
                            .is_some_and(|QueuedRequest { request, .. }| {
                                request.workload_class() == AdmissionWorkloadClass::Decision
                            });
                    if !head_is_capped_decision && let Some(head) = remaining.front_mut() {
                        head.times_bypassed_at_head = head.times_bypassed_at_head.saturating_add(1);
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
                        times_bypassed_at_head,
                    });

                    QueuedRequestAdmission::Continue
                }
                SequenceMemoryReservationOutcome::NoUnreservedSequenceSlot => {
                    remaining.push_back(QueuedRequest {
                        request,
                        demand,
                        queue_reservation,
                        times_bypassed_at_head,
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
    use crate::admission_request::AdmissionRequest;
    use crate::admission_workload_class::AdmissionWorkloadClass;
    use crate::admitted_request::AdmittedRequest;
    use crate::submission_outcome::SubmissionOutcome;

    fn controller() -> AdmissionController<&'static str> {
        AdmissionController::new(
            SequenceMemoryReservations::new(&tiny_capacity_plan(), &tiny_backend_profile())
                .unwrap(),
            &tiny_capacity_plan(),
            NonZeroUsize::try_from(tiny_backend_profile().tokens_per_kv_page).unwrap(),
            None,
        )
    }

    fn admitted_reservation<TRequest>(
        submission: SubmissionOutcome<TRequest>,
    ) -> SequenceReservation {
        match submission {
            SubmissionOutcome::Admitted(AdmittedRequest {
                sequence_memory: SequenceMemory { reservation, .. },
                ..
            }) => Some(reservation),
            SubmissionOutcome::Queued => None,
        }
        .unwrap()
    }

    fn admitted_requests<TRequest>(admitted: Vec<AdmittedRequest<TRequest>>) -> Vec<TRequest> {
        admitted
            .into_iter()
            .map(|AdmittedRequest { request, .. }| request)
            .collect()
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct TaggedRequest {
        label: &'static str,
        workload_class: AdmissionWorkloadClass,
    }

    impl AdmissionRequest for TaggedRequest {
        fn prompt_token_ids(&self) -> &[u32] {
            &[]
        }

        fn workload_class(&self) -> AdmissionWorkloadClass {
            self.workload_class
        }
    }

    impl AdmissionRequest for &'static str {
        fn prompt_token_ids(&self) -> &[u32] {
            &[]
        }

        fn workload_class(&self) -> AdmissionWorkloadClass {
            AdmissionWorkloadClass::Completion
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
            admitted_requests(
                controller
                    .finish_sequence(first, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap()
            ),
            ["third"]
        );
        assert_eq!(
            admitted_requests(
                controller
                    .finish_sequence(second, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap()
            ),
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
            drop(
                controller
                    .finish_sequence(bypass, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap(),
            );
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
        drop(
            controller
                .finish_sequence(first, &[], None, AdmissionWorkloadClass::Completion)
                .unwrap(),
        );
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
            admitted_requests(
                controller
                    .finish_sequence(first, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap()
            ),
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
        let after_first = admitted_requests(
            controller
                .finish_sequence(first, &[], None, AdmissionWorkloadClass::Completion)
                .unwrap(),
        );
        let after_second = admitted_requests(
            controller
                .finish_sequence(second, &[], None, AdmissionWorkloadClass::Completion)
                .unwrap(),
        );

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

        let backfilled = controller
            .finish_sequence(second, &[], None, AdmissionWorkloadClass::Completion)
            .unwrap();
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
            admitted_requests(
                controller
                    .finish_sequence(first, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap()
            ),
            ["large"]
        );
        assert_eq!(
            admitted_requests(
                controller
                    .finish_sequence(
                        short_reservation,
                        &[],
                        None,
                        AdmissionWorkloadClass::Completion
                    )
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
                admitted_requests(
                    controller
                        .finish_sequence(short, &[], None, AdmissionWorkloadClass::Completion)
                        .unwrap()
                ),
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
            admitted_requests(
                controller
                    .finish_sequence(first, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap()
            ),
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
            admitted_requests(
                controller
                    .finish_sequence(first, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap()
            ),
            ["third"]
        );
        assert_eq!(controller.queued_request_count(), 1);
        assert_eq!(
            admitted_requests(
                controller
                    .finish_sequence(second, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap()
            ),
            ["fourth"]
        );
    }

    #[test]
    fn queued_completion_admits_ahead_of_capped_queued_decision() {
        let mut capacity_plan = tiny_capacity_plan();
        capacity_plan.batch_row_capacity = 3;
        capacity_plan.kv_page_count = 16;
        let mut profile = tiny_backend_profile();
        profile.batch_row_capacity = 3;
        let mut controller = AdmissionController::new(
            SequenceMemoryReservations::new(&capacity_plan, &profile).unwrap(),
            &capacity_plan,
            NonZeroUsize::try_from(profile.tokens_per_kv_page).unwrap(),
            NonZeroUsize::new(1),
        );
        let completion_one = TaggedRequest {
            label: "c1",
            workload_class: AdmissionWorkloadClass::Completion,
        };
        let decision_one = TaggedRequest {
            label: "d1",
            workload_class: AdmissionWorkloadClass::Decision,
        };
        let decision_two = TaggedRequest {
            label: "d2",
            workload_class: AdmissionWorkloadClass::Decision,
        };

        let d1_idle =
            admitted_reservation(controller.submit(decision_one, 1, 1, 0).unwrap().unwrap());
        let d2_idle =
            admitted_reservation(controller.submit(decision_two, 1, 1, 0).unwrap().unwrap());
        let d3_idle =
            admitted_reservation(controller.submit(decision_two, 1, 1, 0).unwrap().unwrap());
        assert_eq!(controller.admitted_decision_count(), 3);
        assert_eq!(
            controller.submit(decision_two, 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        assert_eq!(
            controller.submit(completion_one, 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        let admitted_when_c1_queued = controller
            .finish_sequence(d3_idle, &[], None, AdmissionWorkloadClass::Decision)
            .unwrap();
        assert_eq!(
            admitted_when_c1_queued
                .iter()
                .map(|AdmittedRequest { request, .. }| *request)
                .collect::<Vec<_>>(),
            [completion_one]
        );
        let c1_from_queue = admitted_when_c1_queued
            .into_iter()
            .next()
            .unwrap()
            .sequence_memory
            .reservation;
        drop(
            controller
                .finish_sequence(d1_idle, &[], None, AdmissionWorkloadClass::Decision)
                .unwrap(),
        );
        let d2_after_d1 = controller
            .finish_sequence(d2_idle, &[], None, AdmissionWorkloadClass::Decision)
            .unwrap();
        let d2_res = d2_after_d1
            .into_iter()
            .next()
            .unwrap()
            .sequence_memory
            .reservation;
        drop(
            controller
                .finish_sequence(d2_res, &[], None, AdmissionWorkloadClass::Decision)
                .unwrap(),
        );
        drop(
            controller
                .finish_sequence(c1_from_queue, &[], None, AdmissionWorkloadClass::Completion)
                .unwrap(),
        );
    }

    #[test]
    fn work_conserving_decision_slot_cap_limits_decisions_only_when_completions_are_present() {
        let mut capacity_plan = tiny_capacity_plan();
        capacity_plan.batch_row_capacity = 3;
        capacity_plan.kv_page_count = 16;
        let mut profile = tiny_backend_profile();
        profile.batch_row_capacity = 3;
        let mut controller = AdmissionController::new(
            SequenceMemoryReservations::new(&capacity_plan, &profile).unwrap(),
            &capacity_plan,
            NonZeroUsize::try_from(profile.tokens_per_kv_page).unwrap(),
            NonZeroUsize::new(1),
        );
        let completion_one = TaggedRequest {
            label: "c1",
            workload_class: AdmissionWorkloadClass::Completion,
        };
        let completion_two = TaggedRequest {
            label: "c2",
            workload_class: AdmissionWorkloadClass::Completion,
        };
        let decision_one = TaggedRequest {
            label: "d1",
            workload_class: AdmissionWorkloadClass::Decision,
        };
        let decision_two = TaggedRequest {
            label: "d2",
            workload_class: AdmissionWorkloadClass::Decision,
        };

        let d1_idle =
            admitted_reservation(controller.submit(decision_one, 1, 1, 0).unwrap().unwrap());
        let d2_idle =
            admitted_reservation(controller.submit(decision_two, 1, 1, 0).unwrap().unwrap());
        assert_eq!(controller.admitted_decision_count(), 2);
        drop(
            controller
                .finish_sequence(d1_idle, &[], None, AdmissionWorkloadClass::Decision)
                .unwrap(),
        );
        drop(
            controller
                .finish_sequence(d2_idle, &[], None, AdmissionWorkloadClass::Decision)
                .unwrap(),
        );

        let c1 = admitted_reservation(controller.submit(completion_one, 1, 1, 0).unwrap().unwrap());
        let d1 = admitted_reservation(controller.submit(decision_one, 1, 1, 0).unwrap().unwrap());
        assert_eq!(
            controller.submit(decision_two, 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        assert_eq!(controller.admitted_completion_count(), 1);
        assert_eq!(controller.admitted_decision_count(), 1);
        assert_eq!(controller.queued_decision_count(), 1);
        assert_eq!(controller.queued_completion_count(), 0);

        let c2 = admitted_reservation(controller.submit(completion_two, 1, 1, 0).unwrap().unwrap());
        assert_eq!(controller.admitted_completion_count(), 2);
        assert_eq!(controller.queued_decision_count(), 1);

        assert_eq!(
            admitted_requests(
                controller
                    .finish_sequence(c2, &[], None, AdmissionWorkloadClass::Completion)
                    .unwrap()
            ),
            Vec::<TaggedRequest>::new()
        );
        let admitted_after_d1 = controller
            .finish_sequence(d1, &[], None, AdmissionWorkloadClass::Decision)
            .unwrap();
        assert_eq!(admitted_requests(admitted_after_d1), [decision_two]);
        assert_eq!(controller.queued_decision_count(), 0);
        drop(
            controller
                .finish_sequence(c1, &[], None, AdmissionWorkloadClass::Completion)
                .unwrap(),
        );
    }

    #[test]
    fn skipped_queued_completion_still_enforces_mixed_load_decision_cap() {
        let mut capacity_plan = tiny_capacity_plan();
        capacity_plan.batch_row_capacity = 4;
        capacity_plan.kv_page_count = 7;
        let mut profile = tiny_backend_profile();
        profile.batch_row_capacity = 4;
        let mut controller = AdmissionController::new(
            SequenceMemoryReservations::new(&capacity_plan, &profile).unwrap(),
            &capacity_plan,
            NonZeroUsize::try_from(profile.tokens_per_kv_page).unwrap(),
            NonZeroUsize::new(1),
        );
        let large_completion = TaggedRequest {
            label: "large_c",
            workload_class: AdmissionWorkloadClass::Completion,
        };
        let decision = TaggedRequest {
            label: "d",
            workload_class: AdmissionWorkloadClass::Decision,
        };

        let d1 = admitted_reservation(controller.submit(decision, 6, 6, 0).unwrap().unwrap());
        let d2 = admitted_reservation(controller.submit(decision, 2, 2, 0).unwrap().unwrap());
        assert_eq!(
            controller
                .submit(large_completion, 6, 6, 0)
                .unwrap()
                .unwrap(),
            SubmissionOutcome::Queued
        );
        assert_eq!(
            controller.submit(decision, 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );

        let admitted = controller
            .finish_sequence(d2, &[], None, AdmissionWorkloadClass::Decision)
            .unwrap();
        assert_eq!(admitted_requests(admitted), Vec::<TaggedRequest>::new());
        assert_eq!(controller.admitted_decision_count(), 1);
        assert_eq!(controller.queued_completion_count(), 1);
        assert_eq!(controller.queued_decision_count(), 1);
        drop(d1);
    }

    #[test]
    fn preempted_decision_at_head_does_not_block_incoming_or_queued_completions() {
        let mut capacity_plan = tiny_capacity_plan();
        capacity_plan.batch_row_capacity = 3;
        capacity_plan.kv_page_count = 16;
        let mut profile = tiny_backend_profile();
        profile.batch_row_capacity = 3;
        let mut controller = AdmissionController::new(
            SequenceMemoryReservations::new(&capacity_plan, &profile).unwrap(),
            &capacity_plan,
            NonZeroUsize::try_from(profile.tokens_per_kv_page).unwrap(),
            NonZeroUsize::new(1),
        );
        let completion = TaggedRequest {
            label: "c",
            workload_class: AdmissionWorkloadClass::Completion,
        };
        let decision = TaggedRequest {
            label: "d",
            workload_class: AdmissionWorkloadClass::Decision,
        };

        let d1 = admitted_reservation(controller.submit(decision, 1, 1, 0).unwrap().unwrap());
        let d2 = admitted_reservation(controller.submit(decision, 1, 1, 0).unwrap().unwrap());
        controller
            .preempt_sequence(decision, d2, &[], None, 1)
            .unwrap();

        let c1 = admitted_reservation(controller.submit(completion, 1, 1, 0).unwrap().unwrap());
        assert_eq!(controller.admitted_completion_count(), 1);
        assert_eq!(controller.queued_decision_count(), 1);

        let c2 = admitted_reservation(controller.submit(completion, 1, 1, 0).unwrap().unwrap());
        assert_eq!(
            controller.submit(completion, 1, 1, 0).unwrap().unwrap(),
            SubmissionOutcome::Queued
        );
        let admitted_c3 = controller
            .finish_sequence(c2, &[], None, AdmissionWorkloadClass::Completion)
            .unwrap();
        assert_eq!(admitted_requests(admitted_c3), [completion]);
        drop(d1);
        drop(c1);
    }
}
