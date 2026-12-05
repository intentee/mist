use std::num::NonZeroUsize;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_backend::backend_profile::BackendProfile;
use mist_backend::sequence_readout_shape::SequenceReadoutShape;

use mist_admission_controller::admission_controller_error::AdmissionControllerError;
use mist_kv_memory::kv_memory_error::KvMemoryError;
use mist_sequence_memory_reservations::sequence_memory_reservations_error::SequenceMemoryReservationsError;
use mist_step_scheduler::step_scheduler_error::StepSchedulerError;

use crate::decision_rows_validation_context::DecisionRowsValidationContext;

#[derive(Debug, Error)]
pub enum InferenceEngineError<TBackendError> {
    #[error(
        "the backend's profile {backend_profile:?} differs from the profile {planned_backend_profile:?} the engine was planned for"
    )]
    BackendProfileDiffersFromPlan {
        backend_profile: Box<BackendProfile>,
        planned_backend_profile: Box<BackendProfile>,
    },
    #[error(
        "the backend returned {output_sequence_count} sequence outputs for {scheduled_sequence_count} scheduled sequences"
    )]
    BackendOutputCountMismatch {
        scheduled_sequence_count: usize,
        output_sequence_count: usize,
    },
    #[error(
        "the backend returned readouts shaped {returned_readout_shapes:?} where the step requested {requested_readout_shapes:?}"
    )]
    BackendReadoutShapesMismatch {
        requested_readout_shapes: Vec<SequenceReadoutShape>,
        returned_readout_shapes: Vec<SequenceReadoutShape>,
    },
    #[error("the backend failed to run a step")]
    BackendStepFailed(#[source] TBackendError),
    #[error(
        "the readout offset {row_token_offset} of decision row {row_index} is in the {shared_prefix_token_count} tokens of the shared prefix, which the row does not compute"
    )]
    DecisionRowReadoutOffsetInSharedPrefix {
        row_index: usize,
        row_token_offset: usize,
        shared_prefix_token_count: usize,
    },
    #[error(
        "the readout offset {row_token_offset} of decision row {row_index} is outside its {row_token_count} tokens"
    )]
    DecisionRowReadoutOffsetOutsideRow {
        row_index: usize,
        row_token_offset: usize,
        row_token_count: usize,
    },
    #[error("the readout offsets of decision row {row_index} are not strictly increasing")]
    DecisionRowReadoutOffsetsNotStrictlyIncreasing { row_index: usize },
    #[error("decision row {row_index} has no tokens")]
    DecisionRowWithoutTokens { row_index: usize },
    #[error("the generation request has no prompt tokens")]
    EmptyPrompt,
    #[error(
        "the prompt token id {token_id} is outside the {embedding_row_count} embedding rows of the model"
    )]
    PromptTokenIdOutsideEmbedding {
        token_id: u32,
        embedding_row_count: u32,
    },
    #[error("the prompt token id {token_id} is logit padding the vocabulary assigns no token to")]
    PromptTokenIdUnassigned { token_id: u32 },
    #[error(
        "the decision rows were validated for another vocabulary, embedding row count or snapshot pages per fork than the engine's"
    )]
    DecisionRowsValidationContextDiffers {
        validation_context_of_request: Box<DecisionRowsValidationContext>,
        validation_context_of_engine: Box<DecisionRowsValidationContext>,
    },
    #[error("the KV memory cannot cache the filled KV pages of a sequence")]
    FilledKvPageCachingFailed(#[source] KvMemoryError),
    #[error(
        "admission control cannot release a finished sequence or reserve memory for a queued request"
    )]
    FinishedSequenceReleaseFailed(#[source] AdmissionControllerError),
    #[error("the KV pages of one recurrent state do not fit in memory-sized integers")]
    KvPagesPerRecurrentStateExceedsUsize(#[source] TryFromIntError),
    #[error("a sequence position does not fit the backend's 32-bit positions")]
    SequencePositionExceedsU32(#[source] TryFromIntError),
    #[error("the sequence memory reservations cannot be created from the capacity plan")]
    SequenceMemoryReservationsNotCreatable(#[source] SequenceMemoryReservationsError),
    #[error("the state snapshot interval in tokens overflows memory-sized integers")]
    StateSnapshotIntervalOverflow,
    #[error("the state snapshot interval in KV pages does not fit in memory-sized integers")]
    StateSnapshotIntervalExceedsUsize(#[source] TryFromIntError),
    #[error("the step scheduler cannot be created from the backend profile")]
    StepSchedulerNotCreatable(#[source] StepSchedulerError),
    #[error("the KV page size does not fit in memory-sized integers")]
    TokensPerKvPageExceedsUsize(#[source] TryFromIntError),
    #[error("admission control cannot reserve memory for a submitted request")]
    AdmissionControllerFailedOnSubmission(#[source] AdmissionControllerError),
    #[error("the request was rejected by admission control")]
    SubmissionRejected(#[source] AdmissionControllerError),
    #[error("the worst case of the request does not fit in 64 bits")]
    WorstCaseTokenCountExceedsU64(#[source] TryFromIntError),
    #[error("the private snapshot page count of the request does not fit in 64 bits")]
    PrivateSnapshotKvPageCountExceedsU64(#[source] TryFromIntError),
    #[error(
        "{prompt_token_count} prompt tokens plus at most {max_generated_token_count} generated tokens overflow the token count"
    )]
    WorstCaseTokenCountOverflow {
        prompt_token_count: usize,
        max_generated_token_count: NonZeroUsize,
    },
}

impl<TBackendError> InferenceEngineError<TBackendError> {
    #[must_use]
    pub const fn is_over_capacity(&self) -> bool {
        matches!(
            self,
            Self::SubmissionRejected(
                AdmissionControllerError::QueueOverCapacityKvPages { .. }
                    | AdmissionControllerError::QueueOverCapacityBatchRows
            )
        )
    }
}
