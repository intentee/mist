use axum::http::StatusCode;
use thiserror::Error;
use tokio::sync::oneshot::error::RecvError;

use mist_backend::backend::Backend;
use mist_engine_client::engine_client_error::EngineClientError;

#[derive(Debug, Error)]
pub enum DecisionGatewayError<TBackend: Backend<Error: 'static>, TCodecError> {
    #[error("the decision request cannot be rendered into decision rows")]
    DecisionNotRenderable(#[source] TCodecError),
    #[error("the engine stopped before the decision rows were read out")]
    EngineStoppedDuringDecision(#[source] RecvError),
    #[error("the question scores cannot be computed from the readout vectors")]
    QuestionScoresNotComputable(#[source] TCodecError),
    #[error("the decision rows cannot be submitted to the engine")]
    SubmissionFailed(#[source] EngineClientError<TBackend>),
}

impl<TBackend: Backend<Error: 'static>, TCodecError> DecisionGatewayError<TBackend, TCodecError> {
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::DecisionNotRenderable(_) => "decision_not_renderable",
            Self::EngineStoppedDuringDecision(_) => "engine_stopped_during_decision",
            Self::QuestionScoresNotComputable(_) => "question_scores_not_computable",
            Self::SubmissionFailed(_) => "submission_failed",
        }
    }

    #[must_use]
    pub const fn status_code(&self) -> StatusCode {
        match self {
            Self::SubmissionFailed(EngineClientError::SubmissionRejected(
                inference_engine_error,
            )) if inference_engine_error.is_over_capacity() => StatusCode::TOO_MANY_REQUESTS,
            Self::DecisionNotRenderable(_)
            | Self::SubmissionFailed(EngineClientError::SubmissionRejected(_)) => {
                StatusCode::BAD_REQUEST
            }
            Self::EngineStoppedDuringDecision(_)
            | Self::SubmissionFailed(EngineClientError::EngineStopped(_)) => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            Self::QuestionScoresNotComputable(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Error as FormatError;

    use axum::http::StatusCode;
    use tokio::sync::oneshot;

    use mist_admission_controller::admission_controller_error::AdmissionControllerError;
    use mist_backend_reference::reference_backend::ReferenceBackend;
    use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
    use mist_engine_client::engine_client_error::EngineClientError;

    use super::DecisionGatewayError;

    fn stopped_engine_receive_error() -> oneshot::error::RecvError {
        let (sender, receiver) = oneshot::channel::<()>();

        drop(sender);

        receiver.blocking_recv().unwrap_err()
    }

    fn kind_and_status(error: &TinyDecisionGatewayError) -> [String; 2] {
        [error.kind().to_owned(), error.status_code().to_string()]
    }

    type TinyDecisionGatewayError = DecisionGatewayError<ReferenceBackend, FormatError>;

    #[test]
    fn decision_that_cannot_be_rendered_is_a_bad_request() {
        assert_eq!(
            kind_and_status(&TinyDecisionGatewayError::DecisionNotRenderable(
                FormatError
            )),
            [
                "decision_not_renderable".to_owned(),
                StatusCode::BAD_REQUEST.to_string()
            ]
        );
    }

    #[test]
    fn decision_cut_short_when_the_engine_stops_is_unavailable() {
        assert_eq!(
            kind_and_status(&TinyDecisionGatewayError::EngineStoppedDuringDecision(
                stopped_engine_receive_error()
            )),
            [
                "engine_stopped_during_decision".to_owned(),
                StatusCode::SERVICE_UNAVAILABLE.to_string()
            ]
        );
    }

    #[test]
    fn question_scores_that_cannot_be_computed_are_a_server_error() {
        assert_eq!(
            kind_and_status(&TinyDecisionGatewayError::QuestionScoresNotComputable(
                FormatError
            )),
            [
                "question_scores_not_computable".to_owned(),
                StatusCode::INTERNAL_SERVER_ERROR.to_string()
            ]
        );
    }

    #[test]
    fn submission_to_a_stopped_engine_is_unavailable() {
        assert_eq!(
            kind_and_status(&TinyDecisionGatewayError::SubmissionFailed(
                EngineClientError::EngineStopped(stopped_engine_receive_error())
            )),
            [
                "submission_failed".to_owned(),
                StatusCode::SERVICE_UNAVAILABLE.to_string()
            ]
        );
    }

    #[test]
    fn submission_rejected_by_a_full_queue_is_too_many_requests() {
        assert_eq!(
            kind_and_status(&TinyDecisionGatewayError::SubmissionFailed(
                EngineClientError::SubmissionRejected(InferenceEngineError::SubmissionRejected(
                    AdmissionControllerError::QueueOverCapacityBatchRows
                ))
            )),
            [
                "submission_failed".to_owned(),
                StatusCode::TOO_MANY_REQUESTS.to_string()
            ]
        );
    }

    #[test]
    fn submission_the_engine_rejects_otherwise_is_a_bad_request() {
        assert_eq!(
            kind_and_status(&TinyDecisionGatewayError::SubmissionFailed(
                EngineClientError::SubmissionRejected(InferenceEngineError::EmptyPrompt)
            )),
            [
                "submission_failed".to_owned(),
                StatusCode::BAD_REQUEST.to_string()
            ]
        );
    }
}
