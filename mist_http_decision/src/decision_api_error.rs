use std::error::Error;

use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use thiserror::Error;

use mist_backend::backend::Backend;
use mist_decision_codec::decision_codec_error::DecisionCodecError;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_generation_over_engine_client::generation_gateway_error::GenerationGatewayError;
use mist_http_native::native_error_response::NativeErrorResponse;

/// Failures while serving `POST /v1/systemone`.
#[derive(Debug, Error)]
pub enum DecisionApiError<TBackend: Backend<Error: 'static>, TCompilerError, TConstraintError> {
    #[error("decision codec failed")]
    CodecFailed(#[source] DecisionCodecError),
    #[error("generation gateway failed")]
    GenerationFailed(#[source] GenerationGatewayError<TBackend, TCompilerError, TConstraintError>),
    #[error("escalate_below_confidence must be finite and within [0.0, 1.0]")]
    InvalidEscalationThreshold,
    #[error("the request body is not a valid systemone decision request")]
    RequestBodyRejected(#[source] JsonRejection),
    #[error("model `{requested}` is not served; expected `{served}`")]
    UnknownModel { requested: String, served: String },
}

impl<TBackend: Backend<Error: 'static>, TCompilerError, TConstraintError>
    DecisionApiError<TBackend, TCompilerError, TConstraintError>
{
    const fn kind(&self) -> &'static str {
        match self {
            Self::CodecFailed(_) => "decision_codec_failed",
            Self::GenerationFailed(error) => error.kind(),
            Self::InvalidEscalationThreshold => "invalid_escalation_threshold",
            Self::RequestBodyRejected(_) => "request_body_rejected",
            Self::UnknownModel { .. } => "unknown_model",
        }
    }

    fn status_code(&self) -> StatusCode {
        match self {
            Self::CodecFailed(
                DecisionCodecError::InsufficientOptions { .. }
                | DecisionCodecError::InvalidOptionScoreCount { .. }
                | DecisionCodecError::InvalidTemperature
                | DecisionCodecError::NoQuestions
                | DecisionCodecError::NonFiniteOptionScore { .. }
                | DecisionCodecError::TooManyOptions { .. },
            )
            | Self::InvalidEscalationThreshold
            | Self::UnknownModel { .. } => StatusCode::BAD_REQUEST,
            Self::RequestBodyRejected(rejection) => match rejection.status() {
                StatusCode::PAYLOAD_TOO_LARGE => StatusCode::PAYLOAD_TOO_LARGE,
                StatusCode::UNSUPPORTED_MEDIA_TYPE => StatusCode::UNSUPPORTED_MEDIA_TYPE,
                _ => StatusCode::BAD_REQUEST,
            },
            Self::GenerationFailed(error) => error.status_code(),
            Self::CodecFailed(
                DecisionCodecError::ChatPromptEncoding(_)
                | DecisionCodecError::ChatPromptRendering { .. }
                | DecisionCodecError::DuplicatePermutationIndex { .. }
                | DecisionCodecError::InsufficientLabelEntries { .. }
                | DecisionCodecError::InsufficientSingleTokenLabels { .. }
                | DecisionCodecError::MissingSelectedLogit { .. }
                | DecisionCodecError::NoBranches
                | DecisionCodecError::NonFiniteLogit { .. }
                | DecisionCodecError::PermutationIndexOutOfRange { .. }
                | DecisionCodecError::PermutationLengthMismatch { .. },
            ) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl<TBackend, TCompilerError, TConstraintError> IntoResponse
    for DecisionApiError<TBackend, TCompilerError, TConstraintError>
where
    TBackend: Backend<Error: 'static>,
    Self: Error + 'static,
{
    fn into_response(self) -> Response {
        NativeErrorResponse {
            status_code: self.status_code(),
            kind: self.kind(),
            message: error_chain_message(&self),
        }
        .into_response()
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use axum::http::StatusCode;

    use mist_backend_reference::reference_backend::ReferenceBackend;
    use mist_decision_codec::decision_codec_error::DecisionCodecError;

    use crate::decision_api_error::DecisionApiError;

    type TestDecisionApiError = DecisionApiError<ReferenceBackend, Infallible, Infallible>;

    #[test]
    fn internal_codec_failure_maps_to_internal_server_error() {
        let error = TestDecisionApiError::CodecFailed(DecisionCodecError::NoBranches);
        assert_eq!(
            (error.kind(), error.status_code()),
            ("decision_codec_failed", StatusCode::INTERNAL_SERVER_ERROR)
        );
    }
}
