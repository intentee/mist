use std::error::Error;

use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use thiserror::Error;

use mist_backend::backend::Backend;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_generation_over_engine_client::generation_gateway_error::GenerationGatewayError;

use mist_http_native::native_error_response::NativeErrorResponse;

#[derive(Debug, Error)]
pub enum NativeGenerationApiError<
    TBackend: Backend<Error: 'static>,
    TCompilerError,
    TConstraintError,
> {
    #[error("the generation cannot be served")]
    GenerationFailed(#[source] GenerationGatewayError<TBackend, TCompilerError, TConstraintError>),
    #[error("the request body is not a generation request")]
    RequestBodyRejected(#[source] JsonRejection),
    #[error("log_probabilities.included.top_count {requested} exceeds the maximum of {maximum}")]
    TopLogProbabilityCountExceedsMaximum { requested: usize, maximum: usize },
}

impl<TBackend: Backend<Error: 'static>, TCompilerError, TConstraintError>
    NativeGenerationApiError<TBackend, TCompilerError, TConstraintError>
{
    const fn kind(&self) -> &'static str {
        match self {
            Self::GenerationFailed(generation_gateway_error) => generation_gateway_error.kind(),
            Self::RequestBodyRejected(_) => "request_body_rejected",
            Self::TopLogProbabilityCountExceedsMaximum { .. } => {
                "top_log_probability_count_exceeds_maximum"
            }
        }
    }

    fn status_code(&self) -> StatusCode {
        match self {
            Self::GenerationFailed(generation_gateway_error) => {
                generation_gateway_error.status_code()
            }
            Self::RequestBodyRejected(json_rejection) => match json_rejection.status() {
                StatusCode::PAYLOAD_TOO_LARGE => StatusCode::PAYLOAD_TOO_LARGE,
                StatusCode::UNSUPPORTED_MEDIA_TYPE => StatusCode::UNSUPPORTED_MEDIA_TYPE,
                _ => StatusCode::BAD_REQUEST,
            },
            Self::TopLogProbabilityCountExceedsMaximum { .. } => StatusCode::BAD_REQUEST,
        }
    }
}

impl<TBackend, TCompilerError, TConstraintError> IntoResponse
    for NativeGenerationApiError<TBackend, TCompilerError, TConstraintError>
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
