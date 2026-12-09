use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use thiserror::Error;

use mist_backend::backend::Backend;
use mist_decision_over_engine_client::decision_gateway_error::DecisionGatewayError;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_http_native::native_error_response::NativeErrorResponse;

#[derive(Debug, Error)]
pub enum NativeDecisionApiError<TBackend: Backend<Error: 'static>, TCodecError> {
    #[error("the decision failed")]
    DecisionFailed(#[source] DecisionGatewayError<TBackend, TCodecError>),
    #[error("the request body is not a decision request")]
    RequestBodyRejected(#[source] JsonRejection),
}

impl<TBackend: Backend<Error: 'static>, TCodecError> NativeDecisionApiError<TBackend, TCodecError> {
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::DecisionFailed(decision_gateway_error) => decision_gateway_error.kind(),
            Self::RequestBodyRejected(_) => "request_body_rejected",
        }
    }

    #[must_use]
    pub const fn status_code(&self) -> StatusCode {
        match self {
            Self::DecisionFailed(decision_gateway_error) => decision_gateway_error.status_code(),
            Self::RequestBodyRejected(_) => StatusCode::BAD_REQUEST,
        }
    }
}

impl<TBackend, TCodecError> IntoResponse for NativeDecisionApiError<TBackend, TCodecError>
where
    TBackend: Backend<Error: 'static>,
    Self: std::error::Error + 'static,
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
