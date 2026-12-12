use std::error::Error;

use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use thiserror::Error;

use mist_backend::backend::Backend;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_error_chain_message::error_chain_message::error_chain_message;

use crate::native_error_response::NativeErrorResponse;

#[derive(Debug, Error)]
pub enum NativeStatusApiError<TBackend: Backend<Error: 'static>> {
    #[error("the engine did not report its occupancy")]
    OccupancyNotReported(#[source] EngineClientError<TBackend>),
}

impl<TBackend: Backend<Error: 'static> + 'static> IntoResponse for NativeStatusApiError<TBackend>
where
    Self: Error + 'static,
{
    fn into_response(self) -> Response {
        NativeErrorResponse {
            status_code: StatusCode::SERVICE_UNAVAILABLE,
            kind: "occupancy_not_reported",
            message: error_chain_message(&self),
        }
        .into_response()
    }
}
