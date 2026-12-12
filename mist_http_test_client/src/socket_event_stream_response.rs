use std::net::SocketAddr;

use axum::body::Body;
use axum::http::Method;
use axum::http::StatusCode;
use serde_json::Value;

use crate::http_test_client_error::HttpTestClientError;
use crate::response_bytes::ResponseBytes;
use crate::server_sent_data::ServerSentData;

/// SSE response parsed from a real TCP HTTP/1.1 connection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SocketEventStreamResponse {
    pub status: StatusCode,
    pub data: Vec<ServerSentData>,
}

impl SocketEventStreamResponse {
    /// Sends a JSON `POST` request to `address` and parses the SSE event stream body.
    ///
    /// # Errors
    ///
    /// Returns [`HttpTestClientError`] when the connection fails or the response is not valid SSE.
    pub async fn post(
        address: SocketAddr,
        path: &str,
        body: &Value,
    ) -> Result<Self, HttpTestClientError> {
        let ResponseBytes { status, bytes } = ResponseBytes::exchange_socket(
            address,
            Method::POST,
            path,
            Body::from(body.to_string()),
        )
        .await?;

        ServerSentData::parse_event_stream(bytes).map(|data| Self { status, data })
    }
}
