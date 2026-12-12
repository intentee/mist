use axum::Router;
use axum::body::Body;
use axum::http::Method;
use axum::http::StatusCode;
use serde_json::Value;

use crate::http_test_client_error::HttpTestClientError;
use crate::response_bytes::ResponseBytes;
use crate::server_sent_data::ServerSentData;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventStreamResponse {
    pub status: StatusCode,
    pub data: Vec<ServerSentData>,
}

impl EventStreamResponse {
    /// # Errors
    ///
    /// Returns the [`HttpTestClientError`] of a request whose response is not a stream of data events.
    pub async fn post(
        router: Router,
        path: &str,
        body: &Value,
    ) -> Result<Self, HttpTestClientError> {
        let ResponseBytes { status, bytes } =
            ResponseBytes::fetch(router, Method::POST, path, Body::from(body.to_string())).await?;

        ServerSentData::parse_event_stream(bytes).map(|data| Self { status, data })
    }

    #[must_use]
    pub fn collect_string_field(&self, pointer: &str) -> String {
        (0..self.data.len())
            .filter_map(|index| {
                self.json_field(index, pointer)
                    .and_then(|value| value.as_str().map(str::to_owned))
            })
            .collect()
    }

    #[must_use]
    pub fn json_field(&self, index: usize, pointer: &str) -> Option<Value> {
        self.data
            .get(index)
            .and_then(|server_sent_data| match server_sent_data {
                ServerSentData::Done => None,
                ServerSentData::Json { value } => value.pointer(pointer).cloned(),
            })
    }

    /// # Errors
    ///
    /// Returns the [`HttpTestClientError`] of a request that cannot be built or dispatched.
    pub async fn start_and_drop(
        router: Router,
        path: &str,
        body: &Value,
    ) -> Result<StatusCode, HttpTestClientError> {
        ResponseBytes::start_and_drop_body(router, Method::POST, path, Body::from(body.to_string()))
            .await
    }
}
