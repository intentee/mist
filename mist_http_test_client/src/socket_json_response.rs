use std::net::SocketAddr;

use axum::body::Body;
use axum::http::Method;
use axum::http::StatusCode;
use serde_json::Value;

use crate::http_test_client_error::HttpTestClientError;
use crate::response_bytes::ResponseBytes;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SocketJsonResponse {
    pub status: StatusCode,
    pub body: Value,
}

impl SocketJsonResponse {
    /// # Errors
    ///
    /// Returns the [`HttpTestClientError`] of a request that cannot be answered with JSON over a connection to the address.
    pub async fn get(address: SocketAddr, path: &str) -> Result<Self, HttpTestClientError> {
        Self::send(address, Method::GET, path, Body::empty()).await
    }

    /// # Errors
    ///
    /// Returns the [`HttpTestClientError`] of a request that cannot be answered with JSON over a connection to the address.
    pub async fn post(
        address: SocketAddr,
        path: &str,
        body: &Value,
    ) -> Result<Self, HttpTestClientError> {
        Self::send(address, Method::POST, path, Body::from(body.to_string())).await
    }

    async fn send(
        address: SocketAddr,
        method: Method,
        path: &str,
        body: Body,
    ) -> Result<Self, HttpTestClientError> {
        let ResponseBytes { status, bytes } =
            ResponseBytes::exchange_socket(address, method, path, body).await?;

        serde_json::from_slice(&bytes)
            .map(|body| Self { status, body })
            .map_err(HttpTestClientError::ResponseBodyNotJson)
    }

    #[must_use]
    pub fn field(&self, pointer: &str) -> Option<Value> {
        self.body.pointer(pointer).cloned()
    }
}
