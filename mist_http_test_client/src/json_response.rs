use axum::Router;
use axum::body::Body;
use axum::http::Method;
use axum::http::StatusCode;
use serde_json::Value;

use crate::http_test_client_error::HttpTestClientError;
use crate::response_bytes::ResponseBytes;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JsonResponse {
    pub status: StatusCode,
    pub body: Value,
}

impl JsonResponse {
    /// # Errors
    ///
    /// Returns the [`HttpTestClientError`] of a request that cannot be answered with JSON.
    pub async fn get(router: Router, path: &str) -> Result<Self, HttpTestClientError> {
        Self::send(router, Method::GET, path, Body::empty()).await
    }

    /// # Errors
    ///
    /// Returns the [`HttpTestClientError`] of a request that cannot be answered with JSON.
    pub async fn post(
        router: Router,
        path: &str,
        body: &Value,
    ) -> Result<Self, HttpTestClientError> {
        Self::send(router, Method::POST, path, Body::from(body.to_string())).await
    }

    /// # Errors
    ///
    /// Returns the [`HttpTestClientError`] of a request that cannot be answered with JSON.
    pub async fn post_raw(
        router: Router,
        path: &str,
        content_type: Option<&str>,
        body: Vec<u8>,
    ) -> Result<Self, HttpTestClientError> {
        ResponseBytes::fetch_with_content_type(
            router,
            Method::POST,
            path,
            content_type,
            Body::from(body),
        )
        .await
        .and_then(|ResponseBytes { status, bytes }| {
            serde_json::from_slice(&bytes)
                .map(|body| Self { status, body })
                .map_err(HttpTestClientError::ResponseBodyNotJson)
        })
    }

    async fn send(
        router: Router,
        method: Method,
        path: &str,
        body: Body,
    ) -> Result<Self, HttpTestClientError> {
        ResponseBytes::fetch(router, method, path, body)
            .await
            .and_then(|ResponseBytes { status, bytes }| {
                serde_json::from_slice(&bytes)
                    .map(|body| Self { status, body })
                    .map_err(HttpTestClientError::ResponseBodyNotJson)
            })
    }

    #[must_use]
    pub fn field(&self, pointer: &str) -> Option<Value> {
        self.body.pointer(pointer).cloned()
    }

    /// # Errors
    ///
    /// Returns the [`HttpTestClientError`] of a request that cannot be answered with text.
    pub async fn text(router: Router, path: &str) -> Result<String, HttpTestClientError> {
        ResponseBytes::fetch(router, Method::GET, path, Body::empty())
            .await
            .and_then(|ResponseBytes { bytes, .. }| {
                String::from_utf8(bytes).map_err(HttpTestClientError::ResponseBodyNotUtf8)
            })
    }
}
