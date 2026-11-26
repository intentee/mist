use std::net::SocketAddr;

use axum::body::Body;
use axum::http::Method;
use axum::http::Request;
use axum::http::StatusCode;
use axum::http::header::CONNECTION;
use axum::http::header::CONTENT_TYPE;
use axum::http::header::HOST;
use http_body_util::BodyExt;
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tokio::net::TcpStream;

use crate::http_test_client_error::HttpTestClientError;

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
        let tcp_stream = TcpStream::connect(address)
            .await
            .map_err(HttpTestClientError::ServerAddressUnreachable)?;
        let (mut request_sender, connection) = http1::handshake(TokioIo::new(tcp_stream))
            .await
            .map_err(HttpTestClientError::HttpConnectionNotEstablished)?;

        tokio::spawn(connection);

        let request = Request::builder()
            .method(method)
            .uri(path)
            .header(HOST, address.to_string())
            .header(CONTENT_TYPE, "application/json")
            .header(CONNECTION, "close")
            .body(body)
            .map_err(HttpTestClientError::RequestNotBuildable)?;
        let response = request_sender
            .send_request(request)
            .await
            .map_err(HttpTestClientError::RequestNotExchanged)?;
        let status = response.status();
        let body_bytes = response
            .into_body()
            .collect()
            .await
            .map_err(HttpTestClientError::ResponseBodyNotReceived)?
            .to_bytes();

        serde_json::from_slice(&body_bytes)
            .map(|body| Self { status, body })
            .map_err(HttpTestClientError::ResponseBodyNotJson)
    }

    #[must_use]
    pub fn field(&self, pointer: &str) -> Option<Value> {
        self.body.pointer(pointer).cloned()
    }
}
