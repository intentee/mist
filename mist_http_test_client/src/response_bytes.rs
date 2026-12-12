use std::net::SocketAddr;

use axum::Router;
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
use tokio::net::TcpStream;
use tower::ServiceExt;

use crate::http_test_client_error::HttpTestClientError;

pub struct ResponseBytes {
    pub status: StatusCode,
    pub bytes: Vec<u8>,
}

impl ResponseBytes {
    pub async fn exchange_socket(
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
        let bytes = response
            .into_body()
            .collect()
            .await
            .map_err(HttpTestClientError::ResponseBodyNotReceived)?
            .to_bytes()
            .to_vec();

        Ok(Self { status, bytes })
    }

    pub async fn fetch(
        router: Router,
        method: Method,
        path: &str,
        body: Body,
    ) -> Result<Self, HttpTestClientError> {
        Self::fetch_with_content_type(router, method, path, Some("application/json"), body).await
    }

    pub async fn fetch_with_content_type(
        router: Router,
        method: Method,
        path: &str,
        content_type: Option<&str>,
        body: Body,
    ) -> Result<Self, HttpTestClientError> {
        let mut request_builder = Request::builder().method(method).uri(path);

        if let Some(content_type) = content_type {
            request_builder = request_builder.header(CONTENT_TYPE, content_type);
        }

        let request = request_builder
            .body(body)
            .map_err(HttpTestClientError::RequestNotBuildable)?;
        let response = router
            .oneshot(request)
            .await
            .map_err(HttpTestClientError::RouterUnavailable)?;
        let status = response.status();

        response
            .into_body()
            .collect()
            .await
            .map(|collected| Self {
                status,
                bytes: collected.to_bytes().to_vec(),
            })
            .map_err(HttpTestClientError::ResponseBodyUnreadable)
    }

    /// # Errors
    ///
    /// Returns [`HttpTestClientError`] when the request cannot be built or dispatched.
    pub async fn start_and_drop_body(
        router: Router,
        method: Method,
        path: &str,
        body: Body,
    ) -> Result<StatusCode, HttpTestClientError> {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .header(CONTENT_TYPE, "application/json")
            .body(body)
            .map_err(HttpTestClientError::RequestNotBuildable)?;
        let response = router
            .oneshot(request)
            .await
            .map_err(HttpTestClientError::RouterUnavailable)?;

        Ok(response.status())
    }
}
