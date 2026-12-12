use axum::Router;
use axum::body::Body;
use axum::http::Method;
use axum::http::Request;
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use http_body_util::BodyExt;
use tower::ServiceExt;

use crate::http_test_client_error::HttpTestClientError;

pub struct ResponseBytes {
    pub status: StatusCode,
    pub bytes: Vec<u8>,
}

impl ResponseBytes {
    pub async fn fetch(
        router: Router,
        method: Method,
        path: &str,
        body: Body,
    ) -> Result<Self, HttpTestClientError> {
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
