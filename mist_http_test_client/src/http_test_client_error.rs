use std::convert::Infallible;
use std::io;
use std::string::FromUtf8Error;

use axum::http;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HttpTestClientError {
    #[error("the event stream block {block:?} is not a data line")]
    EventNotData { block: String },
    #[error("the event data is not JSON")]
    EventDataNotJson(#[source] serde_json::Error),
    #[error("the HTTP connection cannot be established")]
    HttpConnectionNotEstablished(#[source] hyper::Error),
    #[error("the request cannot be built")]
    RequestNotBuildable(#[source] http::Error),
    #[error("the response body cannot be read")]
    ResponseBodyUnreadable(#[source] axum::Error),
    #[error("the response body is not UTF-8 text")]
    ResponseBodyNotUtf8(#[source] FromUtf8Error),
    #[error("the server address cannot be reached")]
    ServerAddressUnreachable(#[source] io::Error),
    #[error("the response body is not JSON")]
    ResponseBodyNotJson(#[source] serde_json::Error),
    #[error("the request cannot be exchanged over the connection")]
    RequestNotExchanged(#[source] hyper::Error),
    #[error("the response body cannot be read from the connection")]
    ResponseBodyNotReceived(#[source] hyper::Error),
    #[error("the router cannot answer")]
    RouterUnavailable(#[source] Infallible),
}
