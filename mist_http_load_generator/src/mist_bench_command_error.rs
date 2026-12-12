use std::io;

use hyper::body::Bytes;
use hyper::http;
use serde_json::Value;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MistBenchCommandError {
    #[error("the asynchronous runtime of the benchmark cannot be built")]
    AsyncRuntimeNotBuilt(#[source] io::Error),
    #[error("a TCP connection to the server cannot be established")]
    TcpConnectionNotEstablished(#[source] io::Error),
    #[error("an HTTP connection to the server cannot be established")]
    HttpConnectionNotEstablished(#[source] hyper::Error),
    #[error("the HTTP connection carrying a benchmark request failed")]
    HttpConnectionFailedAfterHandshake(#[source] hyper::Error),
    #[error("a benchmark request cannot be built")]
    RequestNotBuildable(#[source] http::Error),
    #[error("a benchmark request cannot be exchanged with the server")]
    RequestNotExchanged(#[source] hyper::Error),
    #[error("the body of a benchmark response cannot be received")]
    ResponseBodyNotReceived(#[source] hyper::Error),
    #[error("the body {body:?} of a successful benchmark response is not JSON")]
    ResponseBodyNotJson {
        #[source]
        source: serde_json::Error,
        body: Bytes,
    },
    #[error("the server answered a benchmark request with status {status}: {body:?}")]
    ResponseStatusNotOk { status: u16, body: Bytes },
    #[error("the mist generation response {response_body} holds no generated_tokens array")]
    MistResponseWithoutGeneratedTokensArray { response_body: Value },
    #[error(
        "the OpenAI completion response {response_body} holds no usage.completion_tokens count"
    )]
    OpenAiResponseWithoutCompletionTokensCount { response_body: Value },
    #[error(
        "a response generated {generated_token_count} tokens instead of the requested {requested_output_token_count}"
    )]
    GeneratedTokenCountMismatch {
        generated_token_count: u64,
        requested_output_token_count: u32,
    },
    #[error("a benchmark report cannot be written")]
    ReportNotWritten(#[source] io::Error),
}
