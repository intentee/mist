use thiserror::Error;

use serde_json::Value;

#[derive(Debug, Error)]
pub enum MistBenchCommandError {
    #[error("the benchmark runtime cannot be built")]
    RuntimeNotBuilt(#[source] std::io::Error),
    #[error("the server address cannot be reached")]
    ServerAddressUnreachable(#[source] std::io::Error),
    #[error("an HTTP connection to the server cannot be established")]
    HttpConnectionNotEstablished(#[source] hyper::Error),
    #[error("the HTTP connection carrying a benchmark request failed")]
    HttpConnectionFailed(#[source] hyper::Error),
    #[error("a benchmark request cannot be built")]
    RequestNotBuildable(#[source] hyper::http::Error),
    #[error("a benchmark request cannot be exchanged with the server")]
    RequestNotExchanged(#[source] hyper::Error),
    #[error("the body of a benchmark response cannot be received")]
    ResponseBodyNotReceived(#[source] hyper::Error),
    #[error("the body of a benchmark response is not JSON")]
    ResponseBodyNotJson(#[source] serde_json::Error),
    #[error("the server answered a benchmark request with status {status}: {body}")]
    ResponseStatusNotOk { status: u16, body: Value },
    #[error("a mist generation response holds no generated_tokens array")]
    MistGeneratedTokensMissing,
    #[error("an OpenAI completion response holds no usage.completion_tokens count")]
    OpenAiCompletionTokensMissing,
    #[error(
        "a response generated {generated_token_count} tokens instead of the requested {output_token_count}"
    )]
    GeneratedTokenCountMismatch {
        generated_token_count: u64,
        output_token_count: u32,
    },
    #[error("a benchmark report cannot be written")]
    ReportNotWritten(#[source] std::io::Error),
}
