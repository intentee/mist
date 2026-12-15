use std::io;
use std::path::PathBuf;

use thiserror::Error;

use mist_decision_eval_metrics::decision_eval_error::DecisionEvalError;
use mist_http_test_client::http_test_client_error::HttpTestClientError;

/// Failures while loading decision benchmark datasets or evaluating `/v1/systemone`.
#[derive(Debug, Error)]
pub enum DecisionEvalRunnerError {
    #[error("dataset file `{path}` could not be read")]
    DatasetReadFailed {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("dataset line {line_number} in `{path}` is not valid JSON")]
    DatasetJsonInvalid {
        path: PathBuf,
        line_number: usize,
        #[source]
        source: serde_json::Error,
    },
    #[error("dataset line {line_number} in `{path}` is missing required field `{field}`")]
    DatasetFieldMissing {
        path: PathBuf,
        line_number: usize,
        field: &'static str,
    },
    #[error("POST /v1/systemone failed on item `{item_id}`")]
    HttpRequestFailed {
        item_id: String,
        #[source]
        source: HttpTestClientError,
    },
    #[error("POST /v1/systemone returned non-200 status {status} on item `{item_id}`: {body}")]
    NonSuccessStatus {
        item_id: String,
        status: u16,
        body: String,
    },
    #[error("POST /v1/systemone response missing expected decision payload on item `{item_id}`")]
    MissingDecisionPayload { item_id: String },
    #[error("decision metric aggregation failed")]
    MetricsFailed(#[source] DecisionEvalError),
}
