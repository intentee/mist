use tokio::sync::oneshot;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::decision_id::DecisionId;
use mist_continuous_batching_engine::engine_occupancy::EngineOccupancy;
use mist_continuous_batching_engine::generation_id::GenerationId;
use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::generation_sender::GenerationSender;

pub enum EngineCommand<TBackend: Backend, TTokenConstraint: TokenConstraint> {
    Submit {
        request: GenerationRequest<TTokenConstraint>,
        generation_sender: GenerationSender<TTokenConstraint::Error>,
        reply: oneshot::Sender<Result<GenerationId, InferenceEngineError<TBackend::Error>>>,
    },
    SubmitDecisionRows {
        request: DecisionRowsRequest,
        row_readout_vectors: oneshot::Sender<Vec<DecisionRowReadoutVectors>>,
        reply: oneshot::Sender<Result<DecisionId, InferenceEngineError<TBackend::Error>>>,
    },
    ReportOccupancy {
        reply: oneshot::Sender<EngineOccupancy>,
    },
    Shutdown,
}
