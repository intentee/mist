use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

pub enum EngineWarmup<TTokenConstraint> {
    DecisionRows(DecisionRowsRequest),
    Generation(GenerationRequest<TTokenConstraint>),
}
