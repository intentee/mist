use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_inference_engine::generation_request::GenerationRequest;

pub enum EngineWarmup<TTokenConstraint> {
    DecisionRows(DecisionRowsRequest),
    Generation(GenerationRequest<TTokenConstraint>),
}
