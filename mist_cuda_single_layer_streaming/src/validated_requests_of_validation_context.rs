use mist_inference_engine::decision_rows_validation_context::DecisionRowsValidationContext;
use mist_inference_engine::validated_decision_rows_request::ValidatedDecisionRowsRequest;

pub struct ValidatedRequestsOfValidationContext {
    pub validation_context: DecisionRowsValidationContext,
    pub validated_requests: Vec<ValidatedDecisionRowsRequest>,
}
