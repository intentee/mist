use mist_inference_engine::decision_rows_validation_context::DecisionRowsValidationContext;
use mist_inference_engine::validated_decision_rows_request::ValidatedDecisionRowsRequest;

pub(crate) struct ValidatedRequestsOfValidationContext {
    pub(crate) validation_context: DecisionRowsValidationContext,
    pub(crate) validated_requests: Vec<ValidatedDecisionRowsRequest>,
}
