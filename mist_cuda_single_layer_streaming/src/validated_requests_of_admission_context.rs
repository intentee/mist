use mist_inference_engine::decision_rows_admission_context::DecisionRowsAdmissionContext;
use mist_inference_engine::validated_decision_rows_request::ValidatedDecisionRowsRequest;

pub(crate) struct ValidatedRequestsOfAdmissionContext {
    pub(crate) admission_context: DecisionRowsAdmissionContext,
    pub(crate) validated_requests: Vec<ValidatedDecisionRowsRequest>,
}
