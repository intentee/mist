use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::admission_demand::AdmissionDemand;
use crate::decision_rows_validation_context::DecisionRowsValidationContext;
use crate::planned_decision_fork::PlannedDecisionFork;

#[derive(Clone, Debug)]
pub struct ValidatedDecisionRowsRequest {
    pub validation_context: DecisionRowsValidationContext,
    pub(crate) request: DecisionRowsRequest,
    pub(crate) planned_fork: PlannedDecisionFork,
    pub(crate) admission_demand: AdmissionDemand,
    pub(crate) worst_case_token_count: usize,
}
