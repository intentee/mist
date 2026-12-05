use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

use crate::decision_rows_validation_context::DecisionRowsValidationContext;
use crate::planned_decision_fork::PlannedDecisionFork;

#[derive(Clone, Debug)]
pub struct ValidatedDecisionRowsRequest {
    pub(crate) validation_context: DecisionRowsValidationContext,
    pub(crate) request: DecisionRowsRequest,
    pub(crate) fork: PlannedDecisionFork,
    pub(crate) worst_case_token_count: usize,
}
