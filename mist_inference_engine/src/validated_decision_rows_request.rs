use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

use crate::decision_rows_admission_context::DecisionRowsAdmissionContext;
use crate::planned_decision_fork::PlannedDecisionFork;

#[derive(Clone, Debug)]
pub struct ValidatedDecisionRowsRequest {
    pub(crate) admission_context: DecisionRowsAdmissionContext,
    pub(crate) request: DecisionRowsRequest,
    pub(crate) fork: PlannedDecisionFork,
    pub(crate) worst_case_token_count: usize,
}
