use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

use crate::validated_requests_of_context::ValidatedRequestsOfContext;

pub struct CudaSingleLayerRequests<'requests> {
    pub(crate) requests: &'requests [DecisionRowsRequest],
    pub(crate) validations_of_each_context: Vec<ValidatedRequestsOfContext>,
}

impl<'requests> CudaSingleLayerRequests<'requests> {
    #[must_use]
    pub const fn new(requests: &'requests [DecisionRowsRequest]) -> Self {
        Self {
            requests,
            validations_of_each_context: Vec::new(),
        }
    }
}
