use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::validated_requests_of_validation_context::ValidatedRequestsOfValidationContext;

pub struct CudaSingleLayerRequests<'requests> {
    pub(crate) requests: &'requests [DecisionRowsRequest],
    pub(crate) validations_of_each_validation_context: Vec<ValidatedRequestsOfValidationContext>,
}

impl<'requests> CudaSingleLayerRequests<'requests> {
    #[must_use]
    pub const fn new(requests: &'requests [DecisionRowsRequest]) -> Self {
        Self {
            requests,
            validations_of_each_validation_context: Vec::new(),
        }
    }
}
