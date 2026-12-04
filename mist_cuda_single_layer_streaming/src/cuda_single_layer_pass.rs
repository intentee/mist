use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

use crate::validated_requests_of_admission_context::ValidatedRequestsOfAdmissionContext;

pub struct CudaSingleLayerPass<'pass> {
    pub(crate) forward_pass_purpose: CudaForwardPassPurpose,
    pub(crate) requests: &'pass [DecisionRowsRequest],
    pub(crate) validated_requests_of_each_admission_context:
        Vec<ValidatedRequestsOfAdmissionContext>,
}

impl<'pass> CudaSingleLayerPass<'pass> {
    #[must_use]
    pub const fn new(
        forward_pass_purpose: CudaForwardPassPurpose,
        requests: &'pass [DecisionRowsRequest],
    ) -> Self {
        Self {
            forward_pass_purpose,
            requests,
            validated_requests_of_each_admission_context: Vec::new(),
        }
    }
}
