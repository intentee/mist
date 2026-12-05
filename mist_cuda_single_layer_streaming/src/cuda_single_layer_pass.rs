use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_inference_engine::validated_decision_rows_request::ValidatedDecisionRowsRequest;

pub struct CudaSingleLayerPass<'pass> {
    pub(crate) forward_pass_purpose: CudaForwardPassPurpose,
    pub(crate) requests: &'pass [DecisionRowsRequest],
    pub(crate) validated_requests: Vec<ValidatedDecisionRowsRequest>,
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
            validated_requests: Vec::new(),
        }
    }
}
