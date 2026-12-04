use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

#[derive(Clone, Copy)]
pub struct CudaSingleLayerPass<'pass> {
    pub forward_pass_purpose: CudaForwardPassPurpose,
    pub requests: &'pass [DecisionRowsRequest],
}
