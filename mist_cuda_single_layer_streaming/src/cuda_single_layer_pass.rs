use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;

use crate::cuda_single_layer_requests::CudaSingleLayerRequests;

pub struct CudaSingleLayerPass<'pass, 'requests> {
    pub(crate) forward_pass_purpose: CudaForwardPassPurpose,
    pub(crate) requests: &'pass mut CudaSingleLayerRequests<'requests>,
}

impl<'pass, 'requests> CudaSingleLayerPass<'pass, 'requests> {
    #[must_use]
    pub const fn new(
        forward_pass_purpose: CudaForwardPassPurpose,
        requests: &'pass mut CudaSingleLayerRequests<'requests>,
    ) -> Self {
        Self {
            forward_pass_purpose,
            requests,
        }
    }
}
