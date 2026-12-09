use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;

#[derive(Debug)]
pub struct DeltaRuleCaseStates {
    pub allocation: CudaDeviceAllocation,
    pub fragments: RecurrentStateFragments,
    pub first_open_chunk_rows_fragment: u32,
    pub first_open_chunk_keys_fragment: u32,
}
