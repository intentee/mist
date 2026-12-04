use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;

#[test]
fn capacity_whose_regions_overflow_usize_is_rejected() {
    let capacity = CudaGptqWorkspaceSize {
        hessian_columns: NonZeroU32::MIN,
        tensor_weight_count: NonZeroUsize::MAX,
        tensor_group_scale_count: NonZeroUsize::MIN,
    };

    assert!(matches!(
        CudaGptqWorkspace::reserve(&CudaDevice::open(0).unwrap(), capacity),
        Err(CudaGptqError::ArenaByteCountOverflow { capacity: rejected }) if rejected == capacity
    ));
}
