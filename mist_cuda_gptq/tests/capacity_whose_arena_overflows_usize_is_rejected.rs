use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;

#[test]
fn capacity_whose_arena_overflows_usize_is_rejected() {
    let capacity = CudaGptqWorkspaceSize {
        hessian_columns: NonZeroU32::MIN,
        tensor_weight_count: NonZeroUsize::new(usize::MAX / size_of::<f32>()).unwrap(),
        tensor_group_scale_count: NonZeroUsize::MIN,
    };

    assert!(matches!(
        CudaGptqWorkspace::reserve(&CudaDevice::open(0).unwrap(), capacity),
        Err(CudaGptqError::ArenaByteCountOverflow { capacity: rejected }) if rejected == capacity
    ));
}
