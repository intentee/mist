use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_kernels::cuda_kernel::CudaKernel;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;

#[test]
fn token_id_past_the_embedding_rows_fails_the_kernel() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let embedding_rows_allocation = device.allocate_memory(24).unwrap();
    let token_ids_allocation = device.allocate_memory(4).unwrap();
    let gathered_rows_allocation = device.allocate_memory(6).unwrap();

    device
        .copy_to_device(&embedding_rows_allocation, 0, &[0; 24])
        .unwrap();
    device
        .copy_to_device(&token_ids_allocation, 0, &4_u32.to_le_bytes())
        .unwrap();

    assert!(matches!(
        kernels.gather_embedding_rows(GatherEmbeddingRows {
            embedding_rows: *embedding_rows_allocation,
            embedding_row_count: NonZeroU32::new(4).unwrap(),
            column_count: NonZeroU32::new(3).unwrap(),
            token_ids: *token_ids_allocation,
            token_count: NonZeroU32::MIN,
            gathered_rows: *gathered_rows_allocation,
        },),
        Err(CudaKernelsError::KernelNotCompleted {
            kernel: CudaKernel::GatherEmbeddingRows,
            source: CudaDriverError::ContextNotSynchronized(CudaStatus { code: 719 })
        })
    ));
}
