use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;

#[test]
fn gathered_rows_buffer_too_small_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let embedding_rows_allocation = device.allocate_memory(24).unwrap();
    let token_ids_allocation = device.allocate_memory(12).unwrap();
    let gathered_rows_allocation = device.allocate_memory(17).unwrap();

    assert!(matches!(
        kernels.gather_embedding_rows(GatherEmbeddingRows {
            embedding_rows: *embedding_rows_allocation,
            embedding_row_count: NonZeroU32::new(4).unwrap(),
            column_count: NonZeroU32::new(3).unwrap(),
            token_ids: *token_ids_allocation,
            token_count: NonZeroU32::new(3).unwrap(),
            gathered_rows: *gathered_rows_allocation,
        },),
        Err(CudaKernelsError::BufferArgumentRejected(
            KernelBufferArgumentCheckError::BufferTooSmall {
                argument: KernelBufferArgument::GatherEmbeddingRowsGatheredRows,
                required_byte_count: 18,
                allocation_byte_count: 17
            }
        ))
    ));
}
