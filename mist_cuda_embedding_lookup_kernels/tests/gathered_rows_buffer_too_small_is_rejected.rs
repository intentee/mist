use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_buffer_argument::EmbeddingLookupBufferArgument;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels::EmbeddingLookupKernels;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use mist_cuda_embedding_lookup_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

#[test]
fn gathered_rows_buffer_too_small_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = EmbeddingLookupKernels::load(&device).unwrap();
    let embedding_rows_allocation = device.allocate_memory(24).unwrap();
    let token_ids_allocation = device.allocate_memory(12).unwrap();
    let gathered_rows_allocation = device.allocate_memory(17).unwrap();

    assert!(matches!(
        kernels.gather_embedding_rows(
            &device,
            GatherEmbeddingRows {
                embedding_rows: *embedding_rows_allocation,
                embedding_row_count: NonZeroU32::new(4).unwrap(),
                column_count: NonZeroU32::new(3).unwrap(),
                token_ids: *token_ids_allocation,
                token_count: NonZeroU32::new(3).unwrap(),
                gathered_rows: *gathered_rows_allocation,
            },
        ),
        Err(EmbeddingLookupKernelsError::BufferArgumentRejected(
            KernelBufferArgumentCheckError::BufferTooSmall {
                argument: EmbeddingLookupBufferArgument::GatherEmbeddingRowsGatheredRows,
                required_byte_count: 18,
                allocation_byte_count: 17
            }
        ))
    ));
}
