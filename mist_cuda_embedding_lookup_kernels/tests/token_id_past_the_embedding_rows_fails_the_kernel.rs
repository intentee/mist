use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernel::EmbeddingLookupKernel;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels::EmbeddingLookupKernels;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use mist_cuda_embedding_lookup_kernels::gather_embedding_rows::GatherEmbeddingRows;

#[test]
fn token_id_past_the_embedding_rows_fails_the_kernel() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = EmbeddingLookupKernels::load(&device).unwrap();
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
        kernels.gather_embedding_rows(
            &device,
            GatherEmbeddingRows {
                embedding_rows: *embedding_rows_allocation,
                embedding_row_count: NonZeroU32::new(4).unwrap(),
                column_count: NonZeroU32::new(3).unwrap(),
                token_ids: *token_ids_allocation,
                token_count: NonZeroU32::MIN,
                gathered_rows: *gathered_rows_allocation,
            },
        ),
        Err(EmbeddingLookupKernelsError::KernelNotRun(
            LoadedCudaKernelFamilyError::KernelNotCompleted {
                kernel: EmbeddingLookupKernel::GatherEmbeddingRows,
                source: CudaDriverError::ContextNotSynchronized(CudaStatus { code: 719 })
            }
        ))
    ));
}
