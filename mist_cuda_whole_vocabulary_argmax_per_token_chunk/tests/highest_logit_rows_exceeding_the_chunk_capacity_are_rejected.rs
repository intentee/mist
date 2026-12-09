use std::num::NonZeroU32;

use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::logit_projection_weight_dtype::LogitProjectionWeightDtype;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_whole_vocabulary_argmax_per_token_chunk::whole_vocabulary_argmax_per_token_chunk::WholeVocabularyArgmaxPerTokenChunk;
use mist_cuda_whole_vocabulary_argmax_per_token_chunk::whole_vocabulary_argmax_per_token_chunk_error::WholeVocabularyArgmaxPerTokenChunkError;

#[test]
fn highest_logit_rows_exceeding_the_chunk_capacity_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let logit_chunks = WholeVocabularyArgmaxPerTokenChunk::new(
        LinearRows {
            input_rows: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 96,
            },
            weight: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 80,
            },
            row_count: NonZeroU32::new(2).unwrap(),
            input_column_count: NonZeroU32::new(8).unwrap(),
            output_column_count: NonZeroU32::new(5).unwrap(),
            output_rows: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 40,
            },
        },
        LogitProjectionWeightDtype::Bf16,
        CudaDeviceRegion {
            device_pointer: 0,
            byte_count: 4,
        },
        CudaDeviceRegion {
            device_pointer: 0,
            byte_count: HighestVocabularyLogitRow::row_byte_count().saturating_mul(2),
        },
    )
    .unwrap();

    assert!(matches!(
        logit_chunks.find_highest_vocabulary_logits(&kernels, 1, NonZeroU32::new(2).unwrap()),
        Err(WholeVocabularyArgmaxPerTokenChunkError::HighestLogitRowsExceedChunkCapacity { .. })
    ));
}
