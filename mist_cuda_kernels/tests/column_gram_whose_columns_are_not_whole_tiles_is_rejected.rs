use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;

#[test]
fn column_gram_whose_columns_are_not_whole_tiles_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(4).unwrap();

    assert!(matches!(
        kernels.accumulate_upper_triangle_of_column_gram(AccumulateUpperTriangleOfColumnGram {
            rows: *allocation,
            row_count: NonZeroU32::MIN,
            column_count: NonZeroU32::new(96).unwrap(),
            gram: *allocation,
        }),
        Err(
            CudaKernelsError::AccumulateUpperTriangleOfColumnGramColumnsNotWholeTiles {
                column_count: 96,
                tile_columns: 64,
            }
        )
    ));
}
