use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;

#[test]
fn gram_rows_whose_gram_is_not_f64_aligned_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(64 * 64 * 8 + 4).unwrap();
    let gram = allocation.sub_region(4, 64 * 64 * 8).unwrap();

    assert!(matches!(
        kernels.accumulate_upper_triangle_of_column_gram(AccumulateUpperTriangleOfColumnGram {
            rows: *allocation,
            row_count: NonZeroU32::MIN,
            column_count: NonZeroU32::new(64).unwrap(),
            gram,
        }),
        Err(CudaKernelsError::AccumulateUpperTriangleOfColumnGramGramNotF64Aligned { device_pointer })
            if device_pointer == gram.device_pointer
    ));
}
