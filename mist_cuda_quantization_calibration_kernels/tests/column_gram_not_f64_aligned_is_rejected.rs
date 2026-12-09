use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_quantization_calibration_kernels::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels::QuantizationCalibrationKernels;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;

#[test]
fn column_gram_not_f64_aligned_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = QuantizationCalibrationKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(64 * 64 * 8 + 4).unwrap();
    let gram = allocation.sub_region(4, 64 * 64 * 8).unwrap();

    assert!(matches!(
        kernels.accumulate_upper_triangle_of_column_gram(&device, AccumulateUpperTriangleOfColumnGram {
            rows: *allocation,
            row_count: NonZeroU32::MIN,
            column_count: NonZeroU32::new(64).unwrap(),
            gram,
        }),
        Err(QuantizationCalibrationKernelsError::AccumulateUpperTriangleOfColumnGramGramNotF64Aligned { device_pointer })
            if device_pointer == gram.device_pointer
    ));
}
