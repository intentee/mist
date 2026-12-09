use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_quantization_calibration_kernels::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels::QuantizationCalibrationKernels;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;

#[test]
fn column_gram_whose_columns_are_not_whole_tiles_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = QuantizationCalibrationKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(4).unwrap();

    assert!(matches!(
        kernels.accumulate_upper_triangle_of_column_gram(&device, AccumulateUpperTriangleOfColumnGram {
            rows: *allocation,
            row_count: NonZeroU32::MIN,
            column_count: NonZeroU32::new(96).unwrap(),
            gram: *allocation,
        }),
        Err(
            QuantizationCalibrationKernelsError::AccumulateUpperTriangleOfColumnGramColumnsNotWholeTiles {
                column_count: 96,
                tile_columns: 64,
            }
        )
    ));
}
