use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_normalization_kernels::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use mist_cuda_normalization_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_normalization_kernels::normalization_kernels::NormalizationKernels;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;
use mist_cuda_normalization_kernels::normalized_rows_quantization::NormalizedRowsQuantization;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn add_rms_norm_and_quantize_nvfp4_rows_whose_row_bytes_are_of_other_columns_are_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = NormalizationKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(128).unwrap();
    let norm_column_count = NonZeroU32::new(32).unwrap();
    let row_bytes_column_count = NonZeroU32::new(16).unwrap();

    assert!(matches!(
        kernels.add_rms_norm_and_quantize_rows(&device, AddRmsNormAndQuantizeRows {
            norm: AddRmsNormRows {
                residual_rows: *allocation,
                branch_rows: *allocation,
                sum_rows: *allocation,
                scale: *allocation,
                epsilon: 1e-6,
                token_count: NonZeroU32::MIN,
                column_count: norm_column_count,
                normalized_rows: *allocation,
            },
            quantization: NormalizedRowsQuantization::Nvfp4 {
                input_global_scale: *allocation,
                quantized_rows: Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: *allocation,
                    block_scale_rows: *allocation,
                },
                row_bytes: Nvfp4RowBytes::of_input_columns(row_bytes_column_count).unwrap(),
            },
        }),
        Err(NormalizationKernelsError::AddRmsNormAndQuantizeNvfp4RowBytesNotOfNormColumns {
            norm_column_count: actual_norm_column_count,
            row_bytes_column_count: actual_row_bytes_column_count,
        }) if actual_norm_column_count == norm_column_count
            && actual_row_bytes_column_count == row_bytes_column_count
    ));
}
