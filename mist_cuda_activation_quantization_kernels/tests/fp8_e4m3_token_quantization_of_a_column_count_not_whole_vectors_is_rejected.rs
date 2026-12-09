use std::num::NonZeroU32;

use mist_cuda_activation_quantization_kernels::activation_quantization_kernels::ActivationQuantizationKernels;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use mist_cuda_activation_quantization_kernels::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;

#[test]
fn fp8_e4m3_token_quantization_of_a_column_count_not_whole_vectors_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = ActivationQuantizationKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(64).unwrap();

    assert!(matches!(
        kernels.quantize_fp8_e4m3_token_rows(&device,
                QuantizeFp8E4m3TokenRows {
                    input_rows: *allocation,
                    token_count: NonZeroU32::MIN,
                    column_count: NonZeroU32::new(12).unwrap(),
                    quantized_rows: Fp8E4m3ActivationRowsAndRowScales {
                        code_rows: *allocation,
                        row_scales: *allocation,
                    },
                }
            ),
        Err(
            ActivationQuantizationKernelsError::QuantizeFp8E4m3TokenRowsColumnCountNotWholeVectors {
                column_count: 12,
                columns_per_vector: 8,
            }
        )
    ));
}
