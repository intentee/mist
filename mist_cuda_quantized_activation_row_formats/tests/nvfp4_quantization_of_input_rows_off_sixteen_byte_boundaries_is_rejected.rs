use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_row_quantization::Nvfp4RowQuantization;
use mist_cuda_quantized_activation_row_formats::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn nvfp4_quantization_of_input_rows_off_sixteen_byte_boundaries_is_rejected() {
    let region = |device_pointer| CudaDeviceRegion {
        device_pointer,
        byte_count: 1_024,
    };

    assert!(matches!(
        Nvfp4RowQuantization {
            input_rows: region(4_104),
            row_count: NonZeroU32::MIN,
            row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(32).unwrap()).unwrap(),
            quantized_rows: Nvfp4ActivationRowsAndBlockScales {
                packed_code_rows: region(8_192),
                block_scale_rows: region(12_288),
            },
        }
        .validate(["input rows", "packed codes", "block scales"]),
        Err(
            QuantizedActivationRowFormatsError::Nvfp4ArgumentNotOnSixteenByteBoundaries {
                argument: "input rows"
            }
        )
    ));
}
