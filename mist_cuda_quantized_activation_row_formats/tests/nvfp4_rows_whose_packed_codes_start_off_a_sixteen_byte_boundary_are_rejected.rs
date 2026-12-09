use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_quantized_rows_layout::Nvfp4QuantizedRowsLayout;
use mist_cuda_quantized_activation_row_formats::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn nvfp4_rows_whose_packed_codes_start_off_a_sixteen_byte_boundary_are_rejected() {
    let region = |device_pointer| CudaDeviceRegion {
        device_pointer,
        byte_count: 1_024,
    };

    assert!(matches!(
        Nvfp4QuantizedRowsLayout {
            row_count: NonZeroU32::MIN,
            row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(32).unwrap()).unwrap(),
            quantized_rows: Nvfp4ActivationRowsAndBlockScales {
                packed_code_rows: region(8_200),
                block_scale_rows: region(12_288),
            },
        }
        .validate(["packed codes", "block scales"]),
        Err(
            QuantizedActivationRowFormatsError::Nvfp4ArgumentNotOnSixteenByteBoundaries {
                argument: "packed codes"
            }
        )
    ));
}
