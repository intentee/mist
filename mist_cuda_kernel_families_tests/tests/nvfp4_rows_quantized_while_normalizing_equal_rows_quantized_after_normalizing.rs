use std::num::NonZeroU32;

use mist_cuda_activation_quantization_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::add_rms_norm_rows_case::AddRmsNormRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_normalization_kernels::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use mist_cuda_normalization_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_normalization_kernels::normalized_rows_quantization::NormalizedRowsQuantization;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn nvfp4_rows_quantized_while_normalizing_equal_rows_quantized_after_normalizing() {
    let row_count = NonZeroU32::new(5).unwrap();
    let column_count = NonZeroU32::new(1040).unwrap();
    let case = AddRmsNormRowsCase::seeded(row_count, column_count).unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let Nvfp4InputGlobalScale {
        global_scale,
        reciprocal_global_scale,
    } = Nvfp4InputGlobalScale::of_global_scale(131.0);
    let input_global_scale = *case_device_memory
        .uploaded(&F32Dtype.encode_from_f32(&[global_scale, reciprocal_global_scale]))
        .unwrap();
    let downloaded = |region: CudaDeviceRegion| {
        case_device_memory
            .downloaded_bytes(&CudaDeviceAllocation { region })
            .unwrap()
    };
    let row_bytes = Nvfp4RowBytes::of_input_columns(column_count).unwrap();
    let rows_of = |row_byte_count: NonZeroU32| {
        *case_device_memory
            .allocated(usize::try_from(row_count.get() * row_byte_count.get()).unwrap())
            .unwrap()
    };
    let quantized_rows = || Nvfp4ActivationRowsAndBlockScales {
        packed_code_rows: rows_of(row_bytes.packed_byte_count()),
        block_scale_rows: rows_of(row_bytes.block_scale_byte_count()),
    };
    let outputs_of = |AddRmsNormRows {
                          sum_rows,
                          normalized_rows,
                          ..
                      }: AddRmsNormRows,
                      Nvfp4ActivationRowsAndBlockScales {
                          packed_code_rows,
                          block_scale_rows,
                      }: Nvfp4ActivationRowsAndBlockScales| {
        [
            sum_rows,
            normalized_rows,
            packed_code_rows,
            block_scale_rows,
        ]
        .map(downloaded)
    };

    let separately = {
        let norm = case.uploaded_launch(case_device_memory).unwrap();
        let quantized_rows = quantized_rows();

        kernels
            .normalization()
            .add_rms_norm_rows(kernels.device(), norm)
            .unwrap();
        kernels
            .activation_quantization()
            .quantize_nvfp4_token_rows(
                kernels.device(),
                QuantizeNvfp4TokenRows {
                    input_rows: norm.normalized_rows,
                    token_count: row_count,
                    row_bytes,
                    input_global_scale,
                    quantized_rows,
                },
            )
            .unwrap();

        outputs_of(norm, quantized_rows)
    };
    let together = {
        let norm = case.uploaded_launch(case_device_memory).unwrap();
        let quantized_rows = quantized_rows();

        kernels
            .normalization()
            .add_rms_norm_and_quantize_rows(
                kernels.device(),
                AddRmsNormAndQuantizeRows {
                    norm,
                    quantization: NormalizedRowsQuantization::Nvfp4 {
                        input_global_scale,
                        quantized_rows,
                        row_bytes,
                    },
                },
            )
            .unwrap();

        outputs_of(norm, quantized_rows)
    };

    assert_eq!(together, separately);
}
