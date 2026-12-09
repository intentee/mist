use std::num::NonZeroU32;

use mist_cuda_activation_quantization_kernels::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::add_rms_norm_rows_case::AddRmsNormRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_normalization_kernels::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use mist_cuda_normalization_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_normalization_kernels::normalized_rows_quantization::NormalizedRowsQuantization;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;

#[test]
fn fp8_e4m3_rows_quantized_while_normalizing_equal_rows_quantized_after_normalizing() {
    let row_count = NonZeroU32::new(5).unwrap();
    let column_count = NonZeroU32::new(1040).unwrap();
    let case = AddRmsNormRowsCase::seeded(row_count, column_count).unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let downloaded = |region: CudaDeviceRegion| {
        case_device_memory
            .downloaded_bytes(&CudaDeviceAllocation { region })
            .unwrap()
    };
    let quantized_rows = || Fp8E4m3ActivationRowsAndRowScales {
        code_rows: *case_device_memory.allocated(5 * 1040).unwrap(),
        row_scales: *case_device_memory.allocated(5 * size_of::<f32>()).unwrap(),
    };
    let outputs_of = |AddRmsNormRows {
                          sum_rows,
                          normalized_rows,
                          ..
                      }: AddRmsNormRows,
                      Fp8E4m3ActivationRowsAndRowScales {
                          code_rows,
                          row_scales,
                      }: Fp8E4m3ActivationRowsAndRowScales| {
        [sum_rows, normalized_rows, code_rows, row_scales].map(downloaded)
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
            .quantize_fp8_e4m3_token_rows(
                kernels.device(),
                QuantizeFp8E4m3TokenRows {
                    input_rows: norm.normalized_rows,
                    token_count: row_count,
                    column_count,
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
                    quantization: NormalizedRowsQuantization::Fp8E4m3(quantized_rows),
                },
            )
            .unwrap();

        outputs_of(norm, quantized_rows)
    };

    assert_eq!(together, separately);
}
