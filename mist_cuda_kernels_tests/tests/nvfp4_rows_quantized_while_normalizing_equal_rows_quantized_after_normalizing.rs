use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use mist_cuda_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::normalized_rows_quantization::NormalizedRowsQuantization;
use mist_cuda_kernels::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use mist_cuda_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_cuda_kernels_tests::add_rms_norm_rows_case::AddRmsNormRowsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_token_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;

#[test]
fn nvfp4_rows_quantized_while_normalizing_equal_rows_quantized_after_normalizing() {
    let row_count = NonZeroU32::new(5).unwrap();
    let column_count = NonZeroU32::new(1024).unwrap();
    let case = AddRmsNormRowsCase::seeded(row_count, column_count).unwrap();
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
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
    let quantized_rows = || Nvfp4QuantizedRows {
        packed_code_rows: *case_device_memory.allocated(5 * 1024 / 2).unwrap(),
        block_scale_rows: *case_device_memory.allocated(5 * 1024 / 16).unwrap(),
    };
    let outputs_of = |AddRmsNormRows {
                          sum_rows,
                          normalized_rows,
                          ..
                      }: AddRmsNormRows,
                      Nvfp4QuantizedRows {
                          packed_code_rows,
                          block_scale_rows,
                      }: Nvfp4QuantizedRows| {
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

        kernels.add_rms_norm_rows(norm).unwrap();
        kernels
            .quantize_nvfp4_token_rows(QuantizeNvfp4TokenRows {
                input_rows: norm.normalized_rows,
                row_count,
                column_count,
                input_global_scale,
                quantized_rows,
            })
            .unwrap();

        outputs_of(norm, quantized_rows)
    };
    let together = {
        let norm = case.uploaded_launch(case_device_memory).unwrap();
        let quantized_rows = quantized_rows();

        kernels
            .add_rms_norm_and_quantize_rows(AddRmsNormAndQuantizeRows {
                norm,
                quantization: NormalizedRowsQuantization::Nvfp4 {
                    input_global_scale,
                    quantized_rows,
                },
            })
            .unwrap();

        outputs_of(norm, quantized_rows)
    };

    assert_eq!(together, separately);
}
