use std::num::NonZeroU32;

use mist_cuda_activation_quantization_kernels::activation_quantization_kernels::ActivationQuantizationKernels;
use mist_cuda_activation_quantization_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_swiglu_kernels::swiglu_and_quantize_nvfp4_rows::SwigluAndQuantizeNvfp4Rows;
use mist_cuda_swiglu_kernels::swiglu_kernels::SwigluKernels;
use mist_cuda_swiglu_kernels::swiglu_rows::SwigluRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn nvfp4_rows_quantized_while_applying_swiglu_equal_rows_quantized_after_swiglu() {
    let [row_count, column_count]: [u32; 2] = [5, 2_064];
    let gate_and_up_rows: Vec<f32> = (0..row_count * 2 * column_count)
        .map(|index| {
            if index / (2 * column_count) == 3 {
                0.0
            } else if index % (2 * column_count) < column_count {
                f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 125.0 - 8.0
            } else {
                f32::from(u16::try_from(index.wrapping_mul(104_729) % 2003).unwrap()) / 1000.0 - 1.0
            }
        })
        .collect();
    let device = CudaDevice::open(0).unwrap();
    let swiglu = SwigluKernels::load(&device).unwrap();
    let activation_quantization = ActivationQuantizationKernels::load(&device).unwrap();
    let case_device_memory = KernelCaseDeviceMemory { device: &device };
    let rows = case_device_memory
        .uploaded(&Bf16Dtype.encode_from_f32(&gate_and_up_rows))
        .unwrap();
    let Nvfp4InputGlobalScale {
        global_scale,
        reciprocal_global_scale,
    } = Nvfp4InputGlobalScale::of_global_scale(131.0);
    let input_global_scale = *case_device_memory
        .uploaded(&F32Dtype.encode_from_f32(&[global_scale, reciprocal_global_scale]))
        .unwrap();
    let element_count = usize::try_from(row_count * column_count).unwrap();
    let row_bytes =
        Nvfp4RowBytes::of_input_columns(NonZeroU32::new(column_count).unwrap()).unwrap();
    let rows_of = |row_byte_count: NonZeroU32| {
        *case_device_memory
            .allocated(usize::try_from(row_count * row_byte_count.get()).unwrap())
            .unwrap()
    };
    let quantized_rows = || Nvfp4ActivationRowsAndBlockScales {
        packed_code_rows: rows_of(row_bytes.packed_byte_count()),
        block_scale_rows: rows_of(row_bytes.block_scale_byte_count()),
    };
    let gate_and_up_columns = |first_column: u32| TokenRowColumns {
        rows: *rows,
        row_column_count: NonZeroU32::new(2 * column_count).unwrap(),
        first_column,
    };
    let downloaded = |Nvfp4ActivationRowsAndBlockScales {
                          packed_code_rows,
                          block_scale_rows,
                      }: Nvfp4ActivationRowsAndBlockScales| {
        [packed_code_rows, block_scale_rows].map(|region: CudaDeviceRegion| {
            case_device_memory
                .downloaded_bytes(&CudaDeviceAllocation { region })
                .unwrap()
        })
    };

    let separately = {
        let swiglu_rows = case_device_memory.allocated(element_count * 2).unwrap();
        let quantized_rows = quantized_rows();

        swiglu
            .swiglu_rows(
                &device,
                SwigluRows {
                    gate: gate_and_up_columns(0),
                    up: gate_and_up_columns(column_count),
                    token_count: NonZeroU32::new(row_count).unwrap(),
                    column_count: NonZeroU32::new(column_count).unwrap(),
                    output_rows: *swiglu_rows,
                },
            )
            .unwrap();
        activation_quantization
            .quantize_nvfp4_token_rows(
                &device,
                QuantizeNvfp4TokenRows {
                    input_rows: *swiglu_rows,
                    token_count: NonZeroU32::new(row_count).unwrap(),
                    row_bytes,
                    input_global_scale,
                    quantized_rows,
                },
            )
            .unwrap();

        downloaded(quantized_rows)
    };
    let together = {
        let quantized_rows = quantized_rows();

        swiglu
            .swiglu_and_quantize_nvfp4_rows(
                &device,
                SwigluAndQuantizeNvfp4Rows {
                    gate: gate_and_up_columns(0),
                    up: gate_and_up_columns(column_count),
                    token_count: NonZeroU32::new(row_count).unwrap(),
                    row_bytes,
                    input_global_scale,
                    quantized_rows,
                },
            )
            .unwrap();

        downloaded(quantized_rows)
    };

    assert_eq!(together, separately);
}
