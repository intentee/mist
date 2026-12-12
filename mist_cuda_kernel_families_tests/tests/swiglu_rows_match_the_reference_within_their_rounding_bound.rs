use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_cuda_swiglu_kernels::swiglu_rows::SwigluRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_f64_transformer::silu::silu;

#[test]
fn swiglu_rows_match_the_reference_within_their_rounding_bound() {
    let row_count: u32 = 5;
    let column_count: u32 = 8_200;
    let gate_and_up_rows: Vec<f32> = (0..row_count * 2 * column_count)
        .map(|index| {
            if index % (2 * column_count) < column_count {
                f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 125.0 - 8.0
            } else {
                f32::from(u16::try_from(index.wrapping_mul(104_729) % 2003).unwrap()) / 1000.0 - 1.0
            }
        })
        .collect();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let rows = case_device_memory
        .uploaded(&Bf16Dtype.encode_from_f32(&gate_and_up_rows))
        .unwrap();
    let output_rows = case_device_memory
        .allocated(usize::try_from(row_count * column_count * 2).unwrap())
        .unwrap();
    let gate_and_up_columns = |first_column: u32| TokenRowColumns {
        rows: *rows,
        row_column_count: NonZeroU32::new(2 * column_count).unwrap(),
        first_column,
    };

    kernels
        .swiglu()
        .swiglu_rows(
            kernels.device(),
            SwigluRows {
                gate: gate_and_up_columns(0),
                up: gate_and_up_columns(column_count),
                token_count: NonZeroU32::new(row_count).unwrap(),
                column_count: NonZeroU32::new(column_count).unwrap(),
                output_rows: *output_rows,
            },
        )
        .unwrap();

    let kernel_output = case_device_memory
        .downloaded(&output_rows, &Bf16Dtype)
        .unwrap();
    let operands = Bf16Rounding::rounded_values(&gate_and_up_rows).unwrap();
    let reference_output: Vec<f64> = operands
        .chunks_exact(usize::try_from(2 * column_count).unwrap())
        .flat_map(|row| {
            let (gate, up) = row
                .split_at_checked(usize::try_from(column_count).unwrap())
                .unwrap();

            gate.iter()
                .zip(up)
                .map(|(&gate, &up)| silu(gate) * up)
                .collect::<Vec<f64>>()
        })
        .collect();
    let tolerance = RoundingErrorBound {
        rounded_operation_count: 10,
    }
    .bf16_result_relative_tolerance();

    assert_eq!(
        kernel_output
            .iter()
            .zip(&reference_output)
            .enumerate()
            .filter(|(_, (kernel_value, reference_value))| {
                (*kernel_value - *reference_value).abs() > tolerance * reference_value.abs()
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
