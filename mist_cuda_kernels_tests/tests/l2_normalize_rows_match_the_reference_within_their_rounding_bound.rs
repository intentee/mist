use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::l2_normalize_rows::L2NormalizeRows;
use mist_cuda_kernels_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::rounding_error_bound::RoundingErrorBound;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_reference_transformer::l2_normalize::l2_normalize;

#[test]
fn l2_normalize_rows_match_the_reference_within_their_rounding_bound() {
    let column_count: u32 = 128;
    let scale = 0.088_388_347_648_318_44;
    let epsilon = 1e-6;
    let rows: Vec<f32> = (0_u32..384)
        .map(|index| {
            f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 1000.0 - 1.0
        })
        .collect();
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let input_bytes = Bf16Dtype.encode_from_f32(&rows);
    let input_rows = case_device_memory.uploaded(&input_bytes).unwrap();
    let output_rows = case_device_memory.allocated(input_bytes.len()).unwrap();

    kernels
        .l2_normalize_rows(L2NormalizeRows {
            input_rows: &input_rows,
            row_count: NonZeroU32::new(3).unwrap(),
            column_count: NonZeroU32::new(column_count).unwrap(),
            epsilon,
            scale,
            output_rows: &output_rows,
        })
        .unwrap();

    let kernel_output = case_device_memory
        .downloaded(&output_rows, &Bf16Dtype)
        .unwrap();
    let reference_output: Vec<f64> = Bf16Rounding::rounded_values(&rows)
        .unwrap()
        .as_chunks::<128>()
        .0
        .iter()
        .flat_map(|row| {
            l2_normalize(row, epsilon)
                .into_iter()
                .map(|value| value * scale)
                .collect::<Vec<f64>>()
        })
        .collect();
    let tolerance = RoundingErrorBound {
        rounded_operation_count: column_count + 6,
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
