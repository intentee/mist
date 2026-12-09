use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::layer_norm_rows_case::LayerNormRowsCase;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_dtype_f32::f32_dtype::F32Dtype;

#[test]
fn f32_layer_norm_rows_match_the_reference_within_their_rounding_bound() {
    let column_count: u32 = 1500;
    let case = LayerNormRowsCase {
        input_rows: (0_u32..4500)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 1000.0 - 0.8
            })
            .collect(),
        input_dtype: &F32Dtype,
        weight: (0_u32..column_count)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(104_729) % 1009).unwrap()) / 1009.0 + 0.5
            })
            .collect(),
        bias: (0_u32..column_count)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(613) % 997).unwrap()) / 997.0 - 0.5
            })
            .collect(),
        epsilon: 1e-5,
        row_count: NonZeroU32::new(3).unwrap(),
        column_count: NonZeroU32::new(column_count).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let bound = RoundingErrorBound {
        rounded_operation_count: 2 * (column_count + 8),
    };
    let kernel_output_rows = case
        .kernel_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            |f32_layer_norm_rows| {
                kernels
                    .normalization()
                    .f32_layer_norm_rows(kernels.device(), f32_layer_norm_rows)
            },
        )
        .unwrap();
    let reference_output_rows = case.reference_output_rows().unwrap();
    let output_magnitudes = case.output_magnitudes().unwrap();

    assert_eq!(
        kernel_output_rows
            .iter()
            .zip(&reference_output_rows)
            .zip(&output_magnitudes)
            .enumerate()
            .filter(|(_, ((device_value, reference_value), magnitude))| {
                (*device_value - *reference_value).abs()
                    > bound.f32_result_of_f64_evaluations_absolute_tolerance(
                        **reference_value,
                        **magnitude,
                    )
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
