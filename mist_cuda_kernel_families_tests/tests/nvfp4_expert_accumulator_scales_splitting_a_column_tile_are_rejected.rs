use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::nvfp4_expert_projection_case::Nvfp4ExpertProjectionCase;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn nvfp4_expert_accumulator_scales_splitting_a_column_tile_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    assert!(matches!(
        Nvfp4ExpertProjectionCase {
            assignments: ExpertAssignmentsCase::cycling(
                NonZeroU32::new(4).unwrap(),
                ExpertRouting {
                    expert_count: NonZeroU32::new(2).unwrap(),
                    experts_per_token: NonZeroU32::MIN,
                },
            ),
            input_row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(256).unwrap())
                .unwrap(),
            output_column_count: NonZeroU32::new(48).unwrap(),
            output_columns_per_accumulator_scale: NonZeroU32::new(24).unwrap(),
        }
        .kernel_and_emulated_outputs_of_grouped_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
        ),
        Err(KernelFamiliesTestsError::RoutedExpertsKernelNotRun(
            RoutedExpertsKernelsError::Nvfp4ExpertAccumulatorScaleColumnsNotWholeColumnTiles {
                output_columns_per_accumulator_scale: 24,
                output_column_count: 48,
                tile_column_count: 16,
            }
        ))
    ));
}
