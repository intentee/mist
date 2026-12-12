use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernel_families_tests::kernel_and_emulated_outputs::KernelAndEmulatedOutputs;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::nvfp4_expert_projection_case::Nvfp4ExpertProjectionCase;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn nvfp4_expert_tiles_of_grouped_rows_project_with_their_experts_input_global_scales_and_weights() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let KernelAndEmulatedOutputs {
        kernel_output_bytes,
        emulated_output_bytes,
    } = Nvfp4ExpertProjectionCase {
        assignments: ExpertAssignmentsCase::cycling(
            NonZeroU32::new(13).unwrap(),
            ExpertRouting {
                expert_count: NonZeroU32::new(3).unwrap(),
                experts_per_token: NonZeroU32::new(2).unwrap(),
            },
        ),
        input_row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(256).unwrap()).unwrap(),
        output_column_count: NonZeroU32::new(256).unwrap(),
        output_columns_per_accumulator_scale: NonZeroU32::new(128).unwrap(),
    }
    .kernel_and_emulated_outputs_of_grouped_rows(
        KernelCaseDeviceMemory {
            device: kernels.device(),
        },
        &kernels,
    )
    .unwrap();

    assert_eq!(kernel_output_bytes, emulated_output_bytes);

    let persistent = Nvfp4ExpertProjectionCase {
        assignments: ExpertAssignmentsCase::cycling(
            NonZeroU32::new(64).unwrap(),
            ExpertRouting {
                expert_count: NonZeroU32::new(64).unwrap(),
                experts_per_token: NonZeroU32::new(1).unwrap(),
            },
        ),
        input_row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(512).unwrap()).unwrap(),
        output_column_count: NonZeroU32::new(1024).unwrap(),
        output_columns_per_accumulator_scale: NonZeroU32::new(512).unwrap(),
    }
    .kernel_and_emulated_outputs_of_grouped_rows(
        KernelCaseDeviceMemory {
            device: kernels.device(),
        },
        &kernels,
    )
    .unwrap();

    assert_eq!(
        persistent.kernel_output_bytes,
        persistent.emulated_output_bytes
    );
}
