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
fn nvfp4_expert_tiles_of_skewed_assignments_are_all_projected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let KernelAndEmulatedOutputs {
        kernel_output_bytes,
        emulated_output_bytes,
    } = Nvfp4ExpertProjectionCase {
        assignments: ExpertAssignmentsCase {
            token_count: NonZeroU32::new(43).unwrap(),
            routing: ExpertRouting {
                expert_count: NonZeroU32::new(4).unwrap(),
                experts_per_token: NonZeroU32::MIN,
            },
            token_experts: [vec![0; 40], vec![1, 2, 3]].concat(),
        },
        input_row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(256).unwrap()).unwrap(),
        output_column_count: NonZeroU32::new(160).unwrap(),
        output_columns_per_accumulator_scale: NonZeroU32::new(160).unwrap(),
    }
    .kernel_and_emulated_outputs_of_grouped_rows(
        KernelCaseDeviceMemory {
            device: kernels.device(),
        },
        &kernels,
    )
    .unwrap();

    assert_eq!(kernel_output_bytes, emulated_output_bytes);
}
