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
fn nvfp4_expert_tiles_over_more_input_chunks_than_buffers_equal_their_tensor_core_emulation() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let case = Nvfp4ExpertProjectionCase {
        assignments: ExpertAssignmentsCase::cycling(
            NonZeroU32::new(50).unwrap(),
            ExpertRouting {
                expert_count: NonZeroU32::new(3).unwrap(),
                experts_per_token: NonZeroU32::new(2).unwrap(),
            },
        ),
        input_row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(768).unwrap()).unwrap(),
        output_column_count: NonZeroU32::new(128).unwrap(),
        output_columns_per_accumulator_scale: NonZeroU32::new(128).unwrap(),
    };
    let gathered = case
        .kernel_and_emulated_outputs_of_gathered_token_rows(case_device_memory, &kernels)
        .unwrap();
    let grouped = case
        .kernel_and_emulated_outputs_of_grouped_rows(case_device_memory, &kernels)
        .unwrap();

    assert_eq!(
        [gathered, grouped].map(
            |KernelAndEmulatedOutputs {
                 kernel_output_bytes,
                 emulated_output_bytes,
             }| kernel_output_bytes == emulated_output_bytes
        ),
        [true, true]
    );
}
