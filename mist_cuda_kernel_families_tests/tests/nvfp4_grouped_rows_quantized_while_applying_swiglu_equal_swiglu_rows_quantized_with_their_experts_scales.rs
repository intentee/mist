use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernel_families_tests::kernel_and_emulated_outputs::KernelAndEmulatedOutputs;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::swiglu_grouped_rows_quantization_case::SwigluGroupedRowsQuantizationCase;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn nvfp4_grouped_rows_quantized_while_applying_swiglu_equal_swiglu_rows_quantized_with_their_experts_scales()
 {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let KernelAndEmulatedOutputs {
        kernel_output_bytes,
        emulated_output_bytes,
    } = SwigluGroupedRowsQuantizationCase {
        assignments: ExpertAssignmentsCase::cycling(
            NonZeroU32::new(13).unwrap(),
            ExpertRouting {
                expert_count: NonZeroU32::new(3).unwrap(),
                experts_per_token: NonZeroU32::new(2).unwrap(),
            },
        ),
        row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(256).unwrap()).unwrap(),
        expert_input_global_scales: [131.0, 138.0, 145.0]
            .into_iter()
            .map(Nvfp4InputGlobalScale::of_global_scale)
            .collect(),
    }
    .fused_and_unfused_quantized_rows(
        KernelCaseDeviceMemory {
            device: kernels.device(),
        },
        &kernels,
    )
    .unwrap();

    assert_eq!(kernel_output_bytes, emulated_output_bytes);
}
