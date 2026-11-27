use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::swiglu_elements::SwigluElements;
use mist_cuda_kernels_tests::element_pair_case::ElementPairCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::rounding_error_bound::RoundingErrorBound;
use mist_reference_transformer::silu::silu;

#[test]
fn swiglu_elements_match_the_reference_within_their_rounding_bound() {
    let case = ElementPairCase {
        first: (0_u32..2500)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 125.0 - 8.0
            })
            .collect(),
        second: (0_u32..2500)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(104_729) % 2003).unwrap()) / 1000.0 - 1.0
            })
            .collect(),
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let tolerance = RoundingErrorBound {
        rounded_operation_count: 10,
    }
    .bf16_result_relative_tolerance();
    let [gate, up] = case.bf16_operands().unwrap();
    let kernel_output = case
        .kernel_output_elements(
            KernelCaseDeviceMemory { device },
            |gate, up, element_count, output| {
                kernels.swiglu_elements(SwigluElements {
                    gate: **gate,
                    up: **up,
                    element_count,
                    output: **output,
                })
            },
        )
        .unwrap();

    assert_eq!(
        kernel_output
            .iter()
            .zip(gate.iter().zip(&up))
            .enumerate()
            .filter(|(_, (kernel_value, (gate, up)))| {
                let reference_value = silu(**gate) * *up;

                (*kernel_value - reference_value).abs() > tolerance * reference_value.abs()
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
