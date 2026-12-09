use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::element_pair_case::ElementPairCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_cuda_paged_attention_kernels::sigmoid_gate_elements::SigmoidGateElements;
use mist_f64_vector_math::sigmoid::sigmoid;

#[test]
fn sigmoid_gate_elements_match_the_reference_within_their_rounding_bound() {
    let spread = |multiplier: u32, scale: f32| -> Vec<f32> {
        (0_u32..2500)
            .map(|index| {
                (f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0)
                    * scale
            })
            .collect()
    };
    let case = ElementPairCase {
        first: spread(7919, 1.0),
        second: spread(104_729, 8.0),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let tolerance = RoundingErrorBound {
        rounded_operation_count: 9,
    }
    .bf16_result_relative_tolerance();
    let [values, gates] = case.bf16_operands().unwrap();
    let kernel_output = case
        .kernel_output_elements(
            KernelCaseDeviceMemory { device },
            |values, gates, element_count, output| {
                kernels.paged_attention().sigmoid_gate_elements(
                    kernels.device(),
                    SigmoidGateElements {
                        values: **values,
                        gates: **gates,
                        element_count,
                        output: **output,
                    },
                )
            },
        )
        .unwrap();

    assert_eq!(
        kernel_output
            .iter()
            .zip(values.iter().zip(&gates))
            .enumerate()
            .filter(|(_, (kernel_value, (value, gate)))| {
                let reference_value = *value * sigmoid(**gate);

                (*kernel_value - reference_value).abs() > tolerance * reference_value.abs()
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
