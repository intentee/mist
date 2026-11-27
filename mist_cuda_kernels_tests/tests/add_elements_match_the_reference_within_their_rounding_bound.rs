use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::add_elements::AddElements;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::element_pair_case::ElementPairCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::rounding_error_bound::RoundingErrorBound;

#[test]
fn add_elements_match_the_reference_within_their_rounding_bound() {
    let case = ElementPairCase {
        first: (0_u32..2500)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 100.0 - 10.0
            })
            .collect(),
        second: (0_u32..2500)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(104_729) % 2003).unwrap()) / 2000.0 - 0.5
            })
            .collect(),
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let tolerance = RoundingErrorBound {
        rounded_operation_count: 1,
    }
    .bf16_result_relative_tolerance();
    let [first, second] = case.bf16_operands().unwrap();
    let kernel_output = case
        .kernel_output_elements(
            KernelCaseDeviceMemory { device },
            |left, right, element_count, output| {
                kernels.add_elements(AddElements {
                    left: **left,
                    right: **right,
                    element_count,
                    output: **output,
                })
            },
        )
        .unwrap();

    assert_eq!(
        kernel_output
            .iter()
            .zip(first.iter().zip(&second))
            .enumerate()
            .filter(|(_, (kernel_value, (left, right)))| {
                let reference_value = *left + *right;

                (*kernel_value - reference_value).abs() > tolerance * reference_value.abs()
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
