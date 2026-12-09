use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::convolution_case::ConvolutionCase;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;

#[test]
fn channel_convolutions_spanning_several_token_chunks_match_the_reference_within_their_rounding_bound()
 {
    let spread = |count: u32, multiplier: u32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0
            })
            .collect()
    };
    let kernel_size: u32 = 4;
    let case = ConvolutionCase {
        inputs: spread(21_120, 7919),
        channel_kernels: spread(384, 104_729),
        sequences: vec![
            DeltaRuleCaseSequence {
                first_position: 0,
                token_start: 0,
                token_count: 150,
                sequence_slot: 1,
            },
            DeltaRuleCaseSequence {
                first_position: 0,
                token_start: 150,
                token_count: 70,
                sequence_slot: 0,
            },
        ],
        token_count: NonZeroU32::new(220).unwrap(),
        sequence_slot_count: NonZeroU32::new(2).unwrap(),
        channel_count: NonZeroU32::new(96).unwrap(),
        kernel_size: NonZeroU32::new(kernel_size).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let states = case.zeroed_states(case_device_memory).unwrap();
    let kernel_outputs = case
        .kernel_outputs(case_device_memory, &kernels, &states)
        .unwrap();
    let [reference_outputs, magnitudes] = case.reference_outputs_and_magnitudes().unwrap();
    let bound = RoundingErrorBound {
        rounded_operation_count: kernel_size + 10,
    };

    assert_eq!(
        kernel_outputs
            .iter()
            .zip(reference_outputs.iter().zip(&magnitudes))
            .enumerate()
            .filter(|(_, (kernel_value, (reference_value, magnitude)))| {
                (*kernel_value - *reference_value).abs()
                    > bound.bf16_dot_product_absolute_tolerance(**reference_value, **magnitude)
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
