use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::convolution_case::ConvolutionCase;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn channel_convolutions_of_a_kernel_shorter_than_its_maximum_are_identical_when_a_sequence_is_split_across_launches()
 {
    let inputs: Vec<f32> = (0_u32..480)
        .map(|index| {
            f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 1000.0 - 1.0
        })
        .collect();
    let channel_kernels: Vec<f32> = (0_u32..192)
        .map(|index| {
            f32::from(u16::try_from(index.wrapping_mul(104_729) % 2001).unwrap()) / 1000.0 - 1.0
        })
        .collect();
    let case_of = |first_token: usize, token_count: u32| ConvolutionCase {
        inputs: inputs
            .get(first_token * 96..(first_token + usize::try_from(token_count).unwrap()) * 96)
            .unwrap()
            .to_vec(),
        channel_kernels: channel_kernels.clone(),
        sequences: vec![DeltaRuleCaseSequence {
            first_position: 0,
            token_start: 0,
            token_count,
            sequence_slot: 0,
        }],
        token_count: NonZeroU32::new(token_count).unwrap(),
        sequence_slot_count: NonZeroU32::MIN,
        channel_count: NonZeroU32::new(96).unwrap(),
        kernel_size: NonZeroU32::new(2).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let whole_case = case_of(0, 5);
    let whole_states = whole_case.zeroed_states(case_device_memory).unwrap();
    let whole = whole_case
        .kernel_outputs(case_device_memory, &kernels, &whole_states)
        .unwrap();
    let split_states = whole_case.zeroed_states(case_device_memory).unwrap();
    let split = [case_of(0, 1), case_of(1, 1), case_of(2, 3)]
        .iter()
        .flat_map(|case| {
            case.kernel_outputs(case_device_memory, &kernels, &split_states)
                .unwrap()
        })
        .collect::<Vec<f64>>();

    assert_eq!(
        split
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        whole
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
