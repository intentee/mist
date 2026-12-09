use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::convolution_case::ConvolutionCase;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn convolution_mid_segment_snapshots_equal_the_states_of_launches_ending_at_them() {
    let inputs: Vec<f32> = (0_u32..9600)
        .map(|index| {
            f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 1000.0 - 1.0
        })
        .collect();
    let channel_kernels: Vec<f32> = (0_u32..384)
        .map(|index| {
            f32::from(u16::try_from(index.wrapping_mul(104_729) % 2001).unwrap()) / 1000.0 - 1.0
        })
        .collect();
    let case_of =
        |first_token: usize, token_count: u32, sequence_slot_count: u32| ConvolutionCase {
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
            sequence_slot_count: NonZeroU32::new(sequence_slot_count).unwrap(),
            channel_count: NonZeroU32::new(96).unwrap(),
            kernel_size: NonZeroU32::new(4).unwrap(),
        };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let states_after_first_tokens = |token_count: u32| -> Vec<u8> {
        let case = case_of(0, token_count, 1);
        let states = case.zeroed_states(case_device_memory).unwrap();

        case.kernel_outputs(case_device_memory, &kernels, &states)
            .unwrap();

        case_device_memory.downloaded_bytes(&states).unwrap()
    };
    let snapshot_case = case_of(0, 1, 2);
    let snapshot_states = snapshot_case.zeroed_states(case_device_memory).unwrap();
    let snapshot_fragments = snapshot_case
        .uploaded_state_fragments(case_device_memory, &snapshot_states)
        .unwrap();
    let states = case_of(0, 1, 1).zeroed_states(case_device_memory).unwrap();

    case_of(0, 5, 1)
        .kernel_outputs(case_device_memory, &kernels, &states)
        .unwrap();

    let saving_case = case_of(5, 95, 1);

    saving_case
        .kernel_outputs_saving_mid_segment_snapshots(
            case_device_memory,
            &kernels,
            &states,
            case_device_memory
                .uploaded_mid_segment_snapshot_saves(&[vec![2, 70]], snapshot_fragments.addresses)
                .unwrap(),
        )
        .unwrap();

    assert_eq!(
        case_device_memory
            .downloaded_bytes(&snapshot_states)
            .unwrap(),
        [states_after_first_tokens(7), states_after_first_tokens(75)].concat()
    );
}
