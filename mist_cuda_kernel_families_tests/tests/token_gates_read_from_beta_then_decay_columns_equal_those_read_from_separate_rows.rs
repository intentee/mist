use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gated_delta_rule_kernels::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::convolution_case::ConvolutionCase;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::token_gate_case::TokenGateCase;
use mist_cuda_kernel_families_tests::token_gate_input_placement::TokenGateInputPlacement;

#[test]
fn token_gates_read_from_beta_then_decay_columns_equal_those_read_from_separate_rows() {
    let token_count = NonZeroU32::new(5).unwrap();
    let value_head_count = NonZeroU32::new(48).unwrap();
    let spread = |count: u32, multiplier: u32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                (f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0)
                    * 3.0
            })
            .collect()
    };
    let token_gate_case = TokenGateCase {
        decay_inputs: spread(240, 15_485_863),
        beta_inputs: spread(240, 32_452_843),
        a_logs: (0..48).map(|head| f64::from(head) / 48.0 - 0.5).collect(),
        dt_biases: (0..48).map(|head| 0.25 - f64::from(head) / 96.0).collect(),
        value_head_count,
    };
    let convolution_case = ConvolutionCase::zeroed_with_one_channel(
        token_count,
        vec![DeltaRuleCaseSequence {
            first_position: 0,
            token_start: 0,
            token_count: token_count.get(),
            sequence_slot: 0,
        }],
        NonZeroU32::MIN,
    )
    .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let token_gates_read_from = |placement: TokenGateInputPlacement| {
        let states = convolution_case.zeroed_states(case_device_memory).unwrap();
        let token_gates = token_gate_case
            .uploaded_derivation(case_device_memory, placement)
            .unwrap();

        kernels
            .gated_delta_rule()
            .convolve_channels_and_derive_token_gates(
                kernels.device(),
                &ConvolveChannelsAndDeriveTokenGates {
                    convolution: convolution_case
                        .uploaded_convolution(case_device_memory, &states)
                        .unwrap(),
                    token_gates,
                },
            )
            .unwrap();

        case_device_memory
            .downloaded_u32s(&CudaDeviceAllocation {
                region: token_gates.token_gates,
            })
            .unwrap()
    };

    assert_eq!(
        token_gates_read_from(TokenGateInputPlacement::BetaThenDecayColumnsOfOneRow),
        token_gates_read_from(TokenGateInputPlacement::SeparateRows)
    );
}
