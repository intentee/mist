use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::rotate_heads_case::RotateHeadsCase;

#[test]
fn rotate_heads_output_is_identical_for_a_token_alone_and_among_other_tokens() {
    let token_heads = |offset: u32| -> Vec<f32> {
        (0_u32..512)
            .map(|index| {
                f32::from(
                    u16::try_from(index.wrapping_add(offset).wrapping_mul(7919) % 2001).unwrap(),
                ) / 1000.0
                    - 1.0
            })
            .collect()
    };
    let case_of = |heads: Vec<f32>, positions: Vec<u32>| RotateHeadsCase {
        heads,
        positions,
        base: 10_000_000.0,
        head_count: NonZeroU32::new(2).unwrap(),
        head_column_count: NonZeroU32::new(256).unwrap(),
        rotated_pair_count: NonZeroU32::new(32).unwrap(),
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let alone = case_of(token_heads(0), vec![7])
        .kernel_output_heads(case_device_memory, &kernels)
        .unwrap();
    let among_others = case_of(
        [token_heads(11), token_heads(0), token_heads(23)].concat(),
        vec![3, 7, 9],
    )
    .kernel_output_heads(case_device_memory, &kernels)
    .unwrap();

    assert_eq!(
        among_others
            .get(512..1024)
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        alone
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
