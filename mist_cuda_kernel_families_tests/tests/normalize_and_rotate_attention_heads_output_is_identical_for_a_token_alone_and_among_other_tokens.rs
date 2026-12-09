use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attention_head_rotation_fixture::attention_head_rotation_case;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::normalized_and_rotated_attention_heads::NormalizedAndRotatedAttentionHeads;

#[test]
fn normalize_and_rotate_attention_heads_output_is_identical_for_a_token_alone_and_among_other_tokens()
 {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let output_of = |token_offsets: &[u16], positions: Vec<u32>| {
        attention_head_rotation_case(token_offsets, positions)
            .kernel_output(case_device_memory, &kernels)
            .unwrap()
    };
    let NormalizedAndRotatedAttentionHeads {
        queries: alone_queries,
        keys: alone_keys,
    } = output_of(&[13], vec![7]);
    let NormalizedAndRotatedAttentionHeads { queries, keys } =
        output_of(&[11, 13, 23], vec![3, 7, 9]);
    let bits =
        |values: &[f64]| -> Vec<u64> { values.iter().map(|value| value.to_bits()).collect() };

    assert_eq!(
        [
            bits(
                queries
                    .get(alone_queries.len()..alone_queries.len() * 2)
                    .unwrap()
            ),
            bits(keys.get(alone_keys.len()..alone_keys.len() * 2).unwrap())
        ],
        [bits(&alone_queries), bits(&alone_keys)]
    );
}
