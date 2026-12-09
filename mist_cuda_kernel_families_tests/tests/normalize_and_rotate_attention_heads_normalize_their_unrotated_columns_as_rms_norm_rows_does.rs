use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attention_head_rotation_fixture::attention_head_rotation_case;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::normalized_and_rotated_attention_heads::NormalizedAndRotatedAttentionHeads;

#[test]
fn normalize_and_rotate_attention_heads_normalize_their_unrotated_columns_as_rms_norm_rows_does() {
    let case = attention_head_rotation_case(&[0, 13, 29], vec![0, 7, 16_000]);
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let head_column_count = usize::try_from(case.head_column_count.get()).unwrap();
    let rotated_column_count = usize::try_from(case.rotated_pair_count.get() * 2).unwrap();
    let NormalizedAndRotatedAttentionHeads { queries, keys } =
        case.kernel_output(case_device_memory, &kernels).unwrap();
    let unrotated_column_bits = |values: &[f64]| -> Vec<u64> {
        values
            .chunks(head_column_count)
            .flat_map(|head| {
                head.iter()
                    .skip(rotated_column_count)
                    .map(|value| value.to_bits())
            })
            .collect()
    };

    assert_eq!(
        [
            unrotated_column_bits(&queries),
            unrotated_column_bits(&keys)
        ],
        [
            unrotated_column_bits(
                &case
                    .rms_norm_rows_output(&case.query_heads, case_device_memory, &kernels)
                    .unwrap()
            ),
            unrotated_column_bits(
                &case
                    .rms_norm_rows_output(&case.key_heads, case_device_memory, &kernels)
                    .unwrap()
            )
        ]
    );
}
