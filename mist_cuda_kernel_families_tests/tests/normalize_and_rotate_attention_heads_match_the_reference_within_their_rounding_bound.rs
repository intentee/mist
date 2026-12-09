use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attention_head_rotation_fixture::attention_head_rotation_case;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::normalized_and_rotated_attention_heads::NormalizedAndRotatedAttentionHeads;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;

#[test]
fn normalize_and_rotate_attention_heads_match_the_reference_within_their_rounding_bound() {
    let case = attention_head_rotation_case(&[0, 13, 29], vec![0, 7, 16_000]);
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let bound = RoundingErrorBound {
        rounded_operation_count: 7,
    };
    let NormalizedAndRotatedAttentionHeads { queries, keys } =
        case.kernel_output(case_device_memory, &kernels).unwrap();
    let values_past_the_bound = |kernel_values: &[f64], head_rows| {
        let reference = case.rotated_reference(
            &case
                .rms_norm_rows_output(head_rows, case_device_memory, &kernels)
                .unwrap(),
            head_rows.head_count,
        );

        kernel_values
            .iter()
            .zip(reference.reference_output_heads().unwrap())
            .zip(reference.sums_of_absolute_rotation_terms().unwrap())
            .filter(
                |((kernel_value, reference_value), sum_of_absolute_rotation_terms)| {
                    (*kernel_value - reference_value).abs()
                        > bound.bf16_dot_product_absolute_tolerance(
                            *reference_value,
                            *sum_of_absolute_rotation_terms,
                        )
                },
            )
            .count()
    };

    assert_eq!(
        [
            values_past_the_bound(&queries, &case.query_heads),
            values_past_the_bound(&keys, &case.key_heads)
        ],
        [0, 0]
    );
}
