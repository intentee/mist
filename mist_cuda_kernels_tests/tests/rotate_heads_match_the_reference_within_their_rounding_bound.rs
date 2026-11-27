use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::rotate_heads_case::RotateHeadsCase;
use mist_cuda_kernels_tests::rounding_error_bound::RoundingErrorBound;

#[test]
fn rotate_heads_match_the_reference_within_their_rounding_bound() {
    let case = RotateHeadsCase {
        heads: (0_u32..1536)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 1000.0 - 1.0
            })
            .collect(),
        positions: vec![0, 7, 16_000],
        base: 10_000_000.0,
        head_count: NonZeroU32::new(2).unwrap(),
        head_column_count: NonZeroU32::new(256).unwrap(),
        rotated_pair_count: NonZeroU32::new(32).unwrap(),
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let bound = RoundingErrorBound {
        rounded_operation_count: 7,
    };
    let kernel_output_heads = case
        .kernel_output_heads(KernelCaseDeviceMemory { device }, &kernels)
        .unwrap();
    let reference_output_heads = case.reference_output_heads().unwrap();
    let sums_of_absolute_products = case.sums_of_absolute_products().unwrap();

    assert_eq!(
        kernel_output_heads
            .iter()
            .zip(&reference_output_heads)
            .zip(&sums_of_absolute_products)
            .enumerate()
            .filter(
                |(_, ((kernel_value, reference_value), sum_of_absolute_products))| {
                    (*kernel_value - *reference_value).abs()
                        > bound.bf16_dot_product_absolute_tolerance(
                            **reference_value,
                            **sum_of_absolute_products,
                        )
                }
            )
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
