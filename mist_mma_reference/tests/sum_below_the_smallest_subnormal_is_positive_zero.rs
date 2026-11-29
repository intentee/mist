use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;

#[test]
fn sum_below_the_smallest_subnormal_is_positive_zero() {
    let sum = bf16_mma_dot_product(
        &Bf16Dtype.encode_from_f32(&[-(2.0_f32.powi(-79))]),
        &Bf16Dtype.encode_from_f32(&[2.0_f32.powi(-79)]),
        NonZeroUsize::MIN,
    );

    assert_eq!(sum.map(f32::to_bits), Ok(0));
}
