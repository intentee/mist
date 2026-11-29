use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;

#[test]
fn sum_beyond_the_largest_finite_value_is_infinite() {
    assert_eq!(
        bf16_mma_dot_product(
            &Bf16Dtype.encode_from_f32(&[-(2.0_f32.powi(100))]),
            &Bf16Dtype.encode_from_f32(&[2.0_f32.powi(100)]),
            NonZeroUsize::MIN
        ),
        Ok(f32::NEG_INFINITY)
    );
}
