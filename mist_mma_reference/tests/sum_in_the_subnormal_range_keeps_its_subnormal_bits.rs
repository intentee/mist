use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;

#[test]
fn sum_in_the_subnormal_range_keeps_its_subnormal_bits() {
    assert_eq!(
        bf16_mma_dot_product(
            &Bf16Dtype.encode_from_f32(&[2.0_f32.powi(-72)]),
            &Bf16Dtype.encode_from_f32(&[2.0_f32.powi(-73)]),
            NonZeroUsize::MIN
        ),
        Ok(2.0_f32.powi(-72) * 2.0_f32.powi(-73))
    );
}
