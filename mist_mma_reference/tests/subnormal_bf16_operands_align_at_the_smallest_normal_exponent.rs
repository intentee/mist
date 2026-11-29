use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;

#[test]
fn subnormal_bf16_operands_align_at_the_smallest_normal_exponent() {
    let smallest_bf16_subnormal = 2.0_f32.powi(-66) * 2.0_f32.powi(-67);

    assert_eq!(
        bf16_mma_dot_product(
            &Bf16Dtype.encode_from_f32(&[smallest_bf16_subnormal, 2.0_f32.powi(-60)]),
            &Bf16Dtype.encode_from_f32(&[2.0_f32.powi(10), 2.0_f32.powi(-82)]),
            NonZeroUsize::MIN
        ),
        Ok(2.0_f32.powi(-123))
    );
}
