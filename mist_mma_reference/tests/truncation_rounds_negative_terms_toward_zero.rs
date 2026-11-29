use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;

#[test]
fn truncation_rounds_negative_terms_toward_zero() {
    assert_eq!(
        bf16_mma_dot_product(
            &Bf16Dtype.encode_from_f32(&[1.0, -1.0, -3.0 * 2.0_f32.powi(-26)]),
            &Bf16Dtype.encode_from_f32(&[1.0, 1.0, 1.0]),
            NonZeroUsize::MIN
        ),
        Ok(-(2.0_f32.powi(-25)))
    );
}
