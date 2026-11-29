use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;

#[test]
fn segments_chain_from_zero_and_add_in_segment_order() {
    let inputs = [vec![1.0; 16], vec![1.5 * 2.0_f32.powi(-20)], vec![0.0; 15]].concat();

    assert_eq!(
        bf16_mma_dot_product(
            &Bf16Dtype.encode_from_f32(&inputs),
            &Bf16Dtype.encode_from_f32(&[1.0; 32]),
            NonZeroUsize::MIN.saturating_add(1)
        ),
        Ok(16.0 + 2.0_f32.powi(-19))
    );
}
