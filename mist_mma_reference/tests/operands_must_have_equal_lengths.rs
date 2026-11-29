use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;
use mist_mma_reference::mma_reference_error::MmaReferenceError;

#[test]
fn operands_must_have_equal_lengths() {
    assert_eq!(
        bf16_mma_dot_product(
            &Bf16Dtype.encode_from_f32(&[1.0, 2.0]),
            &Bf16Dtype.encode_from_f32(&[1.0]),
            NonZeroUsize::MIN
        ),
        Err(MmaReferenceError::OperandLengthsDiffer {
            input_element_count: 2,
            weight_element_count: 1,
        })
    );
}
