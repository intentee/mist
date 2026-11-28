use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;
use mist_mma_reference::mma_reference_error::MmaReferenceError;

#[test]
fn operand_bytes_must_be_whole_bf16_values() {
    assert_eq!(
        bf16_mma_dot_product(&[0, 0], &[0, 0, 0]),
        Err(MmaReferenceError::OperandBytesNotWholeBf16 { byte_count: 3 })
    );
}
