use std::num::NonZeroUsize;

use mist_mma_reference::fp8_e4m3_mma_dot_product::fp8_e4m3_mma_dot_product;
use mist_mma_reference::mma_reference_error::MmaReferenceError;

#[test]
fn nan_operand_is_rejected() {
    assert!(matches!(
        fp8_e4m3_mma_dot_product(&[0x7f], &[0x38], NonZeroUsize::MIN),
        Err(MmaReferenceError::InputElementNotFinite { value }) if value.is_nan()
    ));
}
