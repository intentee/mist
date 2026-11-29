use std::num::NonZeroUsize;

use mist_mma_reference::fp8_e4m3_mma_dot_product::fp8_e4m3_mma_dot_product;

#[test]
fn fp8_e4m3_products_sum_exactly_within_one_instruction() {
    assert_eq!(
        fp8_e4m3_mma_dot_product(&[0x38; 33], &[0x40; 33], NonZeroUsize::MIN),
        Ok(66.0)
    );
}
