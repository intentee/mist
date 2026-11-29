use std::num::NonZeroUsize;

use mist_mma_reference::nvfp4_operand::Nvfp4Operand;

#[test]
fn block_whose_products_cancel_keeps_its_scale_exponent() {
    let block_scale_codes = [0x78, 0x01];

    assert_eq!(
        Nvfp4Operand {
            packed_codes: &[0xa2, 0, 0, 0, 0, 0, 0, 0, 0x01, 0, 0, 0, 0, 0, 0, 0],
            block_scale_codes: &block_scale_codes,
        }
        .mma_dot_product(
            Nvfp4Operand {
                packed_codes: &[0x22, 0, 0, 0, 0, 0, 0, 0, 0x01, 0, 0, 0, 0, 0, 0, 0],
                block_scale_codes: &block_scale_codes,
            },
            NonZeroUsize::MIN
        ),
        Ok(0.0)
    );
}
