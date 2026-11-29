use std::num::NonZeroUsize;

use mist_mma_reference::nvfp4_operand::Nvfp4Operand;

#[test]
fn block_scale_sign_bit_is_ignored() {
    assert_eq!(
        Nvfp4Operand {
            packed_codes: &[0x22; 8],
            block_scale_codes: &[0xb8],
        }
        .mma_dot_product(
            Nvfp4Operand {
                packed_codes: &[0x22; 8],
                block_scale_codes: &[0x40],
            },
            NonZeroUsize::MIN
        ),
        Ok(32.0)
    );
}
