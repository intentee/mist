use mist_mma_reference::nvfp4_mma_dot_product::nvfp4_mma_dot_product;
use mist_mma_reference::nvfp4_operand::Nvfp4Operand;

#[test]
fn nvfp4_blocks_sum_with_their_scales() {
    assert_eq!(
        nvfp4_mma_dot_product(
            Nvfp4Operand {
                packed_codes: &[0x22; 64],
                block_scale_codes: &[0x38; 8],
            },
            Nvfp4Operand {
                packed_codes: &[0x22; 64],
                block_scale_codes: &[0x40; 8],
            }
        ),
        Ok(256.0)
    );
}
