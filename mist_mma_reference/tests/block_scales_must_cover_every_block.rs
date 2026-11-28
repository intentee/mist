use mist_mma_reference::mma_reference_error::MmaReferenceError;
use mist_mma_reference::nvfp4_mma_dot_product::nvfp4_mma_dot_product;
use mist_mma_reference::nvfp4_operand::Nvfp4Operand;

#[test]
fn block_scales_must_cover_every_block() {
    let operand = Nvfp4Operand {
        packed_codes: &[0x22; 16],
        block_scale_codes: &[0x38],
    };

    assert_eq!(
        nvfp4_mma_dot_product(operand, operand),
        Err(MmaReferenceError::BlockScaleCountNotOnePerBlock {
            element_count: 32,
            block_scale_count: 1,
        })
    );
}
