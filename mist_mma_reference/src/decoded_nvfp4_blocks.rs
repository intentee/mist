use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_nvfp4_reference::packed_e2m1_values::packed_e2m1_values;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::constants::UE4M3_MAGNITUDE_MASK;
use crate::decoded_nvfp4_block::DecodedNvfp4Block;
use crate::mma_reference_error::MmaReferenceError;
use crate::nvfp4_operand::Nvfp4Operand;

/// # Errors
///
/// Returns the [`MmaReferenceError`] of codes that cannot be decoded or of a block scale count other than one per block.
pub fn decoded_nvfp4_blocks(
    Nvfp4Operand {
        packed_codes,
        block_scale_codes,
    }: Nvfp4Operand<'_>,
) -> Result<Vec<DecodedNvfp4Block>, MmaReferenceError> {
    NonZeroUsize::try_from(Nvfp4RowBytes::block_element_count())
        .map_err(MmaReferenceError::BlockElementCountExceedsUsize)
        .and_then(|block_element_count| {
            packed_e2m1_values(packed_codes)
                .zip(
                    F8E4m3Dtype.decode_to_f32(
                        &block_scale_codes
                            .iter()
                            .map(|code| code & UE4M3_MAGNITUDE_MASK)
                            .collect::<Vec<u8>>(),
                    ),
                )
                .ok_or(MmaReferenceError::Nvfp4CodesNotDecodable)
                .and_then(|(element_values, block_scales)| {
                    (block_scales.len().checked_mul(block_element_count.get())
                        == Some(element_values.len()))
                    .then(|| {
                        element_values
                            .chunks(block_element_count.get())
                            .zip(block_scales.iter())
                            .map(|(block_values, &scale)| DecodedNvfp4Block {
                                element_values: block_values.to_vec(),
                                scale,
                            })
                            .collect()
                    })
                    .ok_or(MmaReferenceError::BlockScaleCountNotOnePerBlock {
                        element_count: element_values.len(),
                        block_scale_count: block_scales.len(),
                    })
                })
        })
}
