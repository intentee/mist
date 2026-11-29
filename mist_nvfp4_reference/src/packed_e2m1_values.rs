use mist_nvfp4_token_quantization::constants::E2M1_CODE_BITS;
use mist_nvfp4_token_quantization::constants::E2M1_CODE_MASK;
use mist_nvfp4_token_quantization::constants::E2M1_MAGNITUDES;
use mist_nvfp4_token_quantization::constants::E2M1_SIGN_BIT;

#[must_use]
pub fn packed_e2m1_values(packed: &[u8]) -> Option<Vec<f32>> {
    packed
        .iter()
        .flat_map(|&byte| [byte & E2M1_CODE_MASK, byte >> E2M1_CODE_BITS])
        .map(|nibble| {
            E2M1_MAGNITUDES
                .get(usize::from(nibble & !E2M1_SIGN_BIT))
                .map(|&magnitude| {
                    if nibble & E2M1_SIGN_BIT == 0 {
                        magnitude
                    } else {
                        -magnitude
                    }
                })
        })
        .collect()
}
