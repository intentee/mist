use mist_nvfp4_token_quantization::constants::E2M1_CODE_BITS;
use mist_nvfp4_token_quantization::constants::E2M1_CODE_MASK;
use mist_nvfp4_token_quantization::e2m1_value_of_code::e2m1_value_of_code;

#[must_use]
pub fn packed_e2m1_values(packed: &[u8]) -> Option<Vec<f32>> {
    packed
        .iter()
        .flat_map(|&byte| [byte & E2M1_CODE_MASK, byte >> E2M1_CODE_BITS])
        .map(e2m1_value_of_code)
        .collect()
}
