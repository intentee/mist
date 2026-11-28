use crate::constants::E2M1_MAGNITUDES;
use crate::constants::E2M1_SIGN_BIT;
use crate::constants::LOW_NIBBLE_MASK;
use crate::constants::NIBBLE_BITS;

#[must_use]
pub fn packed_e2m1_values(packed: &[u8]) -> Option<Vec<f32>> {
    packed
        .iter()
        .flat_map(|&byte| [byte & LOW_NIBBLE_MASK, byte >> NIBBLE_BITS])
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
