use crate::constants::E2M1_MAGNITUDES;
use crate::constants::E2M1_SIGN_BIT;

#[must_use]
pub fn e2m1_value_of_code(code: u8) -> Option<f32> {
    E2M1_MAGNITUDES
        .get(usize::from(code & !E2M1_SIGN_BIT))
        .map(|&magnitude| {
            if code & E2M1_SIGN_BIT == 0 {
                magnitude
            } else {
                -magnitude
            }
        })
}

#[cfg(test)]
mod tests {
    use super::e2m1_value_of_code;

    #[test]
    fn sign_bit_negates_the_magnitude_of_the_low_three_bits() {
        assert_eq!(
            [0x7, 0xF, 0x3, 0x10].map(e2m1_value_of_code),
            [Some(6.0), Some(-6.0), Some(1.5), None]
        );
    }
}
