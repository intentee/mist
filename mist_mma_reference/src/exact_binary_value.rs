use crate::constants::F64_EXPONENT_BIAS;
use crate::constants::F64_FRACTION_BITS;
use crate::constants::F64_FRACTION_MASK;
use crate::constants::F64_IMPLICIT_LEADING_BIT;
use crate::constants::F64_LEADING_HALF_WORD_EXPONENT_MASK;
use crate::constants::F64_LEADING_HALF_WORD_EXPONENT_SHIFT;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExactBinaryValue {
    pub significand: i128,
    pub ulp_exponent: i32,
    pub ieee_exponent: i32,
}

impl ExactBinaryValue {
    #[must_use]
    pub fn of(value: f64) -> Option<Self> {
        let bits = value.to_bits();
        let [first_byte, second_byte, ..] = bits.to_be_bytes();
        let biased_exponent = i32::from(
            (u16::from_be_bytes([first_byte, second_byte]) & F64_LEADING_HALF_WORD_EXPONENT_MASK)
                >> F64_LEADING_HALF_WORD_EXPONENT_SHIFT,
        );
        let magnitude = i128::from(
            (bits & F64_FRACTION_MASK)
                | if biased_exponent == 0 {
                    0
                } else {
                    F64_IMPLICIT_LEADING_BIT
                },
        );
        let ieee_exponent = biased_exponent.max(1).saturating_sub(F64_EXPONENT_BIAS);

        value.is_finite().then(|| Self {
            significand: if value.is_sign_negative() {
                magnitude.saturating_neg()
            } else {
                magnitude
            },
            ulp_exponent: ieee_exponent.saturating_sub(F64_FRACTION_BITS.cast_signed()),
            ieee_exponent,
        })
    }
}
