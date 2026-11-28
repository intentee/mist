use crate::constants::F64_EXPONENT_BIAS;
use crate::constants::F64_FRACTION_BITS;
use crate::constants::F64_FRACTION_MASK;
use crate::constants::F64_IMPLICIT_LEADING_BIT;
use crate::constants::F64_LEADING_HALF_WORD_EXPONENT_MASK;
use crate::constants::F64_LEADING_HALF_WORD_EXPONENT_SHIFT;
use crate::mma_reference_error::MmaReferenceError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExactBinary {
    pub significand: i128,
    pub unit_exponent: i32,
    pub normalized_exponent: i32,
}

impl ExactBinary {
    /// # Errors
    ///
    /// Returns [`MmaReferenceError::ValueNotFinite`] for an infinite or NaN value.
    pub fn of(value: f64) -> Result<Self, MmaReferenceError> {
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
        let normalized_exponent = biased_exponent.max(1).saturating_sub(F64_EXPONENT_BIAS);

        value
            .is_finite()
            .then(|| Self {
                significand: if value.is_sign_negative() {
                    magnitude.saturating_neg()
                } else {
                    magnitude
                },
                unit_exponent: normalized_exponent.saturating_sub(F64_FRACTION_BITS.cast_signed()),
                normalized_exponent,
            })
            .ok_or(MmaReferenceError::ValueNotFinite { value })
    }
}
