use crate::constants::F32_EXPONENT_BIAS;
use crate::constants::F32_FRACTION_BITS;
use crate::constants::F32_FRACTION_MASK;
use crate::constants::F32_MAX_EXPONENT;
use crate::constants::F32_MINIMUM_NORMAL_EXPONENT;
use crate::constants::F32_POSITIVE_INFINITY_BITS;
use crate::constants::F32_SIGN_BIT;

fn truncated_shift(magnitude: u128, left_shift: i32) -> u128 {
    if left_shift >= 0 {
        magnitude.wrapping_shl(left_shift.unsigned_abs())
    } else {
        magnitude.wrapping_shr(left_shift.unsigned_abs().min(u128::BITS - 1))
    }
}

const fn low_u32(value: u128) -> u32 {
    let [first, second, third, fourth, ..] = value.to_le_bytes();

    u32::from_le_bytes([first, second, third, fourth])
}

#[must_use]
pub fn f32_rounded_toward_zero(significand: i128, exponent: i32) -> f32 {
    let sign_bit = if significand < 0 { F32_SIGN_BIT } else { 0 };
    let magnitude = significand.unsigned_abs();
    let leading_bit = (u128::BITS - 1)
        .saturating_sub(magnitude.leading_zeros())
        .cast_signed();
    let value_exponent = leading_bit.saturating_add(exponent);
    let fraction_bits = F32_FRACTION_BITS.cast_signed();

    if magnitude == 0 {
        0.0
    } else if value_exponent > F32_MAX_EXPONENT {
        f32::from_bits(sign_bit | F32_POSITIVE_INFINITY_BITS)
    } else if value_exponent >= F32_MINIMUM_NORMAL_EXPONENT {
        let biased_exponent = value_exponent
            .saturating_add(F32_EXPONENT_BIAS)
            .unsigned_abs()
            .wrapping_shl(F32_FRACTION_BITS);
        let fraction = low_u32(truncated_shift(
            magnitude,
            fraction_bits.saturating_sub(leading_bit),
        )) & F32_FRACTION_MASK;

        f32::from_bits(sign_bit | biased_exponent | fraction)
    } else {
        let fraction = low_u32(truncated_shift(
            magnitude,
            exponent
                .saturating_sub(F32_MINIMUM_NORMAL_EXPONENT)
                .saturating_add(fraction_bits),
        ));

        if fraction == 0 {
            0.0
        } else {
            f32::from_bits(sign_bit | fraction)
        }
    }
}
