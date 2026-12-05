use mist_dtype::decode_fixed_width_elements::decode_fixed_width_elements;
use mist_dtype::dtype::Dtype;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

use crate::constants::EXPONENT_BIAS;
use crate::constants::IMPLICIT_LEADING_BIT;
use crate::constants::LARGEST_BIASED_EXPONENT;
use crate::constants::MANTISSA_BITS;
use crate::constants::MANTISSA_MASK;
use crate::constants::MAX_FINITE_MAGNITUDE_CODE;
use crate::constants::NAN_MAGNITUDE_CODE;
use crate::constants::SIGN_BIT;
use crate::constants::SIGNIFICAND_UNIT_AT_EXPONENT_ZERO;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct F8E4m3Dtype;

impl F8E4m3Dtype {
    #[must_use]
    pub fn max_finite_magnitude() -> f32 {
        Self::finite_magnitude(MAX_FINITE_MAGNITUDE_CODE)
    }

    #[must_use]
    pub fn saturating_code_of(value: f32) -> u8 {
        if value.is_nan() {
            NAN_MAGNITUDE_CODE
        } else if value.abs() > Self::max_finite_magnitude() {
            Self::encoded(value.signum() * Self::max_finite_magnitude())
        } else {
            Self::encoded(value)
        }
    }

    #[must_use]
    pub fn value_of_code(byte: u8) -> f32 {
        let magnitude_bits = byte & NAN_MAGNITUDE_CODE;
        let magnitude = if magnitude_bits == NAN_MAGNITUDE_CODE {
            f32::NAN
        } else {
            Self::finite_magnitude(magnitude_bits)
        };

        if byte & SIGN_BIT == 0 {
            magnitude
        } else {
            -magnitude
        }
    }

    fn encoded(value: f32) -> u8 {
        let sign_bit = if value.is_sign_negative() {
            SIGN_BIT
        } else {
            0
        };

        sign_bit | Self::magnitude_code(value.abs())
    }

    fn finite_magnitude(magnitude_bits: u8) -> f32 {
        let exponent_bits = magnitude_bits >> MANTISSA_BITS;
        let mantissa_bits = magnitude_bits & MANTISSA_MASK;
        let significand = if exponent_bits == 0 {
            mantissa_bits
        } else {
            mantissa_bits | IMPLICIT_LEADING_BIT
        };

        f32::from(significand) * Self::significand_unit(magnitude_bits)
    }

    fn magnitude_code(magnitude: f32) -> u8 {
        let f32_stored_mantissa_bits = f32::MANTISSA_DIGITS.saturating_sub(1);
        let f32_exponent_bias = f32::MAX_EXP.unsigned_abs().saturating_sub(1);
        let bits = magnitude.to_bits();
        let f32_biased_exponent = bits >> f32_stored_mantissa_bits;
        let exponent_bits = f32_biased_exponent
            .saturating_sub(f32_exponent_bias.saturating_sub(EXPONENT_BIAS))
            .max(1);

        if exponent_bits > LARGEST_BIASED_EXPONENT {
            return NAN_MAGNITUDE_CODE;
        }

        let implicit_bit = 1_u32 << f32_stored_mantissa_bits;
        let stored_mantissa = bits & implicit_bit.saturating_sub(1);
        let significand = if f32_biased_exponent == 0 {
            stored_mantissa
        } else {
            stored_mantissa | implicit_bit
        };
        let dropped_bits = exponent_bits
            .saturating_add(f32_exponent_bias)
            .saturating_add(f32_stored_mantissa_bits)
            .saturating_sub(
                f32_biased_exponent
                    .saturating_add(EXPONENT_BIAS)
                    .saturating_add(MANTISSA_BITS),
            )
            .min(f32::MANTISSA_DIGITS.saturating_add(1));
        let step = 1_u32 << dropped_bits;
        let kept = significand >> dropped_bits;
        let remainder = significand & step.saturating_sub(1);
        let half_step = step >> 1;
        let rounded = if remainder > half_step || (remainder == half_step && kept & 1 == 1) {
            kept.saturating_add(1)
        } else {
            kept
        };
        let code = (exponent_bits << MANTISSA_BITS)
            .saturating_add(rounded)
            .saturating_sub(u32::from(IMPLICIT_LEADING_BIT));

        let [magnitude_code, ..] = code.min(u32::from(NAN_MAGNITUDE_CODE)).to_le_bytes();

        magnitude_code
    }

    fn significand_unit(magnitude_bits: u8) -> f32 {
        let scaling_exponent = (magnitude_bits >> MANTISSA_BITS).max(1);

        2.0_f32.powi(i32::from(scaling_exponent)) * SIGNIFICAND_UNIT_AT_EXPONENT_ZERO
    }
}

impl Dtype for F8E4m3Dtype {
    fn checked_storage_bytes(&self, element_count: u64) -> Option<u64> {
        Some(element_count)
    }

    fn decode_to_f32(&self, bytes: &[u8]) -> Option<Vec<f32>> {
        decode_fixed_width_elements(bytes, |[byte]: [u8; 1]| Self::value_of_code(byte))
    }

    fn encode_from_f32(&self, values: &[f32]) -> Vec<u8> {
        values.iter().map(|&value| Self::encoded(value)).collect()
    }

    fn exact_bf16_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        Some(
            bytes
                .into_iter()
                .flat_map(|byte| {
                    let [_, _, low, high] = Self::value_of_code(byte).to_bits().to_le_bytes();

                    [low, high]
                })
                .collect(),
        )
    }

    fn exact_f32_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        Some(
            bytes
                .into_iter()
                .flat_map(|byte| Self::value_of_code(byte).to_le_bytes())
                .collect(),
        )
    }

    fn safetensors_dtype(&self) -> SafetensorsDtype {
        SafetensorsDtype::F8E4m3
    }
}

#[cfg(test)]
mod tests {
    use mist_dtype::dtype::Dtype;

    use super::F8E4m3Dtype;

    #[test]
    fn normal_subnormal_and_largest_codes_decode_exactly() {
        assert_eq!(
            F8E4m3Dtype
                .decode_to_f64(&[0x38, 0x01, 0x07, 0x7e, 0xb8])
                .unwrap(),
            [1.0, 0.001_953_125, 0.013_671_875, 448.0, -1.0]
        );
    }

    #[test]
    fn nan_codes_decode_to_nan() {
        assert!(
            F8E4m3Dtype
                .decode_to_f64(&[0x7f, 0xff])
                .unwrap()
                .iter()
                .all(|value| value.is_nan())
        );
    }

    #[test]
    fn encoding_rounds_to_nearest_ties_to_even() {
        assert_eq!(
            F8E4m3Dtype.encode_from_f32(&[
                1.0,
                1.0625,
                1.1875,
                448.0,
                460.0,
                464.0,
                470.0,
                f32::NAN,
                -0.5
            ]),
            [0x38, 0x38, 0x3a, 0x7e, 0x7e, 0x7e, 0x7f, 0x7f, 0xb0]
        );
    }

    #[test]
    fn values_around_every_midpoint_between_neighbouring_codes_round_to_the_nearer_code_and_ties_to_the_even_one()
     {
        let misrounded: Vec<u8> = (0..0x7e_u8)
            .filter(|&code| {
                let lower = F8E4m3Dtype::value_of_code(code);
                let midpoint = f32::midpoint(lower, F8E4m3Dtype::value_of_code(code + 1));
                let even_neighbour = if code % 2 == 0 { code } else { code + 1 };

                F8E4m3Dtype.encode_from_f32(&[
                    lower,
                    midpoint.next_down(),
                    midpoint,
                    midpoint.next_up(),
                    -lower,
                ]) != [code, code, even_neighbour, code + 1, code | 0x80]
            })
            .collect();

        assert_eq!(misrounded, []);
    }

    #[test]
    fn magnitudes_past_the_rounding_boundary_of_the_largest_code_and_below_the_smallest_step_encode_to_nan_and_zero()
     {
        assert_eq!(
            F8E4m3Dtype.encode_from_f32(&[
                464.0_f32.next_up(),
                1.0e9,
                f32::INFINITY,
                f32::from_bits(1),
                0.0
            ]),
            [0x7f, 0x7f, 0x7f, 0x00, 0x00]
        );
    }

    #[test]
    fn saturating_encoding_clamps_magnitudes_beyond_the_largest_and_gives_every_nan_the_canonical_code()
     {
        assert_eq!(
            [470.0, -1.0e6, f32::INFINITY, 464.0, -f32::NAN].map(F8E4m3Dtype::saturating_code_of),
            [0x7e, 0xfe, 0x7e, 0x7e, 0x7f]
        );
    }

    #[test]
    fn codes_widen_exactly_to_bfloat16_and_float32() {
        assert_eq!(
            [
                F8E4m3Dtype.exact_bf16_bytes(vec![0x38]),
                F8E4m3Dtype.exact_f32_bytes(vec![0x38]),
            ],
            [Some(vec![0x80, 0x3f]), Some(vec![0, 0, 0x80, 0x3f])]
        );
    }
}
