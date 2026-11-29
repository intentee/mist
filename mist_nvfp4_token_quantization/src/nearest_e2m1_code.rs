use std::cmp::Ordering;

use crate::constants::E2M1_LARGEST_MAGNITUDE_CODE;
use crate::constants::E2M1_MAGNITUDES;
use crate::constants::E2M1_SIGN_BIT;

#[must_use]
pub fn nearest_e2m1_code(value: f32) -> u8 {
    let magnitude = value.abs();

    if value.is_nan() {
        E2M1_LARGEST_MAGNITUDE_CODE
    } else {
        E2M1_MAGNITUDES
            .iter()
            .zip(E2M1_MAGNITUDES.iter().skip(1))
            .zip(1_u8..)
            .filter(|&((&lower, &upper), upper_code)| {
                match magnitude.total_cmp(&f32::midpoint(lower, upper)) {
                    Ordering::Greater => true,
                    Ordering::Equal => upper_code % 2 == 0,
                    Ordering::Less => false,
                }
            })
            .last()
            .map_or(0, |(_, upper_code)| upper_code)
            | if value.is_sign_negative() {
                E2M1_SIGN_BIT
            } else {
                0
            }
    }
}

#[cfg(test)]
mod tests {
    use super::nearest_e2m1_code;

    #[test]
    fn midpoints_round_to_the_even_code() {
        assert_eq!(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0].map(nearest_e2m1_code),
            [0x0, 0x2, 0x2, 0x4, 0x4, 0x6, 0x6]
        );
    }

    #[test]
    fn magnitudes_beyond_the_largest_saturate_and_nan_takes_the_positive_largest() {
        assert_eq!(
            [7.0, f32::NEG_INFINITY, f32::NAN].map(nearest_e2m1_code),
            [0x7, 0xF, 0x7]
        );
    }

    #[test]
    fn negative_values_below_the_smallest_magnitude_keep_their_sign() {
        assert_eq!([-0.1, 0.1].map(nearest_e2m1_code), [0x8, 0x0]);
    }
}
