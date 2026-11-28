use mist_dtype::dtype::Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;

use crate::constants::LARGEST_DEQUANTIZED_MAGNITUDE_AT_MINIMUM_ALLOWED_SCALE;

#[derive(Clone, Debug, PartialEq)]
pub struct Fp8E4m3TokenRow {
    pub codes: Vec<u8>,
    pub scale: f32,
}

impl Fp8E4m3TokenRow {
    #[must_use]
    pub fn quantized(values: &[f32]) -> Self {
        let absmax = values
            .iter()
            .fold(0.0_f32, |absmax, value| absmax.max(value.abs()));
        let scale =
            (absmax / F8E4m3Dtype::max_finite_magnitude()).max(Self::minimum_allowed_scale());

        Self {
            codes: values
                .iter()
                .map(|&value| F8E4m3Dtype::saturating_code_of(value / scale))
                .collect(),
            scale,
        }
    }

    #[must_use]
    pub fn dequantized_values(&self) -> Option<Vec<f64>> {
        F8E4m3Dtype.decode_to_f64(&self.codes).map(|values| {
            values
                .into_iter()
                .map(|value| value * f64::from(self.scale))
                .collect()
        })
    }

    #[must_use]
    pub fn minimum_allowed_scale() -> f32 {
        LARGEST_DEQUANTIZED_MAGNITUDE_AT_MINIMUM_ALLOWED_SCALE / F8E4m3Dtype::max_finite_magnitude()
    }
}

#[cfg(test)]
mod tests {
    use super::Fp8E4m3TokenRow;

    #[test]
    fn row_of_zeros_takes_the_minimum_allowed_scale() {
        assert_eq!(
            Fp8E4m3TokenRow::quantized(&[0.0, -0.0]),
            Fp8E4m3TokenRow {
                codes: vec![0x00, 0x80],
                scale: Fp8E4m3TokenRow::minimum_allowed_scale(),
            }
        );
    }

    #[test]
    fn largest_magnitude_of_a_row_maps_to_the_largest_code() {
        assert_eq!(
            Fp8E4m3TokenRow::quantized(&[-7.0, 3.5, 1.0]),
            Fp8E4m3TokenRow {
                codes: vec![0xfe, 0x76, 0x68],
                scale: 0.015_625,
            }
        );
    }
}
