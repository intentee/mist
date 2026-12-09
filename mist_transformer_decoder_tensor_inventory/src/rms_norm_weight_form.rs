use std::iter::Sum;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RmsNormWeightForm {
    Scale,
    ZeroCentered,
}

impl RmsNormWeightForm {
    #[must_use]
    pub fn scales<TValue: Copy + From<u8> + Sum>(self, weights: &[TValue]) -> Vec<TValue> {
        match self {
            Self::Scale => weights.to_vec(),
            Self::ZeroCentered => weights
                .iter()
                .map(|&weight| [TValue::from(1_u8), weight].into_iter().sum())
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RmsNormWeightForm;

    #[test]
    fn scale_weights_are_the_scales() {
        assert_eq!(
            RmsNormWeightForm::Scale.scales(&[0.5_f64, -2.0]),
            [0.5, -2.0]
        );
    }

    #[test]
    fn zero_centered_weights_are_offsets_from_one() {
        assert_eq!(
            RmsNormWeightForm::ZeroCentered.scales(&[0.5_f64, -2.0]),
            [1.5, -1.0]
        );
    }
}
