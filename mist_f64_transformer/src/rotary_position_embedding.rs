use mist_rotary_inverse_frequencies::rotary_inverse_frequencies::RotaryInverseFrequencies;

#[derive(Clone, Debug, PartialEq)]
pub struct RotaryPositionEmbedding {
    inverse_frequencies: Vec<f64>,
}

impl RotaryPositionEmbedding {
    #[must_use]
    pub fn new(base: f64, rotated_dimensions_per_head: u32) -> Self {
        let RotaryInverseFrequencies { values } =
            RotaryInverseFrequencies::new(base, rotated_dimensions_per_head);

        Self {
            inverse_frequencies: values,
        }
    }

    #[must_use]
    pub fn rotate(&self, head: &[f64], position: u32) -> Vec<f64> {
        let pair_count = self.inverse_frequencies.len();
        let (rotated, passed) = head
            .split_at_checked(pair_count.saturating_mul(2))
            .unwrap_or((&[], &[]));
        let (first_halves, second_halves) =
            rotated.split_at_checked(pair_count).unwrap_or((&[], &[]));
        let angles: Vec<f64> = self
            .inverse_frequencies
            .iter()
            .map(|inverse_frequency| f64::from(position) * inverse_frequency)
            .collect();
        let rotated_first = first_halves
            .iter()
            .zip(second_halves)
            .zip(&angles)
            .map(|((first, second), angle)| first * angle.cos() - second * angle.sin());
        let rotated_second = first_halves
            .iter()
            .zip(second_halves)
            .zip(&angles)
            .map(|((first, second), angle)| second * angle.cos() + first * angle.sin());

        rotated_first
            .chain(rotated_second)
            .chain(passed.iter().copied())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::RotaryPositionEmbedding;

    #[test]
    fn position_zero_leaves_the_head_unchanged() {
        assert_eq!(
            RotaryPositionEmbedding::new(10_000.0, 2).rotate(&[1.0, 2.0, 5.0], 0),
            [1.0, 2.0, 5.0]
        );
    }

    #[test]
    fn rotation_turns_each_pair_by_position_times_its_frequency() {
        assert_eq!(
            RotaryPositionEmbedding::new(10_000.0, 2).rotate(&[1.0, 0.0, 5.0], 3),
            [3.0_f64.cos(), 3.0_f64.sin(), 5.0]
        );
    }
}
