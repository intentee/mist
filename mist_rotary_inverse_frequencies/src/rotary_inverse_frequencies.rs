#[derive(Clone, Debug, PartialEq)]
pub struct RotaryInverseFrequencies {
    pub values: Vec<f64>,
}

impl RotaryInverseFrequencies {
    #[must_use]
    pub fn new(base: f64, rotated_dimensions_per_head: u32) -> Self {
        let rotated_dimensions = f64::from(rotated_dimensions_per_head);

        Self {
            values: (0..rotated_dimensions_per_head)
                .step_by(2)
                .map(|even_dimension| base.powf(-f64::from(even_dimension) / rotated_dimensions))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RotaryInverseFrequencies;

    #[test]
    fn each_pair_turns_at_the_base_raised_to_minus_its_even_dimension_over_the_rotated_dimensions()
    {
        assert_eq!(
            RotaryInverseFrequencies::new(16.0, 4).values,
            [1.0, 16.0_f64.powf(-0.5)]
        );
    }
}
