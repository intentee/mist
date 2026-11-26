use mist_vector_operations::dot_product::dot_product;

#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaRuleHeadState {
    state: Vec<Vec<f64>>,
}

impl GatedDeltaRuleHeadState {
    #[must_use]
    pub fn zeroed(key_dimension: usize, value_dimension: usize) -> Self {
        Self {
            state: vec![vec![0.0; value_dimension]; key_dimension],
        }
    }

    #[must_use]
    pub fn column_norms(&self) -> Vec<f64> {
        let columns = self.state.first().map_or(0, Vec::len);

        (0..columns)
            .map(|column| {
                self.state
                    .iter()
                    .filter_map(|row| row.get(column))
                    .map(|cell| cell * cell)
                    .sum::<f64>()
                    .sqrt()
            })
            .collect()
    }

    pub fn step(
        &mut self,
        query: &[f64],
        key: &[f64],
        value: &[f64],
        decay_factor: f64,
        beta: f64,
    ) -> Vec<f64> {
        self.state
            .iter_mut()
            .flatten()
            .for_each(|cell| *cell *= decay_factor);

        let remembered = self.read(key);
        let delta: Vec<f64> = value
            .iter()
            .zip(&remembered)
            .map(|(value, remembered)| (value - remembered) * beta)
            .collect();

        self.state.iter_mut().zip(key).for_each(|(row, key)| {
            row.iter_mut()
                .zip(&delta)
                .for_each(|(cell, delta)| *cell = key.mul_add(*delta, *cell));
        });

        self.read(query)
    }

    fn read(&self, vector: &[f64]) -> Vec<f64> {
        let columns = self.state.first().map_or(0, Vec::len);

        (0..columns)
            .map(|column| {
                dot_product(
                    &self
                        .state
                        .iter()
                        .filter_map(|row| row.get(column).copied())
                        .collect::<Vec<f64>>(),
                    vector,
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::GatedDeltaRuleHeadState;

    #[test]
    fn state_decays_then_moves_toward_the_value_by_beta() {
        let mut head = GatedDeltaRuleHeadState::zeroed(1, 1);

        assert_eq!(
            [
                head.step(&[1.0], &[1.0], &[2.0], 0.5, 0.5),
                head.step(&[1.0], &[1.0], &[2.0], 0.5, 0.5),
            ],
            [vec![1.0], vec![1.25]]
        );
    }
}
