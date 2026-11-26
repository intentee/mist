use mist_vector_operations::dot_product::dot_product;

#[derive(Clone, Debug, PartialEq)]
pub struct DenseMatrix {
    rows: Vec<Vec<f64>>,
}

impl DenseMatrix {
    #[must_use]
    pub fn from_row_major(values: &[f64], column_count: usize) -> Self {
        Self {
            rows: values
                .chunks_exact(column_count)
                .map(<[f64]>::to_vec)
                .collect(),
        }
    }

    #[must_use]
    pub fn low_rank_updated(
        self,
        Self { rows: up_rows }: &Self,
        Self { rows: down_rows }: &Self,
        scale: f64,
    ) -> Self {
        Self {
            rows: self
                .rows
                .into_iter()
                .zip(up_rows)
                .map(|(row, up_row)| {
                    let update = up_row.iter().zip(down_rows).fold(
                        vec![0.0; row.len()],
                        |update, (up_value, down_row)| {
                            update
                                .iter()
                                .zip(down_row)
                                .map(|(update_value, down_value)| {
                                    up_value.mul_add(*down_value, *update_value)
                                })
                                .collect()
                        },
                    );

                    row.iter()
                        .zip(update)
                        .map(|(value, update_value)| scale.mul_add(update_value, *value))
                        .collect()
                })
                .collect(),
        }
    }

    #[must_use]
    pub fn multiply_vector(&self, vector: &[f64]) -> Vec<f64> {
        self.rows
            .iter()
            .map(|row| dot_product(row, vector))
            .collect()
    }

    #[must_use]
    pub fn row(&self, index: usize) -> Option<&[f64]> {
        self.rows.get(index).map(Vec::as_slice)
    }

    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.rows.len()
    }
}

#[cfg(test)]
mod tests {
    use super::DenseMatrix;

    #[test]
    fn low_rank_update_adds_the_scaled_product_of_its_factors() {
        assert_eq!(
            DenseMatrix::from_row_major(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3).low_rank_updated(
                &DenseMatrix::from_row_major(&[1.0, 1.0, 0.0, 2.0], 2),
                &DenseMatrix::from_row_major(&[1.0, 0.0, 2.0, 0.0, 1.0, 0.0], 3),
                2.0
            ),
            DenseMatrix::from_row_major(&[3.0, 4.0, 7.0, 4.0, 9.0, 6.0], 3)
        );
    }

    #[test]
    fn multiply_computes_weights_times_vector() {
        assert_eq!(
            DenseMatrix::from_row_major(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3)
                .multiply_vector(&[1.0, 0.0, -1.0]),
            [-2.0, -2.0]
        );
    }
}
