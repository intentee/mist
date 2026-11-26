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
    fn multiply_computes_weights_times_vector() {
        assert_eq!(
            DenseMatrix::from_row_major(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3)
                .multiply_vector(&[1.0, 0.0, -1.0]),
            [-2.0, -2.0]
        );
    }
}
