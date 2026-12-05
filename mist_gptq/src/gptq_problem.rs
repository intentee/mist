use std::cmp::Ordering;
use std::num::NonZeroUsize;

use mist_weight_quantization_grid::weight_rows::WeightRows;

use crate::act_order_column_major_weights::ActOrderColumnMajorWeights;
use crate::constants::DAMPING_FRACTION_OF_MEAN_DIAGONAL;
use crate::gptq_error::GptqError;

#[derive(Clone, Copy, Debug, PartialEq)]
struct DiagonalTotal {
    sum: f32,
    count: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct HessianElement {
    row: usize,
    column: usize,
    value: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ColumnDiagonal {
    column: usize,
    value: f32,
    zero_diagonal: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GptqProblem {
    pub column_count: NonZeroUsize,
    pub column_of_each_position: Vec<usize>,
    pub diagonal_is_zero_at_each_position: Vec<bool>,
    pub damped_permuted_upper_hessian: Vec<f32>,
}

impl GptqProblem {
    /// # Errors
    ///
    /// Returns the [`GptqError`] of a Hessian that is not the square of the columns or whose upper triangle holds a non-finite element.
    pub fn of_upper_triangle_of_square_hessian(
        hessian: &[f32],
        column_count: NonZeroUsize,
    ) -> Result<Self, GptqError> {
        if column_count.get().checked_mul(column_count.get()) != Some(hessian.len()) {
            return Err(GptqError::HessianNotSquareOfColumns {
                element_count: hessian.len(),
                column_count: column_count.get(),
            });
        }
        if let Some(element) = Self::upper_triangle(hessian, column_count)
            .find(|HessianElement { value, .. }| !value.is_finite())
        {
            return Err(GptqError::NonFiniteHessianElement {
                row: element.row,
                column: element.column,
            });
        }

        let mut diagonals: Vec<ColumnDiagonal> = hessian
            .iter()
            .step_by(column_count.get().saturating_add(1))
            .enumerate()
            .map(|(column, &value)| ColumnDiagonal {
                column,
                value: if value == 0.0 { 1.0 } else { value },
                zero_diagonal: value == 0.0,
            })
            .collect();
        let diagonal_total = diagonals.iter().fold(
            DiagonalTotal {
                sum: 0.0,
                count: 0.0,
            },
            |DiagonalTotal { sum, count }, ColumnDiagonal { value, .. }| DiagonalTotal {
                sum: sum + value,
                count: count + 1.0,
            },
        );
        let damping = DAMPING_FRACTION_OF_MEAN_DIAGONAL * diagonal_total.sum / diagonal_total.count;

        diagonals.sort_by(
            |ColumnDiagonal {
                 column: left_column,
                 value: left_value,
                 ..
             },
             ColumnDiagonal {
                 column: right_column,
                 value: right_value,
                 ..
             }| {
                left_value
                    .total_cmp(right_value)
                    .then(right_column.cmp(left_column))
            },
        );

        diagonals
            .iter()
            .enumerate()
            .flat_map(|(row_position, row_diagonal)| {
                diagonals
                    .iter()
                    .enumerate()
                    .map(move |(column_position, column_diagonal)| {
                        match column_position.cmp(&row_position) {
                            Ordering::Less => Some(0.0),
                            Ordering::Equal => Some(row_diagonal.value + damping),
                            Ordering::Greater => hessian
                                .get(
                                    row_diagonal
                                        .column
                                        .min(column_diagonal.column)
                                        .saturating_mul(column_count.get())
                                        .saturating_add(
                                            row_diagonal.column.max(column_diagonal.column),
                                        ),
                                )
                                .copied(),
                        }
                    })
            })
            .collect::<Option<Vec<f32>>>()
            .ok_or(GptqError::PermutedHessianElementOutsideHessian)
            .map(|damped_permuted_upper_hessian| Self {
                column_count,
                column_of_each_position: diagonals
                    .iter()
                    .map(|&ColumnDiagonal { column, .. }| column)
                    .collect(),
                diagonal_is_zero_at_each_position: diagonals
                    .iter()
                    .map(|&ColumnDiagonal { zero_diagonal, .. }| zero_diagonal)
                    .collect(),
                damped_permuted_upper_hessian,
            })
    }

    /// # Errors
    ///
    /// Returns the [`GptqError`] of weights with another column count than the Hessian, or holding a non-finite weight.
    pub fn act_order_column_major_weights(
        &self,
        weights: &WeightRows,
    ) -> Result<ActOrderColumnMajorWeights, GptqError> {
        if weights.column_count() != self.column_count {
            return Err(GptqError::WeightColumnsDifferFromHessian {
                weight_column_count: weights.column_count().get(),
                hessian_column_count: self.column_count.get(),
            });
        }
        if let Some(weight_index) = weights
            .values()
            .iter()
            .position(|weight| !weight.is_finite())
        {
            return Err(GptqError::NonFiniteWeight { weight_index });
        }

        Ok(ActOrderColumnMajorWeights {
            values: self
                .column_of_each_position
                .iter()
                .zip(&self.diagonal_is_zero_at_each_position)
                .flat_map(|(&column, &dead)| {
                    weights
                        .values()
                        .iter()
                        .skip(column)
                        .step_by(self.column_count.get())
                        .map(move |&weight| if dead { 0.0 } else { weight })
                })
                .collect(),
            input_column_count: self.column_count,
            output_row_count: weights.row_count(),
        })
    }

    fn upper_triangle(
        hessian: &[f32],
        column_count: NonZeroUsize,
    ) -> impl Iterator<Item = HessianElement> + '_ {
        hessian
            .chunks_exact(column_count.get())
            .enumerate()
            .flat_map(|(row, values)| {
                values
                    .iter()
                    .enumerate()
                    .skip(row)
                    .map(move |(column, &value)| HessianElement { row, column, value })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_weight_quantization_grid::weight_rows::WeightRows;

    use super::GptqProblem;
    use crate::gptq_error::GptqError;

    fn two_column_rows(values: Vec<f32>) -> WeightRows {
        WeightRows::of_whole_rows(values, NonZeroUsize::new(2).unwrap()).unwrap()
    }

    #[test]
    fn columns_are_ordered_by_ascending_diagonal_with_ties_by_descending_column() {
        let problem = GptqProblem::of_upper_triangle_of_square_hessian(
            &[4.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0],
            NonZeroUsize::new(3).unwrap(),
        )
        .unwrap();

        assert_eq!(problem.column_of_each_position, [1, 2, 0]);
    }

    #[test]
    fn dead_column_gets_a_unit_diagonal_and_a_zero_weight() {
        let problem = GptqProblem::of_upper_triangle_of_square_hessian(
            &[0.0, 0.0, 0.0, 3.0],
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();

        assert_eq!(
            (
                problem.diagonal_is_zero_at_each_position.clone(),
                problem
                    .act_order_column_major_weights(&two_column_rows(vec![5.0, 7.0, 6.0, 8.0]))
                    .unwrap()
                    .values()
                    .to_vec()
            ),
            (vec![true, false], vec![0.0, 0.0, 7.0, 8.0])
        );
    }

    #[test]
    fn hessian_is_permuted_with_one_percent_of_its_mean_diagonal_added_to_it() {
        assert_eq!(
            GptqProblem::of_upper_triangle_of_square_hessian(
                &[300.0, 7.0, 7.0, 100.0],
                NonZeroUsize::new(2).unwrap()
            )
            .unwrap()
            .damped_permuted_upper_hessian,
            [102.0, 7.0, 0.0, 302.0]
        );
    }

    #[test]
    fn hessian_that_is_not_the_square_of_the_columns_is_rejected() {
        assert!(matches!(
            GptqProblem::of_upper_triangle_of_square_hessian(
                &[1.0; 3],
                NonZeroUsize::new(2).unwrap()
            ),
            Err(GptqError::HessianNotSquareOfColumns {
                element_count: 3,
                column_count: 2
            })
        ));
    }

    #[test]
    fn lower_triangle_of_the_hessian_is_never_read() {
        assert_eq!(
            GptqProblem::of_upper_triangle_of_square_hessian(
                &[300.0, 7.0, f32::NAN, 100.0],
                NonZeroUsize::new(2).unwrap()
            )
            .unwrap()
            .damped_permuted_upper_hessian,
            [102.0, 7.0, 0.0, 302.0]
        );
    }

    #[test]
    fn non_finite_hessian_element_is_rejected() {
        assert!(matches!(
            GptqProblem::of_upper_triangle_of_square_hessian(
                &[1.0, f32::NAN, 0.0, 1.0],
                NonZeroUsize::new(2).unwrap()
            ),
            Err(GptqError::NonFiniteHessianElement { row: 0, column: 1 })
        ));
    }

    #[test]
    fn non_finite_weight_is_rejected() {
        assert!(matches!(
            GptqProblem::of_upper_triangle_of_square_hessian(
                &[1.0, 0.0, 0.0, 1.0],
                NonZeroUsize::new(2).unwrap()
            )
            .unwrap()
            .act_order_column_major_weights(&two_column_rows(vec![1.0, f32::INFINITY])),
            Err(GptqError::NonFiniteWeight { weight_index: 1 })
        ));
    }

    #[test]
    fn weights_are_laid_out_by_position_then_row() {
        assert_eq!(
            GptqProblem::of_upper_triangle_of_square_hessian(
                &[4.0, 0.0, 0.0, 2.0],
                NonZeroUsize::new(2).unwrap()
            )
            .unwrap()
            .act_order_column_major_weights(&two_column_rows(vec![1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .values(),
            [2.0, 4.0, 1.0, 3.0]
        );
    }

    #[test]
    fn weights_of_another_column_count_than_the_hessian_are_rejected() {
        assert!(matches!(
            GptqProblem::of_upper_triangle_of_square_hessian(
                &[1.0, 0.0, 0.0, 1.0],
                NonZeroUsize::new(2).unwrap()
            )
            .unwrap()
            .act_order_column_major_weights(
                &WeightRows::of_whole_rows(vec![1.0; 3], NonZeroUsize::new(3).unwrap()).unwrap()
            ),
            Err(GptqError::WeightColumnsDifferFromHessian {
                weight_column_count: 3,
                hessian_column_count: 2
            })
        ));
    }
}
