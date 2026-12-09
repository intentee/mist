use std::cmp::Ordering;
use std::num::NonZeroUsize;

use mist_gptq_hessian_conditioning::constants::CHOLESKY_BLOCK_COLUMNS;

use crate::reference_gptq_error::ReferenceGptqError;

#[derive(Clone, Debug)]
pub struct ReferenceMatrix<TElement> {
    pub elements: Vec<TElement>,
    pub column_count: NonZeroUsize,
}

impl<TElement: Copy> ReferenceMatrix<TElement> {
    /// # Errors
    ///
    /// Returns [`ReferenceGptqError::ElementOutsideMatrix`] when the row or column lies outside the matrix.
    pub fn element(&self, row: usize, column: usize) -> Result<TElement, ReferenceGptqError> {
        self.offset(row, column).and_then(|offset| {
            self.elements
                .get(offset)
                .copied()
                .ok_or(ReferenceGptqError::ElementOutsideMatrix { row, column })
        })
    }

    /// # Errors
    ///
    /// Returns [`ReferenceGptqError::ElementOutsideMatrix`] when the row or column lies outside the matrix.
    pub fn set_element(
        &mut self,
        row: usize,
        column: usize,
        value: TElement,
    ) -> Result<(), ReferenceGptqError> {
        self.offset(row, column).and_then(|offset| {
            self.elements
                .get_mut(offset)
                .map(|element| *element = value)
                .ok_or(ReferenceGptqError::ElementOutsideMatrix { row, column })
        })
    }

    fn offset(&self, row: usize, column: usize) -> Result<usize, ReferenceGptqError> {
        (column < self.column_count.get())
            .then(|| row.checked_mul(self.column_count.get()))
            .flatten()
            .and_then(|row_offset| row_offset.checked_add(column))
            .ok_or(ReferenceGptqError::ElementOutsideMatrix { row, column })
    }
}

impl ReferenceMatrix<f32> {
    /// # Errors
    ///
    /// Returns [`ReferenceGptqError::HessianNotPositiveDefinite`] naming the column of the first pivot that is not positive.
    pub fn factor_upper_cholesky(
        &mut self,
        pivot_columns: &[usize],
    ) -> Result<(), ReferenceGptqError> {
        let width = self.column_count.get();
        let block_columns = usize::from(CHOLESKY_BLOCK_COLUMNS.get());

        (0..width)
            .step_by(block_columns)
            .try_for_each(|block_start| {
                let block_end = block_start.saturating_add(block_columns).min(width);

                self.factor_diagonal_block(block_start, block_end, pivot_columns)
                    .and_then(|()| self.solve_panel(block_start, block_end))
                    .and_then(|()| self.update_trailing_rows(block_start, block_end))
            })
    }

    fn element_after_block_elimination(
        &self,
        block_start: usize,
        row: usize,
        column: usize,
    ) -> Result<f32, ReferenceGptqError> {
        (block_start..row).try_fold(self.element(row, column)?, |value, earlier_row| {
            Ok((-self.element(earlier_row, row)?)
                .mul_add(self.element(earlier_row, column)?, value))
        })
    }

    fn factor_diagonal_block(
        &mut self,
        block_start: usize,
        block_end: usize,
        pivot_columns: &[usize],
    ) -> Result<(), ReferenceGptqError> {
        (block_start..block_end).try_for_each(|row| {
            let row_values = (row..block_end)
                .map(|column| self.element_after_block_elimination(block_start, row, column))
                .collect::<Result<Vec<f32>, ReferenceGptqError>>()?;
            let pivot = row_values
                .first()
                .copied()
                .ok_or(ReferenceGptqError::PositionOutsideColumns { position: row })?;

            if pivot.partial_cmp(&0.0) != Some(Ordering::Greater) {
                return Err(ReferenceGptqError::HessianNotPositiveDefinite {
                    column: pivot_columns
                        .get(row)
                        .copied()
                        .ok_or(ReferenceGptqError::PositionOutsideColumns { position: row })?,
                });
            }

            let factor = pivot.sqrt();

            (row..block_end)
                .zip(row_values)
                .try_for_each(|(column, value)| {
                    self.set_element(
                        row,
                        column,
                        if column == row {
                            factor
                        } else {
                            value / factor
                        },
                    )
                })
        })
    }

    fn solve_panel(
        &mut self,
        block_start: usize,
        block_end: usize,
    ) -> Result<(), ReferenceGptqError> {
        (block_end..self.column_count.get()).try_for_each(|column| {
            (block_start..block_end).try_for_each(|row| {
                let value = self.element_after_block_elimination(block_start, row, column)?
                    / self.element(row, row)?;

                self.set_element(row, column, value)
            })
        })
    }

    fn update_trailing_rows(
        &mut self,
        block_start: usize,
        block_end: usize,
    ) -> Result<(), ReferenceGptqError> {
        let width = self.column_count.get();

        (block_end..width).try_for_each(|row| {
            (row..width).try_for_each(|column| {
                let value = (block_start..block_end).try_fold(
                    self.element(row, column)?,
                    |value, panel_row| {
                        Ok::<f32, ReferenceGptqError>(
                            (-self.element(panel_row, row)?)
                                .mul_add(self.element(panel_row, column)?, value),
                        )
                    },
                )?;

                self.set_element(row, column, value)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::ReferenceMatrix;
    use crate::reference_gptq_error::ReferenceGptqError;

    #[test]
    fn small_matrix_factors_into_its_upper_cholesky_factor() {
        let mut matrix = ReferenceMatrix {
            elements: vec![4.0, 2.0, 2.0, 2.0, 5.0, 3.0, 2.0, 3.0, 6.0],
            column_count: NonZeroUsize::new(3).unwrap(),
        };

        matrix.factor_upper_cholesky(&[0, 1, 2]).unwrap();

        assert_eq!(
            [0, 1, 2, 4, 5, 8].map(|index: usize| matrix.elements.get(index).copied().unwrap()),
            [2.0, 1.0, 1.0, 2.0, 1.0, 2.0]
        );
    }

    #[test]
    fn indefinite_matrix_names_its_failing_pivot_column() {
        assert!(matches!(
            ReferenceMatrix {
                elements: vec![1.0, 2.0, 2.0, 1.0],
                column_count: NonZeroUsize::new(2).unwrap(),
            }
            .factor_upper_cholesky(&[7, 9]),
            Err(ReferenceGptqError::HessianNotPositiveDefinite { column: 9 })
        ));
    }
}
