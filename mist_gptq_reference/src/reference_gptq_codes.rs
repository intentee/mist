use mist_gptq_hessian_conditioning::act_order_column_major_weights::ActOrderColumnMajorWeights;
use mist_gptq_hessian_conditioning::constants::GPTQ_BLOCK_COLUMNS;
use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;

use crate::reference_gptq_error::ReferenceGptqError;
use crate::reference_matrix::ReferenceMatrix;

struct ReferenceSweep<'problem> {
    problem: &'problem GptqProblem,
    grid: &'problem WeightQuantizationGrid<'problem>,
    factor: ReferenceMatrix<f32>,
    unswept_weights_and_swept_errors: ReferenceMatrix<f32>,
    pending_updates: ReferenceMatrix<f32>,
    codes: ReferenceMatrix<u8>,
}

impl ReferenceSweep<'_> {
    fn accumulate_pending_updates(
        &mut self,
        block_start: usize,
        block_end: usize,
    ) -> Result<(), ReferenceGptqError> {
        (0..block_start).try_for_each(|position| {
            (0..self.unswept_weights_and_swept_errors.column_count.get()).try_for_each(|row| {
                let pending_update = (block_start..block_end).try_fold(
                    self.pending_updates.element(position, row)?,
                    |pending_update, block_position| {
                        Ok::<f32, ReferenceGptqError>(
                            self.factor.element(position, block_position)?.mul_add(
                                self.unswept_weights_and_swept_errors
                                    .element(block_position, row)?,
                                pending_update,
                            ),
                        )
                    },
                )?;

                self.pending_updates
                    .set_element(position, row, pending_update)
            })
        })
    }

    fn sweep_block(
        &mut self,
        block_start: usize,
        block_end: usize,
    ) -> Result<(), ReferenceGptqError> {
        (block_start..block_end).rev().try_for_each(|position| {
            let column = self
                .problem
                .column_of_each_position
                .get(position)
                .copied()
                .ok_or(ReferenceGptqError::PositionOutsideColumns { position })?;
            let diagonal = self.factor.element(position, position)?;

            (0..self.unswept_weights_and_swept_errors.column_count.get()).try_for_each(|row| {
                let pending_update = (position.saturating_add(1)..block_end).try_fold(
                    self.pending_updates.element(position, row)?,
                    |pending_update, later_position| {
                        Ok::<f32, ReferenceGptqError>(
                            self.factor.element(position, later_position)?.mul_add(
                                self.unswept_weights_and_swept_errors
                                    .element(later_position, row)?,
                                pending_update,
                            ),
                        )
                    },
                )?;
                let weight = self
                    .unswept_weights_and_swept_errors
                    .element(position, row)?;
                let quantized = self
                    .grid
                    .quantized(row, column, weight + pending_update / diagonal)
                    .ok_or(ReferenceGptqError::WeightNotQuantizableOnGrid { row, column })?;

                self.unswept_weights_and_swept_errors
                    .set_element(position, row, weight - quantized.dequantized_value)
                    .and_then(|()| self.codes.set_element(row, column, quantized.code))
            })
        })
    }
}

/// # Errors
///
/// Returns the [`ReferenceGptqError`] of weights with another column count than the Hessian, of a Hessian that is not positive definite after damping, or of a grid without a weight of the rows.
pub fn reference_gptq_codes(
    problem: &GptqProblem,
    act_order_column_major_weights: &ActOrderColumnMajorWeights,
    grid: &WeightQuantizationGrid<'_>,
) -> Result<Vec<u8>, ReferenceGptqError> {
    let width = problem.column_count.get();
    let weight_column_count = act_order_column_major_weights.input_column_count().get();

    if weight_column_count != width {
        return Err(ReferenceGptqError::WeightColumnsDifferFromHessian {
            weight_column_count,
            hessian_column_count: width,
        });
    }

    let block_columns = usize::from(GPTQ_BLOCK_COLUMNS.get());
    let row_count = act_order_column_major_weights.output_row_count();
    let weights = act_order_column_major_weights.values();
    let mut factor = ReferenceMatrix {
        elements: problem.damped_permuted_upper_hessian.clone(),
        column_count: problem.column_count,
    };

    factor.factor_upper_cholesky(&problem.column_of_each_position)?;

    let mut sweep = ReferenceSweep {
        problem,
        grid,
        factor,
        unswept_weights_and_swept_errors: ReferenceMatrix {
            elements: weights.to_vec(),
            column_count: row_count,
        },
        pending_updates: ReferenceMatrix {
            elements: vec![0.0; weights.len()],
            column_count: row_count,
        },
        codes: ReferenceMatrix {
            elements: vec![0; weights.len()],
            column_count: problem.column_count,
        },
    };

    (0..width)
        .step_by(block_columns)
        .rev()
        .try_for_each(|block_start| {
            let block_end = block_start.saturating_add(block_columns).min(width);

            sweep
                .sweep_block(block_start, block_end)
                .and_then(|()| sweep.accumulate_pending_updates(block_start, block_end))
        })
        .map(|()| sweep.codes.elements)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_dtype::dtype::Dtype;
    use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
    use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
    use mist_fp8_e4m3_channel_scales::fp8_e4m3_channel_scales::Fp8E4m3ChannelScales;
    use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;
    use mist_weight_quantization_grid::weight_rows::WeightRows;

    use super::reference_gptq_codes;
    use crate::correlated_gptq_case::CorrelatedGptqCase;
    use crate::reference_gptq_error::ReferenceGptqError;

    const CORRELATED_COLUMNS: usize = 160;

    fn rows(values: &[f32], column_count: usize) -> WeightRows {
        WeightRows::of_whole_rows(values.to_vec(), NonZeroUsize::new(column_count).unwrap())
            .unwrap()
    }

    fn gptq_codes(
        weights: &[f32],
        hessian: &[f32],
        column_count: usize,
        scales: &Fp8E4m3ChannelScales,
    ) -> Result<Vec<u8>, ReferenceGptqError> {
        let problem = GptqProblem::of_upper_triangle_of_square_hessian(
            hessian,
            NonZeroUsize::new(column_count).unwrap(),
        )
        .unwrap();

        reference_gptq_codes(
            &problem,
            &problem
                .act_order_column_major_weights(&rows(weights, column_count))
                .unwrap(),
            &scales.grid(),
        )
    }

    fn dequantized(scales: &Fp8E4m3ChannelScales, codes: &[u8]) -> Vec<f32> {
        codes
            .as_chunks::<CORRELATED_COLUMNS>()
            .0
            .iter()
            .zip(Bf16Dtype.decode_to_f32(&scales.scale_bytes()).unwrap())
            .flat_map(|(row_codes, scale)| {
                row_codes
                    .iter()
                    .map(move |&code| F8E4m3Dtype::value_of_code(code) * scale)
            })
            .collect()
    }

    fn nearest_codes(
        scales: &Fp8E4m3ChannelScales,
        weights: &[f32],
        column_count: usize,
    ) -> Vec<u8> {
        let grid = scales.grid();

        weights
            .chunks_exact(column_count)
            .enumerate()
            .flat_map(|(row, row_weights)| {
                row_weights
                    .iter()
                    .enumerate()
                    .map(move |(column, &weight)| grid.quantized(row, column, weight).unwrap().code)
            })
            .collect()
    }

    fn output_error(
        CorrelatedGptqCase {
            samples, weights, ..
        }: &CorrelatedGptqCase,
        dequantized: &[f32],
    ) -> f32 {
        samples
            .as_chunks::<CORRELATED_COLUMNS>()
            .0
            .iter()
            .map(|sample| {
                weights
                    .as_chunks::<CORRELATED_COLUMNS>()
                    .0
                    .iter()
                    .zip(dequantized.as_chunks::<CORRELATED_COLUMNS>().0.iter())
                    .map(|(weight_row, dequantized_row)| {
                        weight_row
                            .iter()
                            .zip(dequantized_row)
                            .zip(sample)
                            .map(|((weight, dequantized), input)| (weight - dequantized) * input)
                            .sum::<f32>()
                            .powi(2)
                    })
                    .sum::<f32>()
            })
            .sum()
    }

    #[test]
    fn correlated_inputs_leave_less_output_error_than_rounding_to_nearest() {
        let case = CorrelatedGptqCase::generated(
            17,
            12,
            NonZeroUsize::new(CORRELATED_COLUMNS).unwrap(),
            600,
        );
        let scales = Fp8E4m3ChannelScales::of_rows(&rows(&case.weights, CORRELATED_COLUMNS));
        let codes = gptq_codes(&case.weights, &case.hessian, CORRELATED_COLUMNS, &scales).unwrap();

        assert!(
            output_error(&case, &dequantized(&scales, &codes))
                < output_error(
                    &case,
                    &dequantized(
                        &scales,
                        &nearest_codes(&scales, &case.weights, CORRELATED_COLUMNS)
                    )
                )
        );
    }

    #[test]
    fn diagonal_hessian_rounds_every_weight_to_its_nearest_code() {
        let weights = [0.3, -0.7, 0.11, 0.05];
        let scales = Fp8E4m3ChannelScales::of_rows(&rows(&weights, 2));

        assert_eq!(
            gptq_codes(&weights, &[2.0, 0.0, 0.0, 3.0], 2, &scales).unwrap(),
            nearest_codes(&scales, &weights, 2)
        );
    }

    #[test]
    fn weights_of_another_column_count_than_the_hessian_are_rejected() {
        let one_column_weights =
            GptqProblem::of_upper_triangle_of_square_hessian(&[1.0], NonZeroUsize::MIN)
                .unwrap()
                .act_order_column_major_weights(&rows(&[1.0, 1.0], 1))
                .unwrap();
        let scales = Fp8E4m3ChannelScales::of_rows(&rows(&[1.0, 1.0], 2));

        assert!(matches!(
            reference_gptq_codes(
                &GptqProblem::of_upper_triangle_of_square_hessian(
                    &[1.0, 0.0, 0.0, 1.0],
                    NonZeroUsize::new(2).unwrap()
                )
                .unwrap(),
                &one_column_weights,
                &scales.grid()
            ),
            Err(ReferenceGptqError::WeightColumnsDifferFromHessian {
                weight_column_count: 1,
                hessian_column_count: 2
            })
        ));
    }

    #[test]
    fn grid_without_a_weight_of_the_rows_is_reported() {
        let scales = Fp8E4m3ChannelScales::of_rows(&rows(&[1.0, 1.0], 2));

        assert!(matches!(
            gptq_codes(&[1.0; 4], &[1.0, 0.0, 0.0, 1.0], 2, &scales),
            Err(ReferenceGptqError::WeightNotQuantizableOnGrid { row: 1, .. })
        ));
    }
}
