use std::iter;
use std::num::NonZeroU32;

use crate::delta_rule_chunk_row::DeltaRuleChunkRow;
use crate::delta_rule_replay_token::DeltaRuleReplayToken;
use crate::delta_rule_row_coefficients::DeltaRuleRowCoefficients;
use crate::float_rounding_model::FloatRoundingModel;
use crate::split_bf16_mma_dot_rounding::SplitBf16MmaDotRounding;
use crate::value_with_error_bound::ValueWithErrorBound;

/// The deltas and outputs of a chunk row: low × high, high × low and high × high chained onto the accumulator
/// (`accumulate_split_a_and_b` in `delta_rule_tensor_core_chunk.cuh`).
const DELTA_AND_OUTPUT_DOT_ROUNDING: SplitBf16MmaDotRounding = SplitBf16MmaDotRounding {
    split_operands: 2,
    chained_instructions: 3,
    chain_additions: 0,
};

/// The state update: the low, then the high parts of the decayed deltas times the exact BF16 keys, from the decayed state
/// (`advance_warp_state` in `delta_rule_tensor_core_chunk.cuh`).
const STATE_UPDATE_DOT_ROUNDING: SplitBf16MmaDotRounding = SplitBf16MmaDotRounding {
    split_operands: 1,
    chained_instructions: 2,
    chain_additions: 0,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleReplay {
    pub tokens_per_chunk: NonZeroU32,
    pub key_dot_rounding_depth: u32,
    pub state_projection_dot_rounding: SplitBf16MmaDotRounding,
    pub value_dimension: usize,
}

impl DeltaRuleReplay {
    #[must_use]
    pub fn chunked_outputs(
        &self,
        tokens: &[DeltaRuleReplayToken],
    ) -> Vec<Vec<ValueWithErrorBound>> {
        let model = FloatRoundingModel::cuda_f32();
        let mut state = self.zeroed_state(tokens);
        let mut rows: Vec<DeltaRuleChunkRow> = Vec::new();

        tokens
            .iter()
            .map(|token| {
                let row = token.position % self.tokens_per_chunk;

                if row == 0 {
                    rows.clear();
                }

                let coefficients = self.row_coefficients(model, &rows, token);
                let residual_weights = Self::row_residual_weights(model, &rows, &coefficients);
                let residuals = self.row_residuals(model, &state, token, &coefficients);
                let deltas = Self::row_deltas(model, &rows, &residual_weights, &residuals);
                let outputs = self.row_outputs(model, &state, &rows, token, &coefficients, &deltas);

                rows.push(DeltaRuleChunkRow {
                    key: token.key.clone(),
                    log_decay_since_chunk_start: coefficients.log_decay_since_chunk_start,
                    residual_weights,
                    residuals,
                    deltas,
                });

                if row.saturating_add(1) == self.tokens_per_chunk.get() {
                    Self::advance_state_past_chunk(model, &mut state, &rows, &coefficients);
                }

                outputs
            })
            .collect()
    }

    #[must_use]
    pub fn recurrent_outputs(
        &self,
        tokens: &[DeltaRuleReplayToken],
    ) -> Vec<Vec<ValueWithErrorBound>> {
        let model = FloatRoundingModel::host_f64();
        let mut state = self.zeroed_state(tokens);

        tokens
            .iter()
            .map(
                |DeltaRuleReplayToken {
                     key,
                     query,
                     value,
                     log_decay,
                     beta,
                     ..
                 }| {
                    let decay = model.exponential(*log_decay);

                    state
                        .iter_mut()
                        .zip(value)
                        .map(|(column_state, &value)| {
                            for cell in column_state.iter_mut() {
                                *cell = model.product(decay, *cell);
                            }

                            let delta = model.product(
                                *beta,
                                model.difference(
                                    value,
                                    model.dot(column_state, key, self.key_dot_rounding_depth),
                                ),
                            );

                            for (cell, &key_element) in column_state.iter_mut().zip(key) {
                                *cell = model.fused_multiply_add(key_element, delta, *cell);
                            }

                            model.dot(column_state, query, self.key_dot_rounding_depth)
                        })
                        .collect()
                },
            )
            .collect()
    }

    fn advance_state_past_chunk(
        model: FloatRoundingModel,
        state: &mut [Vec<ValueWithErrorBound>],
        rows: &[DeltaRuleChunkRow],
        &DeltaRuleRowCoefficients {
            decay_since_chunk_start,
            ref decays_since_earlier_rows,
            ..
        }: &DeltaRuleRowCoefficients,
    ) {
        let decayed_delta_rows: Vec<Vec<ValueWithErrorBound>> = rows
            .iter()
            .zip(decays_since_earlier_rows)
            .map(|(DeltaRuleChunkRow { deltas, .. }, &chunk_end_decay)| {
                deltas
                    .iter()
                    .map(|&delta| model.product(chunk_end_decay, delta))
                    .collect()
            })
            .collect();
        let decayed_delta_columns =
            Self::transposed_to_columns(decayed_delta_rows.iter().map(Vec::as_slice), state.len());
        let key_columns = Self::transposed_to_columns(
            rows.iter()
                .map(|DeltaRuleChunkRow { key, .. }| key.as_slice()),
            state.first().map_or(0, Vec::len),
        );

        for (column_state, decayed_deltas) in state.iter_mut().zip(&decayed_delta_columns) {
            for (cell, keys) in column_state.iter_mut().zip(&key_columns) {
                *cell = model.split_bf16_mma_dot(
                    model.product(decay_since_chunk_start, *cell),
                    decayed_deltas,
                    keys,
                    STATE_UPDATE_DOT_ROUNDING,
                );
            }
        }
    }

    fn row_coefficients(
        &self,
        model: FloatRoundingModel,
        rows: &[DeltaRuleChunkRow],
        DeltaRuleReplayToken {
            key,
            query,
            log_decay,
            beta,
            ..
        }: &DeltaRuleReplayToken,
    ) -> DeltaRuleRowCoefficients {
        let chunk_start_sum = ValueWithErrorBound::exact(0.0);
        let log_decay_since_chunk_start = model.sum(
            rows.last().map_or(
                chunk_start_sum,
                |DeltaRuleChunkRow {
                     log_decay_since_chunk_start,
                     ..
                 }| *log_decay_since_chunk_start,
            ),
            *log_decay,
        );
        let decays_since_earlier_rows: Vec<ValueWithErrorBound> = rows
            .iter()
            .map(
                |DeltaRuleChunkRow {
                     log_decay_since_chunk_start,
                     ..
                 }| *log_decay_since_chunk_start,
            )
            .chain(iter::once(log_decay_since_chunk_start))
            .map(|earlier_sum| {
                model.exponential(model.difference(log_decay_since_chunk_start, earlier_sum))
            })
            .collect();
        let dot = |left: &[ValueWithErrorBound], right: &[ValueWithErrorBound]| {
            model.dot(left, right, self.key_dot_rounding_depth)
        };

        DeltaRuleRowCoefficients {
            log_decay_since_chunk_start,
            decay_since_chunk_start: model.exponential(log_decay_since_chunk_start),
            key_coefficients: rows
                .iter()
                .zip(&decays_since_earlier_rows)
                .map(
                    |(
                        DeltaRuleChunkRow {
                            key: earlier_key, ..
                        },
                        &decay_ratio,
                    )| {
                        model.product(model.product(*beta, decay_ratio), dot(key, earlier_key))
                    },
                )
                .collect(),
            query_coefficients: rows
                .iter()
                .map(
                    |DeltaRuleChunkRow {
                         key: earlier_key, ..
                     }| earlier_key.as_slice(),
                )
                .chain(iter::once(key.as_slice()))
                .zip(&decays_since_earlier_rows)
                .map(|(earlier_key, &decay_ratio)| {
                    model.product(decay_ratio, dot(query, earlier_key))
                })
                .collect(),
            decays_since_earlier_rows,
        }
    }

    fn row_deltas(
        model: FloatRoundingModel,
        rows: &[DeltaRuleChunkRow],
        residual_weights: &[ValueWithErrorBound],
        residuals: &[ValueWithErrorBound],
    ) -> Vec<ValueWithErrorBound> {
        Self::transposed_to_columns(
            rows.iter()
                .map(|DeltaRuleChunkRow { residuals, .. }| residuals.as_slice())
                .chain(iter::once(residuals)),
            residuals.len(),
        )
        .iter()
        .map(|column_residuals| {
            model.split_bf16_mma_dot(
                ValueWithErrorBound::exact(0.0),
                residual_weights,
                column_residuals,
                DELTA_AND_OUTPUT_DOT_ROUNDING,
            )
        })
        .collect()
    }

    fn row_outputs(
        &self,
        model: FloatRoundingModel,
        state: &[Vec<ValueWithErrorBound>],
        rows: &[DeltaRuleChunkRow],
        DeltaRuleReplayToken { query, .. }: &DeltaRuleReplayToken,
        DeltaRuleRowCoefficients {
            decay_since_chunk_start,
            query_coefficients,
            ..
        }: &DeltaRuleRowCoefficients,
        deltas: &[ValueWithErrorBound],
    ) -> Vec<ValueWithErrorBound> {
        state
            .iter()
            .zip(&Self::transposed_to_columns(
                rows.iter()
                    .map(|DeltaRuleChunkRow { deltas, .. }| deltas.as_slice())
                    .chain(iter::once(deltas)),
                deltas.len(),
            ))
            .map(|(column_state, column_deltas)| {
                model.split_bf16_mma_dot(
                    model.product(
                        *decay_since_chunk_start,
                        model.split_bf16_mma_dot(
                            ValueWithErrorBound::exact(0.0),
                            column_state,
                            query,
                            self.state_projection_dot_rounding,
                        ),
                    ),
                    query_coefficients,
                    column_deltas,
                    DELTA_AND_OUTPUT_DOT_ROUNDING,
                )
            })
            .collect()
    }

    /// Row r of T = (I + KC)⁻¹, KC the chunk's key coefficients below the diagonal, by forward substitution, each entry's correction an FMA chain over the earlier rows in ascending order;
    /// an earlier row holds no entry past its own column, an exact zero whose FMA leaves the chain unchanged
    /// (`derive_residual_weights_of_new_rows` in `delta_rule_chunk_coefficient_derivation.cuh`).
    fn row_residual_weights(
        model: FloatRoundingModel,
        rows: &[DeltaRuleChunkRow],
        DeltaRuleRowCoefficients {
            key_coefficients, ..
        }: &DeltaRuleRowCoefficients,
    ) -> Vec<ValueWithErrorBound> {
        (0..=rows.len())
            .map(|column| {
                let correction = rows
                    .iter()
                    .zip(key_coefficients)
                    .filter_map(
                        |(
                            DeltaRuleChunkRow {
                                residual_weights, ..
                            },
                            &key_coefficient,
                        )| {
                            residual_weights
                                .get(column)
                                .map(|&weight| (key_coefficient, weight))
                        },
                    )
                    .fold(
                        ValueWithErrorBound::exact(0.0),
                        |correction, (key_coefficient, weight)| {
                            model.fused_multiply_add(key_coefficient, weight, correction)
                        },
                    );

                model.difference(
                    ValueWithErrorBound::exact(if column == rows.len() { 1.0 } else { 0.0 }),
                    correction,
                )
            })
            .collect()
    }

    fn row_residuals(
        &self,
        model: FloatRoundingModel,
        state: &[Vec<ValueWithErrorBound>],
        DeltaRuleReplayToken {
            key, value, beta, ..
        }: &DeltaRuleReplayToken,
        DeltaRuleRowCoefficients {
            decay_since_chunk_start,
            ..
        }: &DeltaRuleRowCoefficients,
    ) -> Vec<ValueWithErrorBound> {
        state
            .iter()
            .zip(value)
            .map(|(column_state, &value)| {
                let projected_key = model.split_bf16_mma_dot(
                    ValueWithErrorBound::exact(0.0),
                    column_state,
                    key,
                    self.state_projection_dot_rounding,
                );

                model.product(
                    *beta,
                    model.difference(
                        value,
                        model.product(*decay_since_chunk_start, projected_key),
                    ),
                )
            })
            .collect()
    }

    fn transposed_to_columns<'rows>(
        rows: impl Iterator<Item = &'rows [ValueWithErrorBound]>,
        column_count: usize,
    ) -> Vec<Vec<ValueWithErrorBound>> {
        let mut columns = vec![Vec::new(); column_count];

        for row in rows {
            for (column, &element) in columns.iter_mut().zip(row) {
                column.push(element);
            }
        }

        columns
    }

    fn zeroed_state(&self, tokens: &[DeltaRuleReplayToken]) -> Vec<Vec<ValueWithErrorBound>> {
        let key_dimension = tokens
            .first()
            .map_or(0, |DeltaRuleReplayToken { key, .. }| key.len());

        vec![vec![ValueWithErrorBound::exact(0.0); key_dimension]; self.value_dimension]
    }
}
