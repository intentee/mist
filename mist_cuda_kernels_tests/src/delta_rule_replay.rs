use std::iter;
use std::num::NonZeroU32;

use crate::delta_rule_chunk_row::DeltaRuleChunkRow;
use crate::delta_rule_replay_token::DeltaRuleReplayToken;
use crate::delta_rule_row_coefficients::DeltaRuleRowCoefficients;
use crate::float_rounding_model::FloatRoundingModel;
use crate::value_with_error_bound::ValueWithErrorBound;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleReplay {
    pub tokens_per_chunk: NonZeroU32,
    pub key_dot_rounding_depth: u32,
    pub state_projection_rounding_depth: u32,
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
                let deltas = self.row_deltas(model, &state, &rows, token, &coefficients);
                let outputs = self.row_outputs(model, &state, &rows, token, &coefficients, &deltas);

                rows.push(DeltaRuleChunkRow {
                    key: token.key.clone(),
                    log_decay_since_chunk_start: coefficients.log_decay_since_chunk_start,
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
        for cell in state.iter_mut().flatten() {
            *cell = model.product(decay_since_chunk_start, *cell);
        }

        for (DeltaRuleChunkRow { key, deltas, .. }, &chunk_end_decay) in
            rows.iter().zip(decays_since_earlier_rows)
        {
            for (column_state, &delta) in state.iter_mut().zip(deltas) {
                let decayed_delta = model.product(chunk_end_decay, delta);

                for (cell, &key_element) in column_state.iter_mut().zip(key) {
                    *cell = model.fused_multiply_add(key_element, decayed_delta, *cell);
                }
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
        &self,
        model: FloatRoundingModel,
        state: &[Vec<ValueWithErrorBound>],
        rows: &[DeltaRuleChunkRow],
        DeltaRuleReplayToken {
            key, value, beta, ..
        }: &DeltaRuleReplayToken,
        DeltaRuleRowCoefficients {
            decay_since_chunk_start,
            key_coefficients,
            ..
        }: &DeltaRuleRowCoefficients,
    ) -> Vec<ValueWithErrorBound> {
        let mut deltas: Vec<ValueWithErrorBound> = state
            .iter()
            .zip(value)
            .map(|(column_state, &value)| {
                let projected_key =
                    model.dot(column_state, key, self.state_projection_rounding_depth);

                model.product(
                    *beta,
                    model.difference(
                        value,
                        model.product(*decay_since_chunk_start, projected_key),
                    ),
                )
            })
            .collect();

        for (
            DeltaRuleChunkRow {
                deltas: earlier_deltas,
                ..
            },
            &key_coefficient,
        ) in rows.iter().zip(key_coefficients)
        {
            for (delta, &earlier_delta) in deltas.iter_mut().zip(earlier_deltas) {
                *delta = model.fused_multiply_add(key_coefficient.negated(), earlier_delta, *delta);
            }
        }

        deltas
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
        let mut outputs: Vec<ValueWithErrorBound> = state
            .iter()
            .map(|column_state| {
                model.product(
                    *decay_since_chunk_start,
                    model.dot(column_state, query, self.state_projection_rounding_depth),
                )
            })
            .collect();

        for (row_deltas, &query_coefficient) in rows
            .iter()
            .map(|DeltaRuleChunkRow { deltas, .. }| deltas.as_slice())
            .chain(iter::once(deltas))
            .zip(query_coefficients)
        {
            for (output, &delta) in outputs.iter_mut().zip(row_deltas) {
                *output = model.fused_multiply_add(query_coefficient, delta, *output);
            }
        }

        outputs
    }

    fn zeroed_state(&self, tokens: &[DeltaRuleReplayToken]) -> Vec<Vec<ValueWithErrorBound>> {
        let key_dimension = tokens
            .first()
            .map_or(0, |DeltaRuleReplayToken { key, .. }| key.len());

        vec![vec![ValueWithErrorBound::exact(0.0); key_dimension]; self.value_dimension]
    }
}
