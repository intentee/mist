use mist_f64_vector_math::sigmoid::sigmoid;

use crate::dense_matrix::DenseMatrix;
use crate::grouped_query_attention::GroupedQueryAttention;

#[derive(Clone, Debug, PartialEq)]
pub struct GatedFullAttention {
    pub q_proj: DenseMatrix,
    pub o_proj: DenseMatrix,
    pub attention: GroupedQueryAttention,
}

impl GatedFullAttention {
    #[must_use]
    pub fn mix_sequence(&self, hidden_states: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let query_and_gate_width = self.attention.heads.head_dimension.saturating_mul(2);
        let queries_and_gates: Vec<Vec<f64>> = hidden_states
            .iter()
            .map(|hidden| self.q_proj.multiply_vector(hidden))
            .collect();
        let queries: Vec<Vec<f64>> = queries_and_gates
            .iter()
            .map(|query_and_gate| {
                query_and_gate
                    .chunks_exact(query_and_gate_width)
                    .flat_map(|head| {
                        head.split_at_checked(self.attention.heads.head_dimension)
                            .map_or(&[][..], |(query, _)| query)
                    })
                    .copied()
                    .collect()
            })
            .collect();

        self.attention
            .attend_sequence(hidden_states, &queries)
            .iter()
            .zip(&queries_and_gates)
            .map(|(outputs, query_and_gate)| {
                let gated_outputs: Vec<f64> = outputs
                    .iter()
                    .zip(
                        query_and_gate
                            .chunks_exact(query_and_gate_width)
                            .flat_map(|head| {
                                head.split_at_checked(self.attention.heads.head_dimension)
                                    .map_or(&[][..], |(_, gate)| gate)
                            }),
                    )
                    .map(|(output, gate)| output * sigmoid(*gate))
                    .collect();

                self.o_proj.multiply_vector(&gated_outputs)
            })
            .collect()
    }
}
