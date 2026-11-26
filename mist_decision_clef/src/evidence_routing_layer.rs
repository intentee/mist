use mist_vector_operations::elementwise_sum::elementwise_sum;
use mist_vector_operations::layer_norm::LayerNorm;

use crate::clef_feedforward::ClefFeedforward;
use crate::multi_head_attention::MultiHeadAttention;

pub struct EvidenceRoutingLayer {
    pub query_norm: LayerNorm,
    pub memory_norm: LayerNorm,
    pub attention: MultiHeadAttention,
    pub feedforward_norm: LayerNorm,
    pub feedforward: ClefFeedforward,
}

impl EvidenceRoutingLayer {
    pub fn route(&self, queries: &[Vec<f64>], memory: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let normalized_memory: Vec<Vec<f64>> = memory
            .iter()
            .map(|memory_vector| self.memory_norm.normalize(memory_vector))
            .collect();
        let normalized_queries: Vec<Vec<f64>> = queries
            .iter()
            .map(|query| self.query_norm.normalize(query))
            .collect();

        queries
            .iter()
            .zip(
                self.attention
                    .attend(&normalized_queries, &normalized_memory),
            )
            .map(|(query, routed)| {
                let routed_query = elementwise_sum(query, &routed);
                let refined = self
                    .feedforward
                    .apply(&self.feedforward_norm.normalize(&routed_query));

                elementwise_sum(&routed_query, &refined)
            })
            .collect()
    }
}
