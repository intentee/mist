use mist_affine_map::affine_map::AffineMap;
use mist_vector_operations::dot_product::dot_product;
use mist_vector_operations::softmax::softmax;

pub struct MultiHeadAttention {
    pub query_projection: AffineMap,
    pub key_projection: AffineMap,
    pub value_projection: AffineMap,
    pub output_projection: AffineMap,
    pub head_count: usize,
    pub head_width: usize,
    pub score_scale: f64,
}

impl MultiHeadAttention {
    pub fn attend(&self, queries: &[Vec<f64>], memory: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let keys: Vec<Vec<f64>> = memory
            .iter()
            .map(|memory_vector| self.key_projection.apply(memory_vector))
            .collect();
        let values: Vec<Vec<f64>> = memory
            .iter()
            .map(|memory_vector| self.value_projection.apply(memory_vector))
            .collect();
        let key_heads = self.split_heads(&keys);
        let value_heads = self.split_heads(&values);

        queries
            .iter()
            .map(|query_input| {
                let attended: Vec<f64> = self
                    .query_projection
                    .apply(query_input)
                    .chunks_exact(self.head_width)
                    .zip(key_heads.iter().zip(&value_heads))
                    .flat_map(|(query_head, (head_keys, head_values))| {
                        let scores: Vec<f64> = head_keys
                            .iter()
                            .map(|key_head| dot_product(query_head, key_head) * self.score_scale)
                            .collect();

                        head_values.iter().zip(softmax(&scores)).fold(
                            vec![0.0; self.head_width],
                            |sum, (value_head, weight)| {
                                sum.iter()
                                    .zip(value_head.iter())
                                    .map(|(sum, value)| weight.mul_add(*value, *sum))
                                    .collect()
                            },
                        )
                    })
                    .collect();

                self.output_projection.apply(&attended)
            })
            .collect()
    }

    fn split_heads<'vector>(&self, vectors: &'vector [Vec<f64>]) -> Vec<Vec<&'vector [f64]>> {
        let mut heads: Vec<Vec<&[f64]>> = vec![Vec::new(); self.head_count];

        for vector in vectors {
            heads
                .iter_mut()
                .zip(vector.chunks_exact(self.head_width))
                .for_each(|(head, part)| head.push(part));
        }

        heads
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_affine_map::affine_map::AffineMap;

    use super::MultiHeadAttention;

    fn identity() -> AffineMap {
        AffineMap {
            weight: vec![1.0, 0.0, 0.0, 1.0],
            bias: vec![0.0, 0.0],
            input_width: NonZeroUsize::MIN.saturating_add(1),
        }
    }

    fn identity_attention(head_count: usize, head_width: usize) -> MultiHeadAttention {
        MultiHeadAttention {
            query_projection: identity(),
            key_projection: identity(),
            value_projection: identity(),
            output_projection: identity(),
            head_count,
            head_width,
            score_scale: 1.0,
        }
    }

    #[test]
    fn attention_averages_the_memory_by_the_softmax_of_its_scores() {
        let weight = 1.0_f64.exp() / (1.0_f64.exp() + 1.0);

        assert_eq!(
            identity_attention(1, 2).attend(&[vec![1.0, 0.0]], &[vec![1.0, 0.0], vec![0.0, 1.0]]),
            vec![vec![weight, 1.0 - weight]]
        );
    }

    #[test]
    fn each_head_attends_over_its_own_slice_of_the_memory() {
        let weight = 1.0_f64.exp() / (1.0_f64.exp() + 1.0);

        assert_eq!(
            identity_attention(2, 1).attend(&[vec![1.0, 1.0]], &[vec![1.0, 0.0], vec![0.0, 1.0]]),
            vec![vec![weight, weight]]
        );
    }
}
