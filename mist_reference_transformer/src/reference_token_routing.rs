use mist_vector_operations::softmax::softmax;

use crate::routed_expert::RoutedExpert;

#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceTokenRouting {
    pub experts: Vec<usize>,
    pub routing_weights: Vec<f64>,
}

impl ReferenceTokenRouting {
    #[must_use]
    pub fn of_router_logits(router_logits: &[f64], experts_per_token: usize) -> Self {
        let mut ranked: Vec<RoutedExpert> = router_logits
            .iter()
            .copied()
            .enumerate()
            .map(|(expert_index, logit)| RoutedExpert {
                expert_index,
                logit,
            })
            .collect();

        ranked.sort_by(
            |RoutedExpert {
                 expert_index: left_index,
                 logit: left_logit,
             },
             RoutedExpert {
                 expert_index: right_index,
                 logit: right_logit,
             }| {
                right_logit
                    .total_cmp(left_logit)
                    .then(left_index.cmp(right_index))
            },
        );
        ranked.truncate(experts_per_token);
        ranked.sort_by_key(|&RoutedExpert { expert_index, .. }| expert_index);

        Self {
            experts: ranked
                .iter()
                .map(|&RoutedExpert { expert_index, .. }| expert_index)
                .collect(),
            routing_weights: softmax(
                &ranked
                    .iter()
                    .map(|&RoutedExpert { logit, .. }| logit)
                    .collect::<Vec<f64>>(),
            ),
        }
    }
}
