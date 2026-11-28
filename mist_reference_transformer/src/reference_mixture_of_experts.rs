use mist_decoder_layout::mixture_of_experts_layout::MixtureOfExpertsLayout;
use mist_decoder_layout::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_vector_operations::elementwise_sum::elementwise_sum;
use mist_vector_operations::sigmoid::sigmoid;
use mist_vector_operations::softmax::softmax;

use crate::dense_matrix::DenseMatrix;
use crate::reference_dimension::reference_dimension;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::routed_expert::RoutedExpert;
use crate::swiglu_mlp::SwiGluMlp;

#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceMixtureOfExperts {
    pub router: DenseMatrix,
    pub experts_per_token: usize,
    pub experts: Vec<SwiGluMlp>,
    pub shared_expert: SwiGluMlp,
    pub shared_expert_gate: DenseMatrix,
}

impl ReferenceMixtureOfExperts {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a tensor that is missing or cannot be decompressed, or of a dimension that does not fit `usize`.
    pub fn read(
        MixtureOfExpertsLayout {
            router_tensor_name,
            experts_per_token,
            expert_expansion:
                ProjectionShape {
                    input_width,
                    output_width,
                },
            experts,
            shared_expert,
            shared_expert_gate_tensor_name,
        }: &MixtureOfExpertsLayout,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        let hidden_width = reference_dimension(*input_width)?;
        let intermediate_width = reference_dimension(*output_width)?;

        Ok(Self {
            router: tensor_values.take_matrix(router_tensor_name.clone(), hidden_width)?,
            experts_per_token: reference_dimension(*experts_per_token)?,
            experts: experts
                .iter()
                .map(|Nvfp4SwigluExpert { gate, up, down }| {
                    Ok(SwiGluMlp {
                        gate: tensor_values.take_nvfp4_matrix(gate, hidden_width)?,
                        up: tensor_values.take_nvfp4_matrix(up, hidden_width)?,
                        down: tensor_values.take_nvfp4_matrix(down, intermediate_width)?,
                    })
                })
                .collect::<Result<Vec<SwiGluMlp>, ReferenceTransformerError>>()?,
            shared_expert: SwiGluMlp::read(shared_expert, tensor_values)?,
            shared_expert_gate: tensor_values
                .take_matrix(shared_expert_gate_tensor_name.clone(), hidden_width)?,
        })
    }

    #[must_use]
    pub fn apply(&self, hidden: &[f64]) -> Vec<f64> {
        let mut ranked: Vec<RoutedExpert> = self
            .router
            .multiply_vector(hidden)
            .into_iter()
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
        ranked.truncate(self.experts_per_token);
        ranked.sort_by_key(|&RoutedExpert { expert_index, .. }| expert_index);

        let weights = softmax(
            &ranked
                .iter()
                .map(|&RoutedExpert { logit, .. }| logit)
                .collect::<Vec<f64>>(),
        );
        let shared_weight = sigmoid(
            self.shared_expert_gate
                .multiply_vector(hidden)
                .into_iter()
                .sum(),
        );

        let selected: Vec<RoutedExpert> = ranked
            .iter()
            .zip(weights)
            .map(
                |(&RoutedExpert { expert_index, .. }, weight)| RoutedExpert {
                    expert_index,
                    logit: weight,
                },
            )
            .collect();

        self.experts.iter().enumerate().fold(
            self.shared_expert
                .apply(hidden)
                .into_iter()
                .map(|value| shared_weight * value)
                .collect(),
            |sum, (expert_index, expert)| match selected.iter().find(
                |&&RoutedExpert {
                     expert_index: selected_index,
                     ..
                 }| selected_index == expert_index,
            ) {
                Some(RoutedExpert { logit: weight, .. }) => elementwise_sum(
                    &sum,
                    &expert
                        .apply(hidden)
                        .into_iter()
                        .map(|value| weight * value)
                        .collect::<Vec<f64>>(),
                ),
                None => sum,
            },
        )
    }
}
