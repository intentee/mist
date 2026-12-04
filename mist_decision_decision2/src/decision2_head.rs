use std::num::NonZeroUsize;
use std::path::PathBuf;

use mist_affine_map::affine_map::AffineMap;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_vector_operations::dot_product::dot_product;
use mist_vector_operations::exact_gelu::exact_gelu;
use mist_vector_operations::layer_norm::LayerNorm;

use crate::constants::DECISION2_HEAD_TENSORS;
use crate::decision2_error::Decision2Error;
use crate::decision2_head_layout::Decision2HeadLayout;

pub struct Decision2Head {
    candidate_norm: LayerNorm,
    query_norm: LayerNorm,
    key: AffineMap,
    query: AffineMap,
    candidate_mlp: AffineMap,
    query_mlp: AffineMap,
    scalar: Vec<f64>,
    bilinear_scale: f64,
}

impl Decision2Head {
    /// # Errors
    ///
    /// Returns the [`Decision2Error`] of a head checkpoint that does not hold exactly the tensors of the layout, or whose bytes cannot be decoded.
    pub fn read(
        shard_paths: &[PathBuf],
        layout: &Decision2HeadLayout,
    ) -> Result<Self, Decision2Error> {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(layout, shard_paths)
            .and_then(|checkpoint| {
                DECISION2_HEAD_TENSORS
                    .iter()
                    .map(|tensor| {
                        checkpoint
                            .tensor(tensor.checkpoint_name())
                            .and_then(LocatedTensor::read_values)
                    })
                    .collect::<Result<Vec<Vec<f64>>, SafetensorsCheckpointError>>()
            })
            .map_err(Decision2Error::HeadCheckpointNotLoadable)
            .and_then(|values| {
                let value_count = values.len();

                <[Vec<f64>; DECISION2_HEAD_TENSORS.len()]>::try_from(values)
                    .ok()
                    .map(|tensors| Self::from_tensors(tensors, layout))
                    .ok_or(Decision2Error::HeadTensorValuesNotOnePerDeclaredTensor {
                        declared_tensor_count: DECISION2_HEAD_TENSORS.len(),
                        value_count,
                    })
            })
    }

    fn from_tensors(
        [
            candidate_mlp_bias,
            candidate_mlp_weight,
            candidate_norm_bias,
            candidate_norm_weight,
            key_weight,
            query_weight,
            query_mlp_weight,
            query_norm_bias,
            query_norm_weight,
            scalar_weight,
        ]: [Vec<f64>; 10],
        &Decision2HeadLayout {
            hidden_dimension,
            head_dimension,
            layer_norm_epsilon,
            ..
        }: &Decision2HeadLayout,
    ) -> Self {
        let unbiased_head_dimension = vec![0.0; usize::from(head_dimension.get())];
        let layer_norm = |weight, bias| LayerNorm {
            weight,
            bias,
            epsilon: layer_norm_epsilon,
            width: f64::from(hidden_dimension.get()),
        };
        let affine_map = |weight, bias| AffineMap {
            weight,
            bias,
            input_width: NonZeroUsize::from(hidden_dimension),
        };

        Self {
            candidate_norm: layer_norm(candidate_norm_weight, candidate_norm_bias),
            query_norm: layer_norm(query_norm_weight, query_norm_bias),
            key: affine_map(key_weight, unbiased_head_dimension.clone()),
            query: affine_map(query_weight, unbiased_head_dimension.clone()),
            candidate_mlp: affine_map(candidate_mlp_weight, candidate_mlp_bias),
            query_mlp: affine_map(query_mlp_weight, unbiased_head_dimension),
            scalar: scalar_weight,
            bilinear_scale: f64::from(head_dimension.get()).sqrt().recip(),
        }
    }

    /// # Errors
    ///
    /// Returns [`Decision2Error::ReadoutVectorWidthMismatch`] when a vector is not as wide as the head's input, or [`Decision2Error::DecisionPointVectorMissing`] when the readout holds no decision point vector after its option vectors.
    pub fn option_logits(
        &self,
        DecisionRowReadoutVectors { vectors }: &DecisionRowReadoutVectors,
    ) -> Result<Vec<f64>, Decision2Error> {
        let expected_width = self.key.input_width.get();

        vectors
            .iter()
            .find(|vector| vector.len() != expected_width)
            .map_or(Ok(vectors), |vector| {
                Err(Decision2Error::ReadoutVectorWidthMismatch {
                    expected_width,
                    actual_width: vector.len(),
                })
            })?
            .split_last()
            .map(|(decision_point_vector, option_vectors)| {
                let global_query = self.query_norm.normalize(decision_point_vector);
                let projected_query = self.query.apply(&global_query);
                let query_contribution = self.query_mlp.apply(&global_query);

                option_vectors
                    .iter()
                    .map(|option_vector| {
                        let candidate = self.candidate_norm.normalize(option_vector);
                        let bilinear = dot_product(&self.key.apply(&candidate), &projected_query)
                            * self.bilinear_scale;
                        let hidden: Vec<f64> = self
                            .candidate_mlp
                            .apply(&candidate)
                            .iter()
                            .zip(&query_contribution)
                            .map(|(candidate_value, query_value)| {
                                exact_gelu(candidate_value + query_value)
                            })
                            .collect();

                        bilinear + dot_product(&self.scalar, &hidden)
                    })
                    .collect()
            })
            .ok_or(Decision2Error::DecisionPointVectorMissing {
                readout_vector_count: vectors.len(),
            })
    }
}
