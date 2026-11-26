use std::num::NonZeroU16;

use mist_dtype::dtype::Dtype;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::clef_affine_parameter::ClefAffineParameter;
use crate::clef_attention_parameter::ClefAttentionParameter;
use crate::clef_evidence_routing_layer_tensor::ClefEvidenceRoutingLayerTensor;
use crate::clef_field_decoder_layer_tensor::ClefFieldDecoderLayerTensor;
use crate::clef_head_tensor::ClefHeadTensor;

#[derive(Clone, Copy, Debug)]
pub struct ClefHeadLayout {
    pub hidden_dimension: NonZeroU16,
    pub width: NonZeroU16,
    pub evidence_routing_layer_count: u16,
    pub field_decoder_layer_count: u16,
    pub attention_head_count: NonZeroU16,
    pub feedforward_width: NonZeroU16,
    pub layer_norm_epsilon: f64,
    pub dtype: &'static dyn Dtype,
}

impl ClefHeadLayout {
    #[must_use]
    pub fn tensors(&self) -> Vec<ClefHeadTensor> {
        let affine_parameters = [ClefAffineParameter::Weight, ClefAffineParameter::Bias];
        let attention_parameters = [
            ClefAttentionParameter::InProjectionWeight,
            ClefAttentionParameter::InProjectionBias,
            ClefAttentionParameter::OutProjectionWeight,
            ClefAttentionParameter::OutProjectionBias,
        ];
        let evidence_layer_tensors: Vec<ClefEvidenceRoutingLayerTensor> = affine_parameters
            .iter()
            .flat_map(|&parameter| {
                [
                    ClefEvidenceRoutingLayerTensor::QueryNorm(parameter),
                    ClefEvidenceRoutingLayerTensor::MemoryNorm(parameter),
                    ClefEvidenceRoutingLayerTensor::FeedforwardNorm(parameter),
                    ClefEvidenceRoutingLayerTensor::FeedforwardInput(parameter),
                    ClefEvidenceRoutingLayerTensor::FeedforwardOutput(parameter),
                ]
            })
            .chain(attention_parameters.map(ClefEvidenceRoutingLayerTensor::Attention))
            .collect();
        let decoder_layer_tensors: Vec<ClefFieldDecoderLayerTensor> = affine_parameters
            .iter()
            .flat_map(|&parameter| {
                [
                    ClefFieldDecoderLayerTensor::FeedforwardInput(parameter),
                    ClefFieldDecoderLayerTensor::FeedforwardOutput(parameter),
                    ClefFieldDecoderLayerTensor::SelfAttentionNorm(parameter),
                    ClefFieldDecoderLayerTensor::CrossAttentionNorm(parameter),
                    ClefFieldDecoderLayerTensor::FeedforwardNorm(parameter),
                ]
            })
            .chain(attention_parameters.map(ClefFieldDecoderLayerTensor::SelfAttention))
            .chain(attention_parameters.map(ClefFieldDecoderLayerTensor::CrossAttention))
            .collect();

        affine_parameters
            .iter()
            .flat_map(|&parameter| {
                [
                    ClefHeadTensor::HiddenNorm(parameter),
                    ClefHeadTensor::OptionSummaryNorm(parameter),
                    ClefHeadTensor::FieldNorm(parameter),
                    ClefHeadTensor::OptionNorm(parameter),
                    ClefHeadTensor::ResidualScorerHidden(parameter),
                    ClefHeadTensor::ResidualScorerOutput(parameter),
                ]
            })
            .chain([
                ClefHeadTensor::MemoryProjection,
                ClefHeadTensor::QuestionProjection,
                ClefHeadTensor::OptionQuestionProjection,
                ClefHeadTensor::GlobalProjection,
                ClefHeadTensor::OptionContextProjection,
                ClefHeadTensor::OptionLexicalProjection,
                ClefHeadTensor::TypeEmbedding,
                ClefHeadTensor::PriorLogitScale,
                ClefHeadTensor::JointLogitScale,
                ClefHeadTensor::ResidualGate,
            ])
            .chain(
                (0..self.evidence_routing_layer_count).flat_map(|layer_index| {
                    evidence_layer_tensors.iter().map(move |&tensor| {
                        ClefHeadTensor::EvidenceRoutingLayer {
                            layer_index,
                            tensor,
                        }
                    })
                }),
            )
            .chain((0..self.field_decoder_layer_count).flat_map(|layer_index| {
                decoder_layer_tensors
                    .iter()
                    .map(move |&tensor| ClefHeadTensor::FieldDecoderLayer {
                        layer_index,
                        tensor,
                    })
            }))
            .collect()
    }

    fn checked_tensor_shape(&self, tensor: ClefHeadTensor) -> Option<Vec<u64>> {
        let hidden = u64::from(self.hidden_dimension.get());
        let width = u64::from(self.width.get());
        let feedforward = u64::from(self.feedforward_width.get());
        let affine_shape = |parameter, rows: u64, columns: u64| match parameter {
            ClefAffineParameter::Weight => vec![rows, columns],
            ClefAffineParameter::Bias => vec![rows],
        };
        let norm_shape = |rows: u64| vec![rows];

        width.checked_mul(3).zip(width.checked_mul(4)).map(
            |(attention_projection_width, residual_features_width)| {
                let attention_shape = |parameter| match parameter {
                    ClefAttentionParameter::InProjectionWeight => {
                        vec![attention_projection_width, width]
                    }
                    ClefAttentionParameter::InProjectionBias => vec![attention_projection_width],
                    ClefAttentionParameter::OutProjectionWeight => vec![width, width],
                    ClefAttentionParameter::OutProjectionBias => vec![width],
                };

                match tensor {
                    ClefHeadTensor::HiddenNorm(_) => norm_shape(hidden),
                    ClefHeadTensor::MemoryProjection
                    | ClefHeadTensor::QuestionProjection
                    | ClefHeadTensor::OptionQuestionProjection
                    | ClefHeadTensor::GlobalProjection
                    | ClefHeadTensor::OptionContextProjection
                    | ClefHeadTensor::OptionLexicalProjection => vec![width, hidden],
                    ClefHeadTensor::TypeEmbedding => vec![3, width],
                    ClefHeadTensor::EvidenceRoutingLayer { tensor, .. } => match tensor {
                        ClefEvidenceRoutingLayerTensor::QueryNorm(_)
                        | ClefEvidenceRoutingLayerTensor::MemoryNorm(_)
                        | ClefEvidenceRoutingLayerTensor::FeedforwardNorm(_) => norm_shape(width),
                        ClefEvidenceRoutingLayerTensor::Attention(parameter) => {
                            attention_shape(parameter)
                        }
                        ClefEvidenceRoutingLayerTensor::FeedforwardInput(parameter) => {
                            affine_shape(parameter, feedforward, width)
                        }
                        ClefEvidenceRoutingLayerTensor::FeedforwardOutput(parameter) => {
                            affine_shape(parameter, width, feedforward)
                        }
                    },
                    ClefHeadTensor::FieldDecoderLayer { tensor, .. } => match tensor {
                        ClefFieldDecoderLayerTensor::SelfAttention(parameter)
                        | ClefFieldDecoderLayerTensor::CrossAttention(parameter) => {
                            attention_shape(parameter)
                        }
                        ClefFieldDecoderLayerTensor::FeedforwardInput(parameter) => {
                            affine_shape(parameter, feedforward, width)
                        }
                        ClefFieldDecoderLayerTensor::FeedforwardOutput(parameter) => {
                            affine_shape(parameter, width, feedforward)
                        }
                        ClefFieldDecoderLayerTensor::SelfAttentionNorm(_)
                        | ClefFieldDecoderLayerTensor::CrossAttentionNorm(_)
                        | ClefFieldDecoderLayerTensor::FeedforwardNorm(_) => norm_shape(width),
                    },
                    ClefHeadTensor::OptionSummaryNorm(_)
                    | ClefHeadTensor::FieldNorm(_)
                    | ClefHeadTensor::OptionNorm(_) => norm_shape(width),
                    ClefHeadTensor::ResidualScorerHidden(parameter) => {
                        affine_shape(parameter, width, residual_features_width)
                    }
                    ClefHeadTensor::ResidualScorerOutput(parameter) => {
                        affine_shape(parameter, 1, width)
                    }
                    ClefHeadTensor::PriorLogitScale
                    | ClefHeadTensor::JointLogitScale
                    | ClefHeadTensor::ResidualGate => Vec::new(),
                }
            },
        )
    }
}

impl CheckpointTensorSchemas for ClefHeadLayout {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema> {
        self.tensors()
            .into_iter()
            .map(|tensor| {
                self.checked_tensor_shape(tensor).map(|shape| {
                    TensorSchemaEntry::new(tensor.checkpoint_name(), shape, self.dtype)
                })
            })
            .collect::<Option<Vec<TensorSchemaEntry>>>()
            .map(|entries| TensorSchema { entries })
    }

    fn checked_ignored_tensor_schema(&self) -> Option<TensorSchema> {
        Some(TensorSchema {
            entries: Vec::new(),
        })
    }
}
