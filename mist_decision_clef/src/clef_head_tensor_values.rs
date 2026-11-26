use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use mist_affine_map::affine_map::AffineMap;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_vector_operations::layer_norm::LayerNorm;

use crate::clef_affine_parameter::ClefAffineParameter;
use crate::clef_attention_parameter::ClefAttentionParameter;
use crate::clef_error::ClefError;
use crate::clef_evidence_routing_layer_tensor::ClefEvidenceRoutingLayerTensor;
use crate::clef_feedforward::ClefFeedforward;
use crate::clef_field_decoder_layer_tensor::ClefFieldDecoderLayerTensor;
use crate::clef_head_layout::ClefHeadLayout;
use crate::clef_head_tensor::ClefHeadTensor;
use crate::evidence_routing_layer::EvidenceRoutingLayer;
use crate::field_decoder_layer::FieldDecoderLayer;
use crate::multi_head_attention::MultiHeadAttention;

pub struct ClefHeadTensorValues {
    pub values: BTreeMap<String, Vec<f64>>,
    pub layout: ClefHeadLayout,
}

impl ClefHeadTensorValues {
    pub fn read(shard_paths: &[PathBuf], layout: ClefHeadLayout) -> Result<Self, ClefError> {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(&layout, shard_paths)
            .and_then(|ValidatedSafetensorsCheckpoint { tensors }| {
                tensors
                    .into_iter()
                    .map(|located_tensor: LocatedTensor| {
                        located_tensor
                            .read_values()
                            .map(|values| (located_tensor.schema_entry.name, values))
                    })
                    .collect()
            })
            .map(|values| Self { values, layout })
            .map_err(ClefError::HeadCheckpointNotLoadable)
    }

    pub fn evidence_routing_layer(
        &mut self,
        layer_index: u16,
    ) -> Result<EvidenceRoutingLayer, ClefError> {
        let tensor = |tensor| ClefHeadTensor::EvidenceRoutingLayer {
            layer_index,
            tensor,
        };
        let affine_tensors = |affine: fn(ClefAffineParameter) -> ClefEvidenceRoutingLayerTensor| {
            Self::affine_parameters().map(|parameter| tensor(affine(parameter)))
        };
        let [query_norm_weight, query_norm_bias] =
            affine_tensors(ClefEvidenceRoutingLayerTensor::QueryNorm);
        let [memory_norm_weight, memory_norm_bias] =
            affine_tensors(ClefEvidenceRoutingLayerTensor::MemoryNorm);
        let [feedforward_norm_weight, feedforward_norm_bias] =
            affine_tensors(ClefEvidenceRoutingLayerTensor::FeedforwardNorm);
        let [input_weight, input_bias] =
            affine_tensors(ClefEvidenceRoutingLayerTensor::FeedforwardInput);
        let [output_weight, output_bias] =
            affine_tensors(ClefEvidenceRoutingLayerTensor::FeedforwardOutput);
        let [in_weight, in_bias, out_weight, out_bias] = Self::attention_parameters()
            .map(|parameter| tensor(ClefEvidenceRoutingLayerTensor::Attention(parameter)));

        self.take_all([
            query_norm_weight,
            query_norm_bias,
            memory_norm_weight,
            memory_norm_bias,
            in_weight,
            in_bias,
            out_weight,
            out_bias,
            feedforward_norm_weight,
            feedforward_norm_bias,
            input_weight,
            input_bias,
            output_weight,
            output_bias,
        ])
        .and_then(
            |[
                query_norm_weight,
                query_norm_bias,
                memory_norm_weight,
                memory_norm_bias,
                in_weight,
                in_bias,
                out_weight,
                out_bias,
                feedforward_norm_weight,
                feedforward_norm_bias,
                input_weight,
                input_bias,
                output_weight,
                output_bias,
            ]| {
                self.attention([in_weight, in_bias, out_weight, out_bias])
                    .map(|attention| EvidenceRoutingLayer {
                        query_norm: self.width_norm([query_norm_weight, query_norm_bias]),
                        memory_norm: self.width_norm([memory_norm_weight, memory_norm_bias]),
                        attention,
                        feedforward_norm: self
                            .width_norm([feedforward_norm_weight, feedforward_norm_bias]),
                        feedforward: self.feedforward([
                            input_weight,
                            input_bias,
                            output_weight,
                            output_bias,
                        ]),
                    })
            },
        )
    }

    pub fn field_decoder_layer(
        &mut self,
        layer_index: u16,
    ) -> Result<FieldDecoderLayer, ClefError> {
        let tensor = |tensor| ClefHeadTensor::FieldDecoderLayer {
            layer_index,
            tensor,
        };
        let attention_tensors =
            |attention: fn(ClefAttentionParameter) -> ClefFieldDecoderLayerTensor| {
                Self::attention_parameters().map(|parameter| tensor(attention(parameter)))
            };
        let affine_tensors = |affine: fn(ClefAffineParameter) -> ClefFieldDecoderLayerTensor| {
            Self::affine_parameters().map(|parameter| tensor(affine(parameter)))
        };
        let [self_attention_norm_weight, self_attention_norm_bias] =
            affine_tensors(ClefFieldDecoderLayerTensor::SelfAttentionNorm);
        let [cross_attention_norm_weight, cross_attention_norm_bias] =
            affine_tensors(ClefFieldDecoderLayerTensor::CrossAttentionNorm);
        let [feedforward_norm_weight, feedforward_norm_bias] =
            affine_tensors(ClefFieldDecoderLayerTensor::FeedforwardNorm);
        let [input_weight, input_bias] =
            affine_tensors(ClefFieldDecoderLayerTensor::FeedforwardInput);
        let [output_weight, output_bias] =
            affine_tensors(ClefFieldDecoderLayerTensor::FeedforwardOutput);
        let [self_in_weight, self_in_bias, self_out_weight, self_out_bias] =
            attention_tensors(ClefFieldDecoderLayerTensor::SelfAttention);
        let [
            cross_in_weight,
            cross_in_bias,
            cross_out_weight,
            cross_out_bias,
        ] = attention_tensors(ClefFieldDecoderLayerTensor::CrossAttention);

        self.take_all([
            self_attention_norm_weight,
            self_attention_norm_bias,
            self_in_weight,
            self_in_bias,
            self_out_weight,
            self_out_bias,
            cross_attention_norm_weight,
            cross_attention_norm_bias,
            cross_in_weight,
            cross_in_bias,
            cross_out_weight,
            cross_out_bias,
            feedforward_norm_weight,
            feedforward_norm_bias,
            input_weight,
            input_bias,
            output_weight,
            output_bias,
        ])
        .and_then(
            |[
                self_attention_norm_weight,
                self_attention_norm_bias,
                self_in_weight,
                self_in_bias,
                self_out_weight,
                self_out_bias,
                cross_attention_norm_weight,
                cross_attention_norm_bias,
                cross_in_weight,
                cross_in_bias,
                cross_out_weight,
                cross_out_bias,
                feedforward_norm_weight,
                feedforward_norm_bias,
                input_weight,
                input_bias,
                output_weight,
                output_bias,
            ]| {
                self.attention([self_in_weight, self_in_bias, self_out_weight, self_out_bias])
                    .and_then(|self_attention| {
                        self.attention([
                            cross_in_weight,
                            cross_in_bias,
                            cross_out_weight,
                            cross_out_bias,
                        ])
                        .map(|cross_attention| FieldDecoderLayer {
                            self_attention_norm: self
                                .width_norm([self_attention_norm_weight, self_attention_norm_bias]),
                            self_attention,
                            cross_attention_norm: self.width_norm([
                                cross_attention_norm_weight,
                                cross_attention_norm_bias,
                            ]),
                            cross_attention,
                            feedforward_norm: self
                                .width_norm([feedforward_norm_weight, feedforward_norm_bias]),
                            feedforward: self.feedforward([
                                input_weight,
                                input_bias,
                                output_weight,
                                output_bias,
                            ]),
                        })
                    })
            },
        )
    }

    pub fn layer_norm(&self, [weight, bias]: [Vec<f64>; 2], width: u16) -> LayerNorm {
        LayerNorm {
            weight,
            bias,
            epsilon: self.layout.layer_norm_epsilon,
            width: f64::from(width),
        }
    }

    pub fn linear(&self, weight: Vec<f64>) -> AffineMap {
        AffineMap {
            weight,
            bias: vec![0.0; usize::from(self.layout.width.get())],
            input_width: NonZeroUsize::from(self.layout.hidden_dimension),
        }
    }

    pub fn take_all<const COUNT: usize>(
        &mut self,
        tensors: [ClefHeadTensor; COUNT],
    ) -> Result<[Vec<f64>; COUNT], ClefError> {
        tensors
            .into_iter()
            .map(|tensor| {
                let name = tensor.checkpoint_name();

                self.values
                    .remove(&name)
                    .ok_or(ClefError::HeadTensorMissing { name })
            })
            .collect::<Result<Vec<Vec<f64>>, ClefError>>()
            .and_then(|values| {
                <[Vec<f64>; COUNT]>::try_from(values).ok().ok_or(
                    ClefError::HeadTensorCountMismatch {
                        tensor_count: COUNT,
                    },
                )
            })
    }

    pub fn three_blocks(values: &[f64], block_length: usize) -> Result<[Vec<f64>; 3], ClefError> {
        values
            .split_at_checked(block_length)
            .and_then(|(first, rest)| {
                rest.split_at_checked(block_length)
                    .map(|(second, third)| [first.to_vec(), second.to_vec(), third.to_vec()])
            })
            .ok_or(ClefError::AttentionProjectionNotThreeBlocks { block_length })
    }

    const fn affine_parameters() -> [ClefAffineParameter; 2] {
        [ClefAffineParameter::Weight, ClefAffineParameter::Bias]
    }

    fn attention(
        &self,
        [in_weight, in_bias, out_weight, out_bias]: [Vec<f64>; 4],
    ) -> Result<MultiHeadAttention, ClefError> {
        let width = self.layout.width.get();
        let attention_head_count = self.layout.attention_head_count;
        let width_size = NonZeroUsize::from(self.layout.width);

        if width % attention_head_count != 0 {
            return Err(ClefError::WidthNotDivisibleByAttentionHeadCount {
                width,
                attention_head_count: attention_head_count.get(),
            });
        }

        let head_width = width / attention_head_count;

        Self::three_blocks(
            &in_weight,
            width_size.get().saturating_mul(width_size.get()),
        )
        .and_then(|[query_weight, key_weight, value_weight]| {
            Self::three_blocks(&in_bias, width_size.get()).map(
                |[query_bias, key_bias, value_bias]| {
                    let projection = |weight, bias| AffineMap {
                        weight,
                        bias,
                        input_width: width_size,
                    };

                    MultiHeadAttention {
                        query_projection: projection(query_weight, query_bias),
                        key_projection: projection(key_weight, key_bias),
                        value_projection: projection(value_weight, value_bias),
                        output_projection: projection(out_weight, out_bias),
                        head_count: usize::from(attention_head_count.get()),
                        head_width: usize::from(head_width),
                        score_scale: f64::from(head_width).sqrt().recip(),
                    }
                },
            )
        })
    }

    const fn attention_parameters() -> [ClefAttentionParameter; 4] {
        [
            ClefAttentionParameter::InProjectionWeight,
            ClefAttentionParameter::InProjectionBias,
            ClefAttentionParameter::OutProjectionWeight,
            ClefAttentionParameter::OutProjectionBias,
        ]
    }

    fn feedforward(
        &self,
        [input_weight, input_bias, output_weight, output_bias]: [Vec<f64>; 4],
    ) -> ClefFeedforward {
        ClefFeedforward {
            input: AffineMap {
                weight: input_weight,
                bias: input_bias,
                input_width: NonZeroUsize::from(self.layout.width),
            },
            output: AffineMap {
                weight: output_weight,
                bias: output_bias,
                input_width: NonZeroUsize::from(self.layout.feedforward_width),
            },
        }
    }

    fn width_norm(&self, parameters: [Vec<f64>; 2]) -> LayerNorm {
        self.layer_norm(parameters, self.layout.width.get())
    }
}
