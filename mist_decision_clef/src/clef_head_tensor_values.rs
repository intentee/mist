use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::ops::Range;

use mist_decision_head_program_ir::readout_affine::ReadoutAffine;
use mist_decision_head_program_ir::readout_bias::ReadoutBias;
use mist_decision_head_program_ir::readout_instruction::ReadoutInstruction;
use mist_decision_head_program_ir::readout_layer_norm::ReadoutLayerNorm;
use mist_decision_head_program_ir::readout_operation::ReadoutOperation;
use mist_decision_head_program_ir::readout_program::ReadoutProgram;
use mist_decision_head_program_ir::readout_tensor_rows::ReadoutTensorRows;
use mist_f64_affine_layer::affine_map::AffineMap;
use mist_f64_vector_math::layer_norm::LayerNorm;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::tensor_byte_range::TensorByteRange;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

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
use crate::self_attention::SelfAttention;

pub struct ClefHeadTensorValues {
    pub values: BTreeMap<String, Vec<f64>>,
    pub layout: ClefHeadLayout,
}

impl ClefHeadTensorValues {
    pub fn read(
        ValidatedSafetensorsCheckpoint { tensors }: &ValidatedSafetensorsCheckpoint,
        layout: ClefHeadLayout,
        readout_program: &ReadoutProgram,
    ) -> Result<Self, ClefError> {
        let device_rows = Self::device_rows(readout_program);

        tensors
            .values()
            .try_fold(BTreeMap::new(), |mut values, located_tensor| {
                let name = &located_tensor.schema_entry.name;
                let host_rows = Self::host_rows(
                    located_tensor,
                    device_rows.get(name).map_or(&[][..], Vec::as_slice),
                );

                if host_rows.is_empty() {
                    Ok(values)
                } else {
                    Self::read_rows(located_tensor, &host_rows).map(|tensor_values| {
                        values.insert(name.clone(), tensor_values);

                        values
                    })
                }
            })
            .map(|values| Self { values, layout })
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
                self.cross_attention([in_weight, in_bias, out_weight, out_bias])
                    .map(|attention| EvidenceRoutingLayer {
                        query_norm: self.width_norm([query_norm_weight, query_norm_bias]),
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
                self.self_attention([self_in_weight, self_in_bias, self_out_weight, self_out_bias])
                    .and_then(|self_attention| {
                        self.cross_attention([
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
                let value_count = values.len();

                <[Vec<f64>; COUNT]>::try_from(values).ok().ok_or(
                    ClefError::HeadTensorValuesNotOnePerDeclaredTensor {
                        declared_tensor_count: COUNT,
                        value_count,
                    },
                )
            })
    }

    pub fn three_blocks(values: &[f64], block_length: usize) -> Option<[Vec<f64>; 3]> {
        values
            .split_at_checked(block_length)
            .and_then(|(first, rest)| {
                rest.split_at_checked(block_length)
                    .map(|(second, third)| [first.to_vec(), second.to_vec(), third.to_vec()])
            })
    }

    const fn affine_parameters() -> [ClefAffineParameter; 2] {
        [ClefAffineParameter::Weight, ClefAffineParameter::Bias]
    }

    const fn attention_parameters() -> [ClefAttentionParameter; 4] {
        [
            ClefAttentionParameter::InProjectionWeight,
            ClefAttentionParameter::InProjectionBias,
            ClefAttentionParameter::OutProjectionWeight,
            ClefAttentionParameter::OutProjectionBias,
        ]
    }

    fn cross_attention(
        &self,
        [query_weight, query_bias, out_weight, out_bias]: [Vec<f64>; 4],
    ) -> Result<MultiHeadAttention, ClefError> {
        self.multi_head_attention(
            self.width_projection(query_weight, query_bias),
            self.width_projection(out_weight, out_bias),
        )
    }

    fn device_rows(readout_program: &ReadoutProgram) -> BTreeMap<String, Vec<Range<u64>>> {
        readout_program
            .instructions()
            .iter()
            .flat_map(|ReadoutInstruction { operation, .. }| match operation {
                ReadoutOperation::Affine(ReadoutAffine { weight, bias, .. }) => match bias {
                    ReadoutBias::Rows(bias) => vec![weight, bias],
                    ReadoutBias::Zero => vec![weight],
                },
                ReadoutOperation::LayerNorm(ReadoutLayerNorm { weight, bias, .. }) => {
                    vec![weight, bias]
                }
            })
            .fold(
                BTreeMap::new(),
                |mut device_rows: BTreeMap<String, Vec<Range<u64>>>,
                 ReadoutTensorRows {
                     tensor_name,
                     first_row,
                     row_count,
                 }| {
                    let first_row = u64::from(*first_row);

                    device_rows
                        .entry(tensor_name.clone())
                        .or_default()
                        .push(first_row..first_row.saturating_add(u64::from(row_count.get())));

                    device_rows
                },
            )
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

    fn host_rows(
        LocatedTensor { schema_entry, .. }: &LocatedTensor,
        device_rows: &[Range<u64>],
    ) -> Vec<Range<u64>> {
        let row_count = match schema_entry.shape.as_slice() {
            [] => 1,
            [row_count, ..] => *row_count,
        };
        let mut sorted_device_rows = device_rows.to_vec();

        sorted_device_rows.sort_by_key(|Range { start, .. }| *start);

        let mut host_rows = Vec::new();
        let mut next_row = 0;

        for Range { start, end } in sorted_device_rows {
            if start > next_row {
                host_rows.push(next_row..start);
            }

            next_row = next_row.max(end);
        }

        if next_row < row_count {
            host_rows.push(next_row..row_count);
        }

        host_rows
    }

    fn multi_head_attention(
        &self,
        query_projection: AffineMap,
        output_projection: AffineMap,
    ) -> Result<MultiHeadAttention, ClefError> {
        let width = self.layout.width.get();
        let attention_head_count = self.layout.attention_head_count;

        if width % attention_head_count != 0 {
            return Err(ClefError::WidthNotDivisibleByAttentionHeadCount {
                width,
                attention_head_count: attention_head_count.get(),
            });
        }

        let head_width = width / attention_head_count;

        Ok(MultiHeadAttention {
            query_projection,
            output_projection,
            head_count: usize::from(attention_head_count.get()),
            head_width: usize::from(head_width),
            score_scale: f64::from(head_width).sqrt().recip(),
        })
    }

    fn read_rows(
        located_tensor: &LocatedTensor,
        host_rows: &[Range<u64>],
    ) -> Result<Vec<f64>, ClefError> {
        let TensorSchemaEntry { name, shape, dtype } = &located_tensor.schema_entry;
        let row_element_count = shape.iter().skip(1).product::<u64>();
        let byte_count_overflow = ClefError::HeadTensorRowsByteCountOverflow { name: name.clone() };
        let bytes_not_decodable = ClefError::HeadTensorBytesNotDecodable { name: name.clone() };

        host_rows
            .iter()
            .map(|Range { start, end }| {
                start
                    .checked_mul(row_element_count)
                    .and_then(|start_element| dtype.checked_storage_bytes(start_element))
                    .and_then(|start_byte| {
                        end.checked_sub(*start)
                            .and_then(|row_count| row_count.checked_mul(row_element_count))
                            .and_then(|element_count| dtype.checked_storage_bytes(element_count))
                            .map(|length| TensorByteRange {
                                offset: start_byte,
                                length,
                            })
                    })
            })
            .collect::<Option<Vec<TensorByteRange>>>()
            .ok_or(byte_count_overflow)
            .and_then(|byte_ranges| {
                located_tensor
                    .read_ranges(&byte_ranges)
                    .map_err(ClefError::HeadCheckpointNotLoadable)
            })
            .and_then(|bytes| dtype.decode_to_f64(&bytes).ok_or(bytes_not_decodable))
    }

    fn self_attention(
        &self,
        [in_weight, in_bias, out_weight, out_bias]: [Vec<f64>; 4],
    ) -> Result<SelfAttention, ClefError> {
        let width = usize::from(self.layout.width.get());

        let in_weight_block_length = width.saturating_mul(width);

        Self::three_blocks(&in_weight, in_weight_block_length)
            .ok_or(ClefError::AttentionProjectionNotThreeBlocks {
                block_length: in_weight_block_length,
            })
            .and_then(|[query_weight, key_weight, value_weight]| {
                Self::three_blocks(&in_bias, width)
                    .ok_or(ClefError::AttentionProjectionNotThreeBlocks {
                        block_length: width,
                    })
                    .and_then(|[query_bias, key_bias, value_bias]| {
                        self.multi_head_attention(
                            self.width_projection(query_weight, query_bias),
                            self.width_projection(out_weight, out_bias),
                        )
                        .map(|attention| SelfAttention {
                            attention,
                            key_projection: self.width_projection(key_weight, key_bias),
                            value_projection: self.width_projection(value_weight, value_bias),
                        })
                    })
            })
    }

    fn width_norm(&self, parameters: [Vec<f64>; 2]) -> LayerNorm {
        self.layer_norm(parameters, self.layout.width.get())
    }

    fn width_projection(&self, weight: Vec<f64>, bias: Vec<f64>) -> AffineMap {
        AffineMap {
            weight,
            bias,
            input_width: NonZeroUsize::from(self.layout.width),
        }
    }
}
