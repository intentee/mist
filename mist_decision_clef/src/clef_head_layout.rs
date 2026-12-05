use std::num::NonZeroU16;
use std::num::NonZeroU32;

use mist_dtype::dtype::Dtype;
use mist_readout_program::readout_affine::ReadoutAffine;
use mist_readout_program::readout_bias::ReadoutBias;
use mist_readout_program::readout_instruction::ReadoutInstruction;
use mist_readout_program::readout_layer_norm::ReadoutLayerNorm;
use mist_readout_program::readout_operation::ReadoutOperation;
use mist_readout_program::readout_plane::ReadoutPlane;
use mist_readout_program::readout_plane_disposition::ReadoutPlaneDisposition;
use mist_readout_program::readout_program::ReadoutProgram;
use mist_readout_program::readout_tensor_rows::ReadoutTensorRows;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::clef_affine_parameter::ClefAffineParameter;
use crate::clef_attention_parameter::ClefAttentionParameter;
use crate::clef_error::ClefError;
use crate::clef_evidence_routing_layer_tensor::ClefEvidenceRoutingLayerTensor;
use crate::clef_field_decoder_layer_tensor::ClefFieldDecoderLayerTensor;
use crate::clef_head_tensor::ClefHeadTensor;
use crate::clef_head_tensor_widths::ClefHeadTensorWidths;
use crate::constants::ATTENTION_IN_PROJECTION_BLOCK_COUNT;
use crate::constants::QUESTION_TYPE_COUNT;
use crate::constants::RESIDUAL_FEATURE_BLOCK_COUNT;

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
    pub fn checked_tensor_schemas(&self) -> Option<ConsumedAndIgnoredTensorSchemas> {
        self.checked_tensor_widths()
            .map(|tensor_widths| ConsumedAndIgnoredTensorSchemas {
                consumed: TensorSchema {
                    entries: self
                        .tensors()
                        .into_iter()
                        .map(|tensor| {
                            TensorSchemaEntry::new(
                                tensor.checkpoint_name(),
                                Self::tensor_shape(tensor_widths, tensor),
                                self.dtype,
                            )
                        })
                        .collect(),
                },
                ignored: TensorSchema {
                    entries: Vec::new(),
                },
            })
    }

    /// # Errors
    ///
    /// Returns [`ClefError::ReadoutProgramNotValid`] when the layout's widths do not form a valid readout program.
    pub fn readout_program(&self) -> Result<ReadoutProgram, ClefError> {
        let hidden_dimension = NonZeroU32::from(self.hidden_dimension);
        let memory = ReadoutPlane::InstructionOutput {
            instruction_index: 1,
        };
        let mut instructions = vec![
            self.layer_norm_step(
                ReadoutPlane::FinalHiddenStates,
                ClefHeadTensor::HiddenNorm,
                hidden_dimension,
                ReadoutPlaneDisposition::Returned,
            ),
            ReadoutInstruction {
                operation: ReadoutOperation::Affine(ReadoutAffine {
                    input: ReadoutPlane::InstructionOutput {
                        instruction_index: 0,
                    },
                    input_width: hidden_dimension,
                    weight: Self::whole_rows(
                        ClefHeadTensor::MemoryProjection,
                        NonZeroU32::from(self.width),
                    ),
                    bias: ReadoutBias::Zero,
                }),
                disposition: ReadoutPlaneDisposition::Intermediate,
            },
        ];

        for layer_index in 0..self.evidence_routing_layer_count {
            let tensor = |tensor| ClefHeadTensor::EvidenceRoutingLayer {
                layer_index,
                tensor,
            };
            let normalized_memory = ReadoutPlane::InstructionOutput {
                instruction_index: instructions.len(),
            };

            instructions.push(self.layer_norm_step(
                memory,
                |parameter| tensor(ClefEvidenceRoutingLayerTensor::MemoryNorm(parameter)),
                NonZeroU32::from(self.width),
                ReadoutPlaneDisposition::Intermediate,
            ));
            instructions.extend(self.key_and_value_steps(
                normalized_memory,
                tensor(ClefEvidenceRoutingLayerTensor::Attention(
                    ClefAttentionParameter::InProjectionWeight,
                )),
                tensor(ClefEvidenceRoutingLayerTensor::Attention(
                    ClefAttentionParameter::InProjectionBias,
                )),
            ));
        }

        for layer_index in 0..self.field_decoder_layer_count {
            let tensor = |tensor| ClefHeadTensor::FieldDecoderLayer {
                layer_index,
                tensor,
            };

            instructions.extend(self.key_and_value_steps(
                memory,
                tensor(ClefFieldDecoderLayerTensor::CrossAttention(
                    ClefAttentionParameter::InProjectionWeight,
                )),
                tensor(ClefFieldDecoderLayerTensor::CrossAttention(
                    ClefAttentionParameter::InProjectionBias,
                )),
            ));
        }

        ReadoutProgram::new(hidden_dimension, instructions)
            .map_err(ClefError::ReadoutProgramNotValid)
    }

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

    fn checked_tensor_widths(&self) -> Option<ClefHeadTensorWidths> {
        let joint_head_hidden = u64::from(self.width.get());

        joint_head_hidden
            .checked_mul(u64::from(ATTENTION_IN_PROJECTION_BLOCK_COUNT.get()))
            .and_then(|attention_in_projection_output| {
                joint_head_hidden
                    .checked_mul(u64::from(RESIDUAL_FEATURE_BLOCK_COUNT.get()))
                    .map(|residual_scorer_input| ClefHeadTensorWidths {
                        backbone_hidden: u64::from(self.hidden_dimension.get()),
                        joint_head_hidden,
                        feedforward: u64::from(self.feedforward_width.get()),
                        attention_in_projection_output,
                        residual_scorer_input,
                    })
            })
    }

    fn key_and_value_steps(
        &self,
        input: ReadoutPlane,
        weight: ClefHeadTensor,
        bias: ClefHeadTensor,
    ) -> [ReadoutInstruction; 2] {
        let width = NonZeroU32::from(self.width);

        [1_u32, 2].map(|block_index| {
            let block = |tensor: ClefHeadTensor| ReadoutTensorRows {
                tensor_name: tensor.checkpoint_name(),
                first_row: width.get().saturating_mul(block_index),
                row_count: width,
            };

            ReadoutInstruction {
                operation: ReadoutOperation::Affine(ReadoutAffine {
                    input,
                    input_width: width,
                    weight: block(weight),
                    bias: ReadoutBias::Rows(block(bias)),
                }),
                disposition: ReadoutPlaneDisposition::Returned,
            }
        })
    }

    fn layer_norm_step(
        &self,
        input: ReadoutPlane,
        tensor: impl Fn(ClefAffineParameter) -> ClefHeadTensor,
        width: NonZeroU32,
        disposition: ReadoutPlaneDisposition,
    ) -> ReadoutInstruction {
        ReadoutInstruction {
            operation: ReadoutOperation::LayerNorm(ReadoutLayerNorm {
                input,
                weight: Self::whole_rows(tensor(ClefAffineParameter::Weight), width),
                bias: Self::whole_rows(tensor(ClefAffineParameter::Bias), width),
                epsilon: self.layer_norm_epsilon,
            }),
            disposition,
        }
    }

    fn tensor_shape(
        ClefHeadTensorWidths {
            backbone_hidden: hidden,
            joint_head_hidden: width,
            feedforward,
            attention_in_projection_output,
            residual_scorer_input,
        }: ClefHeadTensorWidths,
        tensor: ClefHeadTensor,
    ) -> Vec<u64> {
        let affine_shape = |parameter, rows: u64, columns: u64| match parameter {
            ClefAffineParameter::Weight => vec![rows, columns],
            ClefAffineParameter::Bias => vec![rows],
        };
        let norm_shape = |rows: u64| vec![rows];

        let attention_shape = |parameter| match parameter {
            ClefAttentionParameter::InProjectionWeight => {
                vec![attention_in_projection_output, width]
            }
            ClefAttentionParameter::InProjectionBias => vec![attention_in_projection_output],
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
            ClefHeadTensor::TypeEmbedding => vec![u64::from(QUESTION_TYPE_COUNT.get()), width],
            ClefHeadTensor::EvidenceRoutingLayer { tensor, .. } => match tensor {
                ClefEvidenceRoutingLayerTensor::QueryNorm(_)
                | ClefEvidenceRoutingLayerTensor::MemoryNorm(_)
                | ClefEvidenceRoutingLayerTensor::FeedforwardNorm(_) => norm_shape(width),
                ClefEvidenceRoutingLayerTensor::Attention(parameter) => attention_shape(parameter),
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
                affine_shape(parameter, width, residual_scorer_input)
            }
            ClefHeadTensor::ResidualScorerOutput(parameter) => affine_shape(parameter, 1, width),
            ClefHeadTensor::PriorLogitScale
            | ClefHeadTensor::JointLogitScale
            | ClefHeadTensor::ResidualGate => Vec::new(),
        }
    }

    fn whole_rows(tensor: ClefHeadTensor, row_count: NonZeroU32) -> ReadoutTensorRows {
        ReadoutTensorRows {
            tensor_name: tensor.checkpoint_name(),
            first_row: 0,
            row_count,
        }
    }
}
