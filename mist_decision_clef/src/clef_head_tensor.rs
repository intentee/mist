use crate::clef_affine_parameter::ClefAffineParameter;
use crate::clef_evidence_routing_layer_tensor::ClefEvidenceRoutingLayerTensor;
use crate::clef_field_decoder_layer_tensor::ClefFieldDecoderLayerTensor;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClefHeadTensor {
    HiddenNorm(ClefAffineParameter),
    MemoryProjection,
    QuestionProjection,
    OptionQuestionProjection,
    GlobalProjection,
    OptionContextProjection,
    OptionLexicalProjection,
    TypeEmbedding,
    EvidenceRoutingLayer {
        layer_index: u16,
        tensor: ClefEvidenceRoutingLayerTensor,
    },
    OptionSummaryNorm(ClefAffineParameter),
    FieldDecoderLayer {
        layer_index: u16,
        tensor: ClefFieldDecoderLayerTensor,
    },
    FieldNorm(ClefAffineParameter),
    OptionNorm(ClefAffineParameter),
    ResidualScorerHidden(ClefAffineParameter),
    ResidualScorerOutput(ClefAffineParameter),
    PriorLogitScale,
    JointLogitScale,
    ResidualGate,
}

impl ClefHeadTensor {
    #[must_use]
    pub fn checkpoint_name(self) -> String {
        match self {
            Self::HiddenNorm(parameter) => format!("hidden_norm.{}", parameter.checkpoint_suffix()),
            Self::MemoryProjection => "memory_projection.weight".to_owned(),
            Self::QuestionProjection => "question_projection.weight".to_owned(),
            Self::OptionQuestionProjection => "option_question_projection.weight".to_owned(),
            Self::GlobalProjection => "global_projection.weight".to_owned(),
            Self::OptionContextProjection => "option_context_projection.weight".to_owned(),
            Self::OptionLexicalProjection => "option_lexical_projection.weight".to_owned(),
            Self::TypeEmbedding => "type_embedding.weight".to_owned(),
            Self::EvidenceRoutingLayer {
                layer_index,
                tensor,
            } => format!(
                "evidence_layers.{layer_index}.{}",
                tensor.checkpoint_suffix()
            ),
            Self::OptionSummaryNorm(parameter) => {
                format!("option_summary_norm.{}", parameter.checkpoint_suffix())
            }
            Self::FieldDecoderLayer {
                layer_index,
                tensor,
            } => format!("layers.{layer_index}.{}", tensor.checkpoint_suffix()),
            Self::FieldNorm(parameter) => format!("field_norm.{}", parameter.checkpoint_suffix()),
            Self::OptionNorm(parameter) => format!("option_norm.{}", parameter.checkpoint_suffix()),
            Self::ResidualScorerHidden(parameter) => {
                format!("residual_scorer.0.{}", parameter.checkpoint_suffix())
            }
            Self::ResidualScorerOutput(parameter) => {
                format!("residual_scorer.3.{}", parameter.checkpoint_suffix())
            }
            Self::PriorLogitScale => "prior_logit_scale".to_owned(),
            Self::JointLogitScale => "joint_logit_scale".to_owned(),
            Self::ResidualGate => "residual_gate".to_owned(),
        }
    }
}
