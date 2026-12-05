use std::slice;

use mist_decision_clef::clef_decision_codec::ClefDecisionCodec;
use mist_decision_clef::clef_joint_head::ClefJointHead;
use mist_decision_clef::clef_output_embeddings::ClefOutputEmbeddings;
use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
use mist_readout_program_reference::reference_readout_program::ReferenceReadoutProgram;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::explicit_tensor::ExplicitTensor;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::tiny_clef_error::TinyClefError;
use crate::tiny_clef_head_layout::tiny_clef_head_layout;
use crate::tiny_untied_byte_level_architecture::tiny_untied_byte_level_architecture;

pub struct PriorOnlyClef {
    pub decision_codec: ClefDecisionCodec,
    pub readout_program: ReferenceReadoutProgram,
}

impl PriorOnlyClef {
    /// # Errors
    ///
    /// Returns the [`TinyClefError`] of a head or backbone shard that cannot be written, validated or read.
    pub fn write() -> Result<Self, TinyClefError> {
        let head_layout = tiny_clef_head_layout();
        let head_tensor_schemas = head_layout
            .checked_tensor_schemas()
            .ok_or(TinyClefError::HeadSchemaArithmeticOverflow)?;
        let head_shard = head_tensor_schemas
            .consumed
            .entries
            .iter()
            .map(|TensorSchemaEntry { name, shape, .. }| {
                usize::try_from(shape.iter().product::<u64>())
                    .map(|element_count| ExplicitTensor {
                        name: name.clone(),
                        values: if name == "hidden_norm.weight" {
                            vec![1.0; element_count]
                        } else {
                            vec![0.0; element_count]
                        },
                    })
                    .map_err(TinyClefError::HeadTensorSizeExceedsUsize)
            })
            .collect::<Result<Vec<ExplicitTensor>, TinyClefError>>()
            .and_then(|tensors| {
                WrittenShard::write_explicit(&head_tensor_schemas, &tensors)
                    .map_err(TinyClefError::ShardNotWritten)
            })?;
        let architecture = tiny_untied_byte_level_architecture();
        let DecoderLayoutAndTensorSchemas {
            tensor_schemas: backbone_tensor_schemas,
            ..
        } = architecture
            .checked_decoder_layout_and_tensor_schemas()
            .ok_or(TinyClefError::BackboneLayoutAndSchemasNotDerivable)?;
        let backbone_shard = WrittenShard::write_explicit(
            &backbone_tensor_schemas,
            &[ExplicitTensor {
                name: Qwen3_5TensorName::LmHead.checkpoint_name(&architecture.checkpoint_layout),
                values: (0_u32..272)
                    .flat_map(|token_id| {
                        if token_id.is_multiple_of(2) {
                            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        } else {
                            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        }
                    })
                    .collect(),
            }],
        )
        .map_err(TinyClefError::ShardNotWritten)?;
        let backbone_checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &backbone_tensor_schemas,
            slice::from_ref(&backbone_shard.path),
        )
        .map_err(TinyClefError::BackboneNotValidated)?;

        let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
            .map(
                |OpenedTokenizer {
                     model_tokenizer, ..
                 }| model_tokenizer,
            )
            .map_err(TinyClefError::TokenizerNotOpenable)?;

        let head_checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &head_tensor_schemas,
            slice::from_ref(&head_shard.path),
        )
        .map_err(TinyClefError::HeadNotValidated)?;
        let readout_program = head_layout.readout_program().map_err(TinyClefError::Clef)?;
        let reference_readout_program =
            ReferenceReadoutProgram::read(&readout_program, &head_checkpoint)
                .map_err(TinyClefError::ReadoutProgramNotReadable)?;

        ClefJointHead::read(&head_checkpoint, head_layout, &readout_program)
            .and_then(|head| {
                ClefOutputEmbeddings::read(&architecture, &backbone_checkpoint).and_then(
                    |output_embeddings| ClefDecisionCodec::new(tokenizer, head, output_embeddings),
                )
            })
            .map_err(TinyClefError::Clef)
            .map(|decision_codec| Self {
                decision_codec,
                readout_program: reference_readout_program,
            })
    }
}
