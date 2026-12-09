use std::collections::BTreeMap;

use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_head_program_ir::readout_program::ReadoutProgram;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_request::DecisionRequest;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::clef_error::ClefError;
use crate::clef_joint_head::ClefJointHead;
use crate::clef_model_variant::ClefModelVariant;
use crate::clef_option_lexical_vectors::ClefOptionLexicalVectors;
use crate::clef_output_embeddings::ClefOutputEmbeddings;
use crate::clef_pending_round::ClefPendingRound;
use crate::clef_prompt_format::ClefPromptFormat;
use crate::request_ordered_logit::RequestOrderedLogit;

pub struct ClefDecisionCodec {
    head: ClefJointHead,
    output_embeddings: ClefOutputEmbeddings,
    prompt_format: ClefPromptFormat,
    tokenizer: ModelTokenizer,
    fixed_lexical_vectors: BTreeMap<Vec<u32>, ClefOptionLexicalVectors>,
}

impl ClefDecisionCodec {
    /// # Errors
    ///
    /// Returns [`ClefError::MarkerNotInVocabulary`] when the tokenizer lacks a chat marker of the Clef prompt, [`ClefError::FixedPromptTextNotEncodable`] when it cannot encode a constant text of the prompt, or the [`ClefError`] of a fixed option whose tokens have no output embedding rows.
    pub fn new(
        tokenizer: ModelTokenizer,
        head: ClefJointHead,
        output_embeddings: ClefOutputEmbeddings,
    ) -> Result<Self, ClefError> {
        ClefPromptFormat::new(&tokenizer).and_then(|prompt_format| {
            let mut decoded_output_embedding_rows = BTreeMap::new();
            let fixed_lexical_vectors = [
                &prompt_format.field.undescribed_affirmative_option,
                &prompt_format.field.undescribed_negative_option,
            ]
            .into_iter()
            .try_fold(
                BTreeMap::new(),
                |mut fixed_lexical_vectors, span_token_ids| {
                    head.option_lexical_vectors(
                        span_token_ids,
                        &output_embeddings,
                        &mut decoded_output_embedding_rows,
                    )
                    .map(|lexical_option| {
                        fixed_lexical_vectors.insert(span_token_ids.clone(), lexical_option);

                        fixed_lexical_vectors
                    })
                },
            );

            fixed_lexical_vectors.map(|fixed_lexical_vectors| Self {
                head,
                output_embeddings,
                prompt_format,
                tokenizer,
                fixed_lexical_vectors,
            })
        })
    }

    /// # Errors
    ///
    /// Returns the [`ClefError`] of a tokenizer that lacks a chat marker or cannot encode a constant text of the prompt, or of a joint head or output embeddings that cannot be read from their validated checkpoints.
    pub fn read(
        variant: &dyn ClefModelVariant,
        backbone_checkpoint: &ValidatedSafetensorsCheckpoint,
        head_checkpoint: &ValidatedSafetensorsCheckpoint,
        readout_program: &ReadoutProgram,
        tokenizer: ModelTokenizer,
    ) -> Result<Self, ClefError> {
        ClefJointHead::read(head_checkpoint, *variant.head_layout(), readout_program).and_then(
            |head| {
                ClefOutputEmbeddings::read(variant.backbone_architecture(), backbone_checkpoint)
                    .and_then(|output_embeddings| Self::new(tokenizer, head, output_embeddings))
            },
        )
    }
}

impl DecisionCodec for ClefDecisionCodec {
    type PendingRound = ClefPendingRound;
    type Error = ClefError;

    fn advance(
        &self,
        DecisionRequest { questions, .. }: &DecisionRequest,
        pending_round: &Self::PendingRound,
        row_readout_vectors: &[DecisionRowReadoutVectors],
    ) -> Result<DecisionProgress<Self::PendingRound>, Self::Error> {
        let [DecisionRowReadoutVectors { vectors }] = row_readout_vectors else {
            return Err(ClefError::RowReadoutCountMismatch {
                row_readout_count: row_readout_vectors.len(),
            });
        };

        self.head
            .question_logits(
                vectors,
                pending_round,
                &self.output_embeddings,
                &self.fixed_lexical_vectors,
            )?
            .into_iter()
            .zip(questions.iter().zip(&pending_round.questions))
            .map(
                |(logits, (DecisionQuestion { name, .. }, question_spans))| {
                    let mut request_ordered_logits: Vec<RequestOrderedLogit> = question_spans
                        .option_request_indices
                        .iter()
                        .zip(logits)
                        .map(|(&request_index, logit)| RequestOrderedLogit {
                            request_index,
                            logit,
                        })
                        .collect();

                    request_ordered_logits
                        .sort_by_key(|&RequestOrderedLogit { request_index, .. }| request_index);

                    QuestionScores::from_scores(
                        name.clone(),
                        &request_ordered_logits
                            .iter()
                            .map(|&RequestOrderedLogit { logit, .. }| logit)
                            .collect::<Vec<f64>>(),
                    )
                    .map_err(ClefError::QuestionScoresInvalid)
                },
            )
            .collect::<Result<Vec<QuestionScores>, Self::Error>>()
            .map(|question_scores| DecisionProgress::Completed { question_scores })
    }

    fn render_decision_rows(
        &self,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, Self::Error> {
        self.prompt_format
            .render_decision_rows(&self.tokenizer, request)
    }
}
