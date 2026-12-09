use std::path::PathBuf;

use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::decision_rendering_with_memoized_tokenization::DecisionRenderingWithMemoizedTokenization;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::decision2_error::Decision2Error;
use crate::decision2_head::Decision2Head;
use crate::decision2_model_variant::Decision2ModelVariant;
use crate::decision2_prompt_encoder::Decision2PromptEncoder;
use crate::decision2_prompt_format::Decision2PromptFormat;
use crate::decision2_score_bias::Decision2ScoreBias;

pub struct Decision2DecisionCodec {
    pub prompt_format: Decision2PromptFormat,
    pub head: Decision2Head,
    pub score_bias: Decision2ScoreBias,
    pub readout_temperature: f64,
    pub prompt_encoder: Decision2PromptEncoder,
}

impl Decision2DecisionCodec {
    /// # Errors
    ///
    /// Returns the [`Decision2Error`] of a head or score bias that cannot be read from the checkpoint files, or of a tokenizer that cannot encode the decision suffix.
    pub fn read(
        variant: &dyn Decision2ModelVariant,
        head_shard_paths: &[PathBuf],
        score_bias_paths: &[PathBuf],
        tokenizer: ModelTokenizer,
    ) -> Result<Self, Decision2Error> {
        Decision2Head::read(head_shard_paths, variant.head_layout()).and_then(|head| {
            Decision2ScoreBias::read(score_bias_paths, variant.prompt_format()).and_then(
                |score_bias| {
                    Decision2PromptEncoder::new(tokenizer).map(|prompt_encoder| Self {
                        prompt_format: *variant.prompt_format(),
                        head,
                        score_bias,
                        readout_temperature: variant.readout_temperature(),
                        prompt_encoder,
                    })
                },
            )
        })
    }
}

impl DecisionCodec for Decision2DecisionCodec {
    type PendingRound = ();
    type Error = Decision2Error;

    fn advance(
        &self,
        DecisionRequest { questions, .. }: &DecisionRequest,
        &(): &Self::PendingRound,
        row_readout_vectors: &[DecisionRowReadoutVectors],
    ) -> Result<DecisionProgress<Self::PendingRound>, Self::Error> {
        if row_readout_vectors.len() != questions.len() {
            return Err(Decision2Error::RowReadoutCountMismatch {
                row_readout_count: row_readout_vectors.len(),
                question_count: questions.len(),
            });
        }

        questions
            .iter()
            .zip(row_readout_vectors)
            .map(|(DecisionQuestion { name, kind, .. }, readout_vectors)| {
                self.head.option_logits(readout_vectors).and_then(|logits| {
                    let biased_logits = match kind {
                        DecisionQuestionKind::Score { levels } => {
                            self.score_bias.biased_logits(levels.len(), logits)
                        }
                        DecisionQuestionKind::Choice { .. }
                        | DecisionQuestionKind::YesOrNo { .. } => logits,
                    };

                    QuestionScores::from_scores(
                        name.clone(),
                        &biased_logits
                            .iter()
                            .map(|logit| logit / self.readout_temperature)
                            .collect::<Vec<f64>>(),
                    )
                    .map_err(Decision2Error::QuestionScoresInvalid)
                })
            })
            .collect::<Result<Vec<QuestionScores>, Self::Error>>()
            .map(|question_scores| DecisionProgress::Completed { question_scores })
    }

    fn render_decision_rows(
        &self,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, Self::Error> {
        self.render_decision_rows_with_memoized_tokenization(
            &mut self.new_memoizing_tokenizer(),
            request,
        )
    }
}

impl DecisionRenderingWithMemoizedTokenization for Decision2DecisionCodec {
    fn new_memoizing_tokenizer(&self) -> MemoizingTokenizer<'_> {
        MemoizingTokenizer::new(&self.prompt_encoder.tokenizer)
    }

    fn render_decision_rows_with_memoized_tokenization(
        &self,
        memoizing_tokenizer: &mut MemoizingTokenizer<'_>,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, Self::Error> {
        self.prompt_format
            .render_decision_rows(&self.prompt_encoder, memoizing_tokenizer, request)
            .map(|rows_request| RenderedRound {
                rows_request,
                pending_round: (),
            })
    }
}
