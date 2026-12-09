use std::path::Path;

use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::decision_rendering_with_memoized_tokenization::DecisionRenderingWithMemoizedTokenization;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::kev_error::KevError;
use crate::kev_model_variant::KevModelVariant;
use crate::kev_pointer_head::KevPointerHead;
use crate::kev_prompt_format::KevPromptFormat;
use crate::kev_prompt_markers::KevPromptMarkers;

#[derive(Clone, Debug)]
pub struct KevDecisionCodec {
    pub prompt: KevPromptFormat,
    pub pointer_head: KevPointerHead,
    pub tokenizer: ModelTokenizer,
}

impl KevDecisionCodec {
    /// # Errors
    ///
    /// Returns the [`KevError`] of a tokenizer that lacks a prompt marker or cannot encode an option label, or of a pointer head that cannot be read from its checkpoint file.
    pub fn read(
        variant: &dyn KevModelVariant,
        head_path: &Path,
        tokenizer: ModelTokenizer,
    ) -> Result<Self, KevError> {
        KevPromptMarkers::from_tokenizer(&tokenizer)
            .and_then(|markers| {
                KevPromptFormat::new(markers, &tokenizer, variant.max_option_count())
            })
            .and_then(|prompt| {
                KevPointerHead::read(head_path, variant.pointer_head_layout()).map(|pointer_head| {
                    Self {
                        prompt,
                        pointer_head,
                        tokenizer,
                    }
                })
            })
    }
}

impl DecisionCodec for KevDecisionCodec {
    type PendingRound = ();
    type Error = KevError;

    fn advance(
        &self,
        DecisionRequest { questions, .. }: &DecisionRequest,
        &(): &Self::PendingRound,
        row_readout_vectors: &[DecisionRowReadoutVectors],
    ) -> Result<DecisionProgress<Self::PendingRound>, KevError> {
        if row_readout_vectors.len() != questions.len() {
            return Err(KevError::RowOutputCountMismatch {
                row_output_count: row_readout_vectors.len(),
                question_count: questions.len(),
            });
        }

        questions
            .iter()
            .zip(row_readout_vectors)
            .map(|(DecisionQuestion { name, .. }, readout_vectors)| {
                self.pointer_head
                    .option_scores(readout_vectors)
                    .and_then(|scores| {
                        QuestionScores::from_scores(name.clone(), &scores)
                            .map_err(KevError::QuestionScoresInvalid)
                    })
            })
            .collect::<Result<Vec<QuestionScores>, Self::Error>>()
            .map(|question_scores| DecisionProgress::Completed { question_scores })
    }

    fn render_decision_rows(
        &self,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, KevError> {
        self.render_decision_rows_with_memoized_tokenization(
            &mut self.new_memoizing_tokenizer(),
            request,
        )
    }
}

impl DecisionRenderingWithMemoizedTokenization for KevDecisionCodec {
    fn new_memoizing_tokenizer(&self) -> MemoizingTokenizer<'_> {
        MemoizingTokenizer::new(&self.tokenizer)
    }

    fn render_decision_rows_with_memoized_tokenization(
        &self,
        memoizing_tokenizer: &mut MemoizingTokenizer<'_>,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, KevError> {
        self.prompt
            .render_decision_rows(memoizing_tokenizer, request)
            .map(|rows_request| RenderedRound {
                rows_request,
                pending_round: (),
            })
    }
}
