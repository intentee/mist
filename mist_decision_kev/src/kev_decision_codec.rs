use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_progress::DecisionProgress;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::question_scores::QuestionScores;
use mist_decision::rendered_round::RenderedRound;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::kev_error::KevError;
use crate::kev_pointer_head::KevPointerHead;
use crate::kev_prompt_format::KevPromptFormat;

#[derive(Clone, Debug)]
pub struct KevDecisionCodec {
    pub prompt: KevPromptFormat,
    pub pointer_head: KevPointerHead,
    pub tokenizer: ModelTokenizer,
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
        self.prompt
            .render_decision_rows(&self.tokenizer, request)
            .map(|rows_request| RenderedRound {
                rows_request,
                pending_round: (),
            })
    }
}
