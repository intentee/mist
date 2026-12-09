use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_continuous_batching_engine::completed_decision_rows::CompletedDecisionRows;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_request::decision_request::DecisionRequest;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::tiny_decision_engine_error::TinyDecisionEngineError;

pub struct TinyDecisionEngine<TDecisionCodec> {
    pub engine: InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint>,
    pub decision_codec: TDecisionCodec,
}

impl<TDecisionCodec: DecisionCodec> TinyDecisionEngine<TDecisionCodec> {
    /// # Errors
    ///
    /// Returns the [`TinyDecisionEngineError`] of a decision the codec or the tiny engine rejects.
    pub fn decide(
        &mut self,
        request: &DecisionRequest,
    ) -> Result<Vec<QuestionScores>, TinyDecisionEngineError<TDecisionCodec::Error>> {
        let mut rendered_round = self
            .decision_codec
            .render_decision_rows(request)
            .map_err(TinyDecisionEngineError::DecisionNotRenderable)?;

        loop {
            let RenderedRound {
                rows_request,
                pending_round,
            } = rendered_round;
            let row_readout_vectors = self.read_decision_rows(rows_request)?;

            match self
                .decision_codec
                .advance(request, &pending_round, &row_readout_vectors)
                .map_err(TinyDecisionEngineError::QuestionScoresNotComputable)?
            {
                DecisionProgress::Completed { question_scores } => return Ok(question_scores),
                DecisionProgress::Continued { next_round } => rendered_round = next_round,
            }
        }
    }

    fn read_decision_rows(
        &mut self,
        rows_request: DecisionRowsRequest,
    ) -> Result<Vec<DecisionRowReadoutVectors>, TinyDecisionEngineError<TDecisionCodec::Error>>
    {
        let decision_id = self
            .engine
            .submit_decision_rows(rows_request)
            .map_err(TinyDecisionEngineError::EngineFailedOnSubmission)
            .and_then(|submission| {
                submission.map_err(TinyDecisionEngineError::SubmissionRejected)
            })?;

        loop {
            for CompletedDecisionRows {
                decision_id: completed_decision_id,
                row_readout_vectors,
            } in self
                .engine
                .step()
                .map_err(TinyDecisionEngineError::EngineStepFailed)?
                .completed_decision_rows
            {
                if completed_decision_id == decision_id {
                    return Ok(row_readout_vectors);
                }
            }
        }
    }
}
