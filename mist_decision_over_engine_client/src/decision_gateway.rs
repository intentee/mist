use mist_backend::backend::Backend;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_request::decision_request::DecisionRequest;
use mist_engine_client::engine_client::EngineClient;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::decision_gateway_error::DecisionGatewayError;

pub struct DecisionGateway<
    TBackend: Backend<Error: 'static>,
    TTokenConstraint: TokenConstraint,
    TDecisionCodec,
> {
    pub engine_client: EngineClient<TBackend, TTokenConstraint>,
    pub decision_codec: TDecisionCodec,
}

impl<TBackend, TTokenConstraint, TDecisionCodec>
    DecisionGateway<TBackend, TTokenConstraint, TDecisionCodec>
where
    TBackend: Backend<Error: Send + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
    TDecisionCodec: DecisionCodec<Error: Send> + Sync,
{
    /// # Errors
    ///
    /// Returns the [`DecisionGatewayError`] of a request the codec cannot render, that the engine does not take or stops reading out, or whose readout the codec cannot score.
    pub async fn decide(
        &self,
        request: &DecisionRequest,
    ) -> Result<Vec<QuestionScores>, DecisionGatewayError<TBackend, TDecisionCodec::Error>> {
        let mut rendered_round = self
            .decision_codec
            .render_decision_rows(request)
            .map_err(DecisionGatewayError::DecisionNotRenderable)?;

        loop {
            match self.decision_round(request, rendered_round).await? {
                DecisionProgress::Completed { question_scores } => return Ok(question_scores),
                DecisionProgress::Continued { next_round } => rendered_round = next_round,
            }
        }
    }

    async fn decision_round(
        &self,
        request: &DecisionRequest,
        RenderedRound {
            rows_request,
            pending_round,
        }: RenderedRound<TDecisionCodec::PendingRound>,
    ) -> Result<
        DecisionProgress<TDecisionCodec::PendingRound>,
        DecisionGatewayError<TBackend, TDecisionCodec::Error>,
    > {
        self.engine_client
            .submit_decision_rows(rows_request)
            .await
            .map_err(DecisionGatewayError::SubmissionFailed)?
            .await
            .map_err(DecisionGatewayError::EngineStoppedDuringDecision)
            .and_then(|row_readout_vectors| {
                self.decision_codec
                    .advance(request, &pending_round, &row_readout_vectors)
                    .map_err(DecisionGatewayError::QuestionScoresNotComputable)
            })
    }
}
