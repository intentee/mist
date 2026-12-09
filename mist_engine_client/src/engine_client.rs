use tokio::sync::mpsc;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;
use tokio::sync::watch;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::engine_occupancy::EngineOccupancy;
use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::engine_client_error::EngineClientError;
use crate::engine_command::EngineCommand;
use crate::engine_readiness::EngineReadiness;
use crate::generation_receiver::GenerationReceiver;
use crate::generation_sender::GenerationSender;

pub struct EngineClient<TBackend: Backend<Error: 'static>, TTokenConstraint: TokenConstraint> {
    commands: UnboundedSender<EngineCommand<TBackend, TTokenConstraint>>,
    readiness: watch::Receiver<EngineReadiness>,
}

impl<TBackend, TTokenConstraint> EngineClient<TBackend, TTokenConstraint>
where
    TBackend: Backend<Error: Send + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
{
    #[must_use]
    pub const fn new(
        commands: UnboundedSender<EngineCommand<TBackend, TTokenConstraint>>,
        readiness: watch::Receiver<EngineReadiness>,
    ) -> Self {
        Self {
            commands,
            readiness,
        }
    }

    /// # Errors
    ///
    /// Returns [`EngineClientError::EngineStopped`] when the engine no longer answers.
    pub async fn occupancy(&self) -> Result<EngineOccupancy, EngineClientError<TBackend>> {
        let (reply, occupancy) = oneshot::channel();

        self.send_command(EngineCommand::ReportOccupancy { reply });

        occupancy.await.map_err(EngineClientError::EngineStopped)
    }

    #[must_use]
    pub fn readiness(&self) -> EngineReadiness {
        *self.readiness.borrow()
    }

    pub fn request_shutdown(&self) {
        self.send_command(EngineCommand::Shutdown);
    }

    /// # Errors
    ///
    /// Returns [`EngineClientError::SubmissionRejected`] when the engine rejects the request, or [`EngineClientError::EngineStopped`] when the engine no longer answers.
    pub async fn submit_decision_rows(
        &self,
        request: DecisionRowsRequest,
    ) -> Result<oneshot::Receiver<Vec<DecisionRowReadoutVectors>>, EngineClientError<TBackend>>
    {
        let (row_readout_vectors_sender, row_readout_vectors) = oneshot::channel();
        let (reply, decision_id) = oneshot::channel();

        self.send_command(EngineCommand::SubmitDecisionRows {
            request,
            row_readout_vectors: row_readout_vectors_sender,
            reply,
        });

        decision_id
            .await
            .map_err(EngineClientError::EngineStopped)?
            .map(|_| row_readout_vectors)
            .map_err(EngineClientError::SubmissionRejected)
    }

    /// # Errors
    ///
    /// Returns [`EngineClientError::SubmissionRejected`] when the engine rejects the request, or [`EngineClientError::EngineStopped`] when the engine no longer answers.
    pub async fn submit_generation(
        &self,
        request: GenerationRequest<TTokenConstraint>,
    ) -> Result<GenerationReceiver<TTokenConstraint::Error>, EngineClientError<TBackend>> {
        let (output_token_sender, output_tokens) = mpsc::unbounded_channel();
        let (outcome_sender, outcome) = oneshot::channel();
        let (reply, generation_id) = oneshot::channel();

        self.send_command(EngineCommand::Submit {
            request,
            generation_sender: GenerationSender {
                output_tokens: output_token_sender,
                outcome: outcome_sender,
            },
            reply,
        });

        generation_id
            .await
            .map_err(EngineClientError::EngineStopped)?
            .map(|generation_id| GenerationReceiver {
                generation_id,
                output_tokens,
                outcome,
            })
            .map_err(EngineClientError::SubmissionRejected)
    }

    pub async fn until_ready(&mut self) -> EngineReadiness {
        drop(
            self.readiness
                .wait_for(|readiness| *readiness != EngineReadiness::WarmingUp)
                .await,
        );

        *self.readiness.borrow()
    }

    fn send_command(&self, command: EngineCommand<TBackend, TTokenConstraint>) {
        if let Err(undelivered_command) = self.commands.send(command) {
            drop(undelivered_command);
        }
    }
}

impl<TBackend: Backend<Error: 'static>, TTokenConstraint: TokenConstraint> Clone
    for EngineClient<TBackend, TTokenConstraint>
{
    fn clone(&self) -> Self {
        Self {
            commands: self.commands.clone(),
            readiness: self.readiness.clone(),
        }
    }
}
