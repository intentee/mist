use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use tokio::sync::mpsc;
use tokio::sync::mpsc::Sender;
use tokio::sync::oneshot;
use tokio::sync::watch;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::engine_occupancy::EngineOccupancy;
use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::engine_client_error::EngineClientError;
use crate::engine_command::EngineCommand;
use crate::engine_readiness::EngineReadiness;
use crate::generation_receiver::GenerationReceiver;
use crate::generation_sender::GenerationSender;

const OUTPUT_TOKEN_CHANNEL_CAPACITY: usize = 256;

pub struct EngineClient<TBackend: Backend<Error: 'static>, TTokenConstraint: TokenConstraint> {
    commands: Sender<EngineCommand<TBackend, TTokenConstraint>>,
    readiness: watch::Receiver<EngineReadiness>,
    shutdown_requested: Arc<AtomicBool>,
    served_context_tokens: usize,
}

impl<TBackend, TTokenConstraint> EngineClient<TBackend, TTokenConstraint>
where
    TBackend: Backend<Error: Send + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
{
    #[must_use]
    pub const fn new(
        commands: Sender<EngineCommand<TBackend, TTokenConstraint>>,
        readiness: watch::Receiver<EngineReadiness>,
        shutdown_requested: Arc<AtomicBool>,
        served_context_tokens: usize,
    ) -> Self {
        Self {
            commands,
            readiness,
            shutdown_requested,
            served_context_tokens,
        }
    }

    /// # Errors
    ///
    /// Returns [`EngineClientError::EngineStopped`] when the engine no longer answers.
    pub async fn occupancy(&self) -> Result<EngineOccupancy, EngineClientError<TBackend>> {
        let (reply, occupancy) = oneshot::channel();

        self.send_command(EngineCommand::ReportOccupancy { reply })
            .await;

        occupancy.await.map_err(EngineClientError::EngineStopped)
    }

    #[must_use]
    pub fn readiness(&self) -> EngineReadiness {
        if self.commands.is_closed() {
            EngineReadiness::Stopped
        } else {
            *self.readiness.borrow()
        }
    }

    pub fn request_shutdown(&self) {
        self.shutdown_requested.store(true, Ordering::Release);
        let _: Result<(), _> = self.commands.try_send(EngineCommand::Shutdown);
    }

    #[must_use]
    pub const fn served_context_tokens(&self) -> usize {
        self.served_context_tokens
    }

    /// # Errors
    ///
    /// Returns [`EngineClientError::SubmissionRejected`] when the engine rejects the request, or [`EngineClientError::EngineStopped`] when the engine no longer answers.
    pub async fn submit_generation(
        &self,
        request: GenerationRequest<TTokenConstraint>,
    ) -> Result<GenerationReceiver<TTokenConstraint::Error>, EngineClientError<TBackend>> {
        let (output_token_sender, output_tokens) = mpsc::channel(OUTPUT_TOKEN_CHANNEL_CAPACITY);
        let (outcome_sender, outcome) = oneshot::channel();
        let (reply, generation_id) = oneshot::channel();

        self.send_command(EngineCommand::Submit {
            request,
            generation_sender: GenerationSender {
                output_tokens: output_token_sender,
                outcome: outcome_sender,
            },
            reply,
        })
        .await;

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
        let _: Result<watch::Ref<'_, EngineReadiness>, watch::error::RecvError> = self
            .readiness
            .wait_for(|readiness| *readiness != EngineReadiness::WarmingUp)
            .await;

        *self.readiness.borrow()
    }

    async fn send_command(&self, command: EngineCommand<TBackend, TTokenConstraint>) {
        if let Err(undelivered_command) = self.commands.send(command).await {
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
            shutdown_requested: Arc::clone(&self.shutdown_requested),
            served_context_tokens: self.served_context_tokens,
        }
    }
}
