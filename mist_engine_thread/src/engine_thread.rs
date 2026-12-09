use std::collections::BTreeMap;
use std::panic;
use std::thread;

use tokio::sync::mpsc;
use tokio::sync::watch;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_engine_client::engine_client::EngineClient;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::engine_loop::EngineLoop;
use crate::engine_thread_error::EngineThreadError;
use crate::engine_warmup::EngineWarmup;
use crate::unjoined_engine_thread::UnjoinedEngineThread;

pub struct EngineThread<
    TBackend: Backend<Error: Send + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
> {
    engine_client: EngineClient<TBackend, TTokenConstraint>,
    unjoined_engine_thread: Option<UnjoinedEngineThread<TBackend, TTokenConstraint>>,
}

impl<TBackend, TTokenConstraint> EngineThread<TBackend, TTokenConstraint>
where
    TBackend: Backend<Error: Send + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
{
    /// # Errors
    ///
    /// Returns [`EngineThreadError::ThreadNotSpawnable`] when the operating system refuses the engine thread.
    pub fn start(
        engine: InferenceEngine<TBackend, TTokenConstraint>,
        engine_warmup: EngineWarmup<TTokenConstraint>,
    ) -> Result<Self, EngineThreadError<TBackend, TTokenConstraint::Error>> {
        let (command_sender, commands) = mpsc::unbounded_channel();
        let (readiness_sender, readiness) = watch::channel(EngineReadiness::WarmingUp);

        thread::Builder::new()
            .name("mist-engine".to_owned())
            .spawn(move || {
                EngineLoop {
                    engine,
                    commands,
                    readiness: readiness_sender,
                    generation_senders: BTreeMap::new(),
                    decision_row_readout_vectors_senders: BTreeMap::new(),
                }
                .run(engine_warmup)
            })
            .map(|engine_thread| Self {
                engine_client: EngineClient::new(command_sender, readiness),
                unjoined_engine_thread: Some(UnjoinedEngineThread {
                    join_handle: engine_thread,
                }),
            })
            .map_err(EngineThreadError::ThreadNotSpawnable)
    }

    /// # Errors
    ///
    /// Returns the [`EngineThreadError`] the engine thread stopped with before its readiness was observed, or [`EngineThreadError::ShutDownBeforeReadinessObserved`] when a shutdown request stopped it cleanly before its readiness was observed, after joining the engine thread and dropping the backend it returned.
    pub async fn until_ready(
        self,
    ) -> Result<Self, EngineThreadError<TBackend, TTokenConstraint::Error>> {
        match self.client().until_ready().await {
            EngineReadiness::Ready => Ok(self),
            EngineReadiness::Stopped | EngineReadiness::WarmingUp => self
                .shutdown()
                .and(Err(EngineThreadError::ShutDownBeforeReadinessObserved)),
        }
    }

    #[must_use]
    pub fn client(&self) -> EngineClient<TBackend, TTokenConstraint> {
        self.engine_client.clone()
    }

    /// # Errors
    ///
    /// Returns the [`EngineThreadError`] the engine thread stopped with: [`EngineThreadError::InferenceEngineFailed`] when the engine failed, [`EngineThreadError::WarmupGenerationFailed`] when its warm-up generation failed, [`EngineThreadError::EventOfUnsubmittedDecision`] or [`EngineThreadError::EventOfUnsubmittedGeneration`] when the engine reported a request no command submitted, or [`EngineThreadError::ThreadPanicked`] when the thread panicked.
    pub fn shutdown(
        mut self,
    ) -> Result<TBackend, EngineThreadError<TBackend, TTokenConstraint::Error>> {
        self.engine_client.request_shutdown();

        self.unjoined_engine_thread
            .take()
            .ok_or(EngineThreadError::ThreadAlreadyJoined)
            .and_then(|UnjoinedEngineThread { join_handle }| {
                join_handle
                    .join()
                    .map_err(EngineThreadError::ThreadPanicked)
                    .and_then(|outcome| outcome)
            })
    }
}

impl<TBackend, TTokenConstraint> Drop for EngineThread<TBackend, TTokenConstraint>
where
    TBackend: Backend<Error: Send + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
{
    fn drop(&mut self) {
        if let Some(UnjoinedEngineThread { join_handle }) = self.unjoined_engine_thread.take() {
            self.engine_client.request_shutdown();

            let Ok(_unobserved_engine_outcome) = join_handle.join().map_err(panic::resume_unwind);
        }
    }
}
