use std::collections::BTreeMap;
use std::convert;
use std::iter;

use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::oneshot;
use tokio::sync::watch;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::completed_decision_rows::CompletedDecisionRows;
use mist_continuous_batching_engine::decision_id::DecisionId;
use mist_continuous_batching_engine::engine_step_events::EngineStepEvents;
use mist_continuous_batching_engine::generation_event::GenerationEvent;
use mist_continuous_batching_engine::generation_id::GenerationId;
use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_engine_client::engine_command::EngineCommand;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_client::generation_sender::GenerationSender;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

use crate::engine_thread_error::EngineThreadError;
use crate::engine_warmup::EngineWarmup;

pub struct EngineLoop<TBackend: Backend, TTokenConstraint: TokenConstraint> {
    pub engine: InferenceEngine<TBackend, TTokenConstraint>,
    pub commands: UnboundedReceiver<EngineCommand<TBackend, TTokenConstraint>>,
    pub readiness: watch::Sender<EngineReadiness>,
    pub generation_senders: BTreeMap<GenerationId, GenerationSender<TTokenConstraint::Error>>,
    pub decision_row_readout_vectors_senders:
        BTreeMap<DecisionId, oneshot::Sender<Vec<DecisionRowReadoutVectors>>>,
}

impl<TBackend: Backend<Error: 'static>, TTokenConstraint: TokenConstraint>
    EngineLoop<TBackend, TTokenConstraint>
{
    pub fn run(
        mut self,
        engine_warmup: EngineWarmup<TTokenConstraint>,
    ) -> Result<TBackend, EngineThreadError<TBackend, TTokenConstraint::Error>> {
        let outcome = self
            .warm_up(engine_warmup)
            .and_then(|()| self.serve_commands());

        self.readiness.send_replace(EngineReadiness::Stopped);

        outcome.map(|()| self.engine.into_backend())
    }

    fn handle_command(
        &mut self,
        command: EngineCommand<TBackend, TTokenConstraint>,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        match command {
            EngineCommand::Submit {
                request,
                generation_sender,
                reply,
            } => self
                .engine
                .submit_generation(request)
                .map_err(EngineThreadError::InferenceEngineFailed)
                .map(|submission| {
                    if let Ok(generation_id) = &submission {
                        self.generation_senders
                            .insert(*generation_id, generation_sender);
                    }

                    reply.send(submission).ok();
                }),
            EngineCommand::SubmitDecisionRows {
                request,
                row_readout_vectors,
                reply,
            } => self
                .engine
                .submit_decision_rows(request)
                .map_err(EngineThreadError::InferenceEngineFailed)
                .map(|submission| {
                    if let Ok(decision_id) = &submission {
                        self.decision_row_readout_vectors_senders
                            .insert(*decision_id, row_readout_vectors);
                    }

                    reply.send(submission).ok();
                }),
            EngineCommand::ReportOccupancy { reply } => {
                reply.send(self.engine.occupancy()).ok();

                Ok(())
            }
            EngineCommand::Shutdown => {
                self.commands.close();

                Ok(())
            }
        }
    }

    fn route_events(
        &mut self,
        EngineStepEvents {
            completed_decision_rows,
            generation_events,
        }: EngineStepEvents<TTokenConstraint::Error>,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        completed_decision_rows
            .into_iter()
            .try_for_each(
                |CompletedDecisionRows {
                     decision_id,
                     row_readout_vectors,
                 }| {
                    self.decision_row_readout_vectors_senders
                        .remove(&decision_id)
                        .ok_or(EngineThreadError::EventOfUnsubmittedDecision { decision_id })
                        .map(|row_readout_vectors_sender| {
                            row_readout_vectors_sender.send(row_readout_vectors).ok();
                        })
                },
            )
            .and_then(|()| {
                generation_events
                    .into_iter()
                    .try_for_each(|event| match event {
                        GenerationEvent::Ended {
                            generation_id,
                            outcome,
                        } => self
                            .generation_senders
                            .remove(&generation_id)
                            .ok_or(EngineThreadError::EventOfUnsubmittedGeneration {
                                generation_id,
                            })
                            .map(
                                |GenerationSender {
                                     outcome: outcome_sender,
                                     ..
                                 }| {
                                    outcome_sender.send(outcome).ok();
                                },
                            ),
                        GenerationEvent::TokenGenerated {
                            generation_id,
                            output_token,
                        } => self
                            .generation_senders
                            .get(&generation_id)
                            .ok_or(EngineThreadError::EventOfUnsubmittedGeneration {
                                generation_id,
                            })
                            .map(|GenerationSender { output_tokens, .. }| {
                                output_tokens.send(output_token).ok();
                            }),
                    })
            })
    }

    fn run_next_iteration(
        &mut self,
    ) -> Option<Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>>> {
        match self.commands.try_recv() {
            Ok(command) => Some(self.handle_command(command)),
            Err(TryRecvError::Empty | TryRecvError::Disconnected) if self.engine.has_work() => {
                Some(self.step_and_route_events())
            }
            Err(TryRecvError::Empty) => self
                .commands
                .blocking_recv()
                .map(|command| self.handle_command(command)),
            Err(TryRecvError::Disconnected) => None,
        }
    }

    fn serve_commands(
        &mut self,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        iter::from_fn(|| self.run_next_iteration()).collect()
    }

    fn step_and_route_events(
        &mut self,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        self.engine
            .step()
            .map_err(EngineThreadError::InferenceEngineFailed)
            .and_then(|events| self.route_events(events))
    }

    fn warm_up(
        &mut self,
        engine_warmup: EngineWarmup<TTokenConstraint>,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        match engine_warmup {
            EngineWarmup::DecisionRows(decision_rows_request) => self
                .engine
                .submit_decision_rows(decision_rows_request)
                .map(|submission| submission.map(drop)),
            EngineWarmup::Generation(generation_request) => self
                .engine
                .submit_generation(generation_request)
                .map(|submission| submission.map(drop)),
        }
        .and_then(convert::identity)
        .map_err(EngineThreadError::InferenceEngineFailed)?;

        while self.engine.has_work() {
            self.engine
                .step()
                .map_err(EngineThreadError::InferenceEngineFailed)?
                .generation_events
                .into_iter()
                .try_for_each(|event| match event {
                    GenerationEvent::Ended {
                        outcome: GenerationOutcome::Failed { failure },
                        ..
                    } => Err(EngineThreadError::WarmupGenerationFailed { failure }),
                    GenerationEvent::Ended {
                        outcome: GenerationOutcome::Finished { .. },
                        ..
                    }
                    | GenerationEvent::TokenGenerated { .. } => Ok(()),
                })?;
        }

        self.readiness.send_replace(EngineReadiness::Ready);

        Ok(())
    }
}
