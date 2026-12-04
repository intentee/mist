use std::collections::BTreeMap;
use std::iter;
use std::num::NonZeroU32;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_inference_engine::completed_decision_rows::CompletedDecisionRows;
use mist_inference_engine::decision_id::DecisionId;
use mist_inference_engine::engine_step_events::EngineStepEvents;
use mist_inference_engine::inference_engine::InferenceEngine;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use crate::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;

type SingleLayerEngine = InferenceEngine<CudaBackend, LlguidanceTokenConstraint>;

type ReadoutVectorsOfEachDecision = BTreeMap<DecisionId, Vec<DecisionRowReadoutVectors>>;

#[derive(Clone)]
pub struct CudaSingleLayerRunner<'run> {
    variant: &'run dyn ModelVariant,
    single_layer_memory_budget_bytes: u64,
    requests: &'run [DecisionRowsRequest],
    activation_row_count: NonZeroU32,
    activation_row_token_ids: Arc<AllowedTokenIdSet>,
}

impl<'run> CudaSingleLayerRunner<'run> {
    #[must_use]
    pub fn new(
        variant: &'run dyn ModelVariant,
        single_layer_memory_budget_bytes: u64,
        requests: &'run [DecisionRowsRequest],
        activation_row_count: NonZeroU32,
    ) -> Self {
        Self {
            variant,
            single_layer_memory_budget_bytes,
            requests,
            activation_row_count,
            activation_row_token_ids: Arc::new(Self::token_ids_of_activation_rows(
                activation_row_count,
            )),
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaSingleLayerStreamingError`] of a single-layer backend the device cannot reserve, plan or load, of a request or step the engine rejects or cannot run, or of a request whose decision rows never complete.
    pub fn run(
        &self,
        kernels: CudaKernels,
        single_layer_weights: &CudaModelWeights,
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingError> {
        ReservedCudaBackend::reserve(
            kernels,
            &single_layer_weights.decoder_layout,
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            self.single_layer_memory_budget_bytes,
            self.variant.max_context_tokens(),
            forward_pass_purpose,
        )
        .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotReserved)
        .and_then(|reserved_backend| {
            CapacityPlan::new(
                self.variant,
                self.single_layer_memory_budget_bytes,
                &reserved_backend.fixed_memory.profile,
            )
            .map_err(CudaSingleLayerStreamingError::SingleLayerCapacityNotPlanned)
            .and_then(|capacity_plan| {
                CudaBackend::load(
                    reserved_backend,
                    single_layer_weights,
                    &capacity_plan,
                    Arc::clone(&self.activation_row_token_ids),
                )
                .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotLoaded)
                .and_then(|backend| {
                    SingleLayerEngine::new(backend, &capacity_plan)
                        .map_err(CudaSingleLayerStreamingError::EngineNotCreated)
                })
            })
        })
        .and_then(|mut engine| {
            self.completed_decision_rows(&mut engine)
                .and_then(|readout_vectors_of_each_request| {
                    engine
                        .into_backend()
                        .unload()
                        .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotUnloaded)
                        .map(|kernels| CudaDecisionRowReadouts {
                            kernels,
                            readout_vectors_of_each_request,
                        })
                })
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaSingleLayerStreamingError::LayerOutsideTheDecoder`] when the layout has no layer at the index.
    pub fn single_layer_weights(
        &self,
        decoder_layout: &DecoderLayout,
        layer_index: usize,
        checkpoint: &ValidatedSafetensorsCheckpoint,
    ) -> Result<CudaModelWeights, CudaSingleLayerStreamingError> {
        decoder_layout
            .single_layer(layer_index, self.activation_row_count)
            .map(|single_layer_layout| CudaModelWeights {
                decoder_layout: single_layer_layout,
                checkpoints: vec![checkpoint.clone()],
            })
            .ok_or(CudaSingleLayerStreamingError::LayerOutsideTheDecoder { layer_index })
    }

    fn completed_decision_rows(
        &self,
        engine: &mut SingleLayerEngine,
    ) -> Result<Vec<Vec<DecisionRowReadoutVectors>>, CudaSingleLayerStreamingError> {
        let mut completed = ReadoutVectorsOfEachDecision::new();

        self.requests
            .iter()
            .map(|request| {
                Self::submit_retrying_while_over_capacity(engine, request, &mut completed)
            })
            .collect::<Result<Vec<DecisionId>, CudaSingleLayerStreamingError>>()
            .and_then(|decision_ids| {
                Self::steps_until_idle(engine, &mut completed).and_then(|()| {
                    decision_ids
                        .iter()
                        .enumerate()
                        .map(|(request_index, decision_id)| {
                            completed.remove(decision_id).ok_or(
                                CudaSingleLayerStreamingError::DecisionRowsNotCompleted {
                                    request_index,
                                },
                            )
                        })
                        .collect()
                })
            })
    }

    fn step_collecting_decision_rows(
        engine: &mut SingleLayerEngine,
        completed: &mut ReadoutVectorsOfEachDecision,
    ) -> Result<(), CudaSingleLayerStreamingError> {
        engine
            .step()
            .map_err(CudaSingleLayerStreamingError::StepNotRun)
            .map(
                |EngineStepEvents {
                     completed_decision_rows,
                     ..
                 }| {
                    for CompletedDecisionRows {
                        decision_id,
                        row_readout_vectors,
                    } in completed_decision_rows
                    {
                        completed.insert(decision_id, row_readout_vectors);
                    }
                },
            )
    }

    fn steps_until_idle(
        engine: &mut SingleLayerEngine,
        completed: &mut ReadoutVectorsOfEachDecision,
    ) -> Result<(), CudaSingleLayerStreamingError> {
        iter::from_fn(|| {
            engine
                .has_work()
                .then(|| Self::step_collecting_decision_rows(engine, completed))
        })
        .collect()
    }

    fn submit_retrying_while_over_capacity(
        engine: &mut SingleLayerEngine,
        request: &DecisionRowsRequest,
        completed: &mut ReadoutVectorsOfEachDecision,
    ) -> Result<DecisionId, CudaSingleLayerStreamingError> {
        match engine.submit_decision_rows(request.clone()) {
            Ok(decision_id) => Ok(decision_id),
            Err(rejection) if rejection.is_over_capacity() => {
                Self::step_collecting_decision_rows(engine, completed).and_then(|()| {
                    Self::submit_retrying_while_over_capacity(engine, request, completed)
                })
            }
            Err(rejection) => Err(CudaSingleLayerStreamingError::RequestNotSubmitted(
                rejection,
            )),
        }
    }

    fn token_ids_of_activation_rows(activation_row_count: NonZeroU32) -> AllowedTokenIdSet {
        let row_count = activation_row_count.get();

        AllowedTokenIdSet {
            bit_words: (0..row_count.div_ceil(u32::BITS))
                .map(|word| {
                    let rows_in_word = row_count.saturating_sub(word.saturating_mul(u32::BITS));

                    1_u32
                        .checked_shl(rows_in_word)
                        .map_or(u32::MAX, |bit_past_the_rows| {
                            bit_past_the_rows.wrapping_sub(1)
                        })
                })
                .collect(),
        }
    }
}
