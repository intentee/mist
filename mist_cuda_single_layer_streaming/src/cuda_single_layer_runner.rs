use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::iter;
use std::num::NonZeroU32;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend_profile::BackendProfile;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::cuda_kernels_and_arena::CudaKernelsAndArena;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda::weight_upload_encodings::WeightUploadEncodings;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_inference_engine::completed_decision_rows::CompletedDecisionRows;
use mist_inference_engine::decision_id::DecisionId;
use mist_inference_engine::engine_step_events::EngineStepEvents;
use mist_inference_engine::inference_engine::InferenceEngine;
use mist_inference_engine::inference_engine_plan::InferenceEnginePlan;
use mist_inference_engine::validated_decision_rows_request::ValidatedDecisionRowsRequest;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use crate::cuda_single_layer_pass::CudaSingleLayerPass;
use crate::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;

type SingleLayerEngine = InferenceEngine<CudaBackend, LlguidanceTokenConstraint>;

type ReadoutVectorsOfEachDecision = BTreeMap<DecisionId, Vec<DecisionRowReadoutVectors>>;

struct BackendAndReadoutsAfterPasses {
    backend: CudaBackend,
    readout_vectors_of_each_request_in_pass_order: Vec<Vec<DecisionRowReadoutVectors>>,
}

#[derive(Clone)]
struct EnginePlanAndCacheCapacity {
    engine_plan: Arc<InferenceEnginePlan>,
    cache_capacity: CudaCacheCapacity,
}

pub struct CudaSingleLayerRunner<'run> {
    variant: &'run dyn ModelVariant,
    single_layer_memory_budget_bytes: u64,
    activation_row_count: NonZeroU32,
    step_capacity: CudaBackendStepCapacity,
    row_index_token_ids: Arc<AllowedTokenIdSet>,
    weight_upload_encodings: WeightUploadEncodings,
    engine_plan_and_cache_capacity_of_each_profile: Vec<EnginePlanAndCacheCapacity>,
    arena_between_runs: Option<CudaDeviceAllocation>,
}

impl<'run> CudaSingleLayerRunner<'run> {
    #[must_use]
    pub fn new(
        variant: &'run dyn ModelVariant,
        single_layer_memory_budget_bytes: u64,
        activation_row_count: NonZeroU32,
        step_capacity: CudaBackendStepCapacity,
        tensors_identical_in_every_loaded_checkpoint: BTreeSet<String>,
    ) -> Self {
        Self {
            variant,
            single_layer_memory_budget_bytes,
            activation_row_count,
            step_capacity,
            row_index_token_ids: Arc::new(Self::row_index_token_ids(activation_row_count)),
            weight_upload_encodings:
                WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(
                    tensors_identical_in_every_loaded_checkpoint,
                ),
            engine_plan_and_cache_capacity_of_each_profile: Vec::new(),
            arena_between_runs: None,
        }
    }

    /// # Errors
    ///
    /// Returns [`CudaSingleLayerStreamingError::SingleLayerArenaNotFreed`] when the device does not free the arena the single-layer backends shared.
    pub fn released(self, device: &CudaDevice) -> Result<(), CudaSingleLayerStreamingError> {
        self.arena_between_runs.map_or(Ok(()), |arena| {
            device
                .free_memory(arena)
                .map_err(CudaSingleLayerStreamingError::SingleLayerArenaNotFreed)
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaSingleLayerStreamingError`] of a single-layer backend the device cannot reserve, plan, load or repurpose, of a request or step the engine rejects or cannot run, or of a request whose decision rows never complete.
    pub fn run<'passes>(
        &mut self,
        kernels: CudaKernels,
        single_layer_layout: &DecoderLayout,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        first_pass: &mut CudaSingleLayerPass<'passes>,
        later_passes: &mut [CudaSingleLayerPass<'passes>],
    ) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingError> {
        match self.arena_between_runs.take() {
            Some(arena) => ReservedCudaBackend::in_arena(
                CudaKernelsAndArena { kernels, arena },
                single_layer_layout,
                CudaLogitReadout::Disabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                &self.step_capacity,
                first_pass.forward_pass_purpose,
            ),
            None => ReservedCudaBackend::reserve(
                kernels,
                single_layer_layout,
                CudaLogitReadout::Disabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                self.single_layer_memory_budget_bytes,
                &self.step_capacity,
                first_pass.forward_pass_purpose,
            ),
        }
        .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotReserved)
        .and_then(|reserved_backend| {
            self.engine_plan_and_cache_capacity_of_profile(&reserved_backend.fixed_memory.profile)
                .and_then(
                    |EnginePlanAndCacheCapacity {
                         engine_plan,
                         cache_capacity,
                     }| {
                        CudaBackend::load(
                            reserved_backend,
                            checkpoint,
                            cache_capacity,
                            Arc::clone(&self.row_index_token_ids),
                            &mut self.weight_upload_encodings,
                        )
                        .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotLoaded)
                        .and_then(|backend| {
                            iter::once(first_pass)
                                .chain(later_passes.iter_mut())
                                .try_fold(
                                    BackendAndReadoutsAfterPasses {
                                        backend,
                                        readout_vectors_of_each_request_in_pass_order: Vec::new(),
                                    },
                                    |backend_after_passes, pass| {
                                        Self::backend_and_readouts_after_pass(
                                            backend_after_passes,
                                            &engine_plan,
                                            pass,
                                        )
                                    },
                                )
                        })
                    },
                )
        })
        .map(
            |BackendAndReadoutsAfterPasses {
                 backend,
                 readout_vectors_of_each_request_in_pass_order,
             }| {
                let CudaKernelsAndArena { kernels, arena } = backend.into_kernels_and_arena();

                self.arena_between_runs = Some(arena);

                CudaDecisionRowReadouts {
                    kernels,
                    readout_vectors_of_each_request: readout_vectors_of_each_request_in_pass_order,
                }
            },
        )
    }

    /// # Errors
    ///
    /// Returns [`CudaSingleLayerStreamingError::LayerOutsideTheDecoder`] when the layout has no layer at the index.
    pub fn single_layer_layout(
        &self,
        decoder_layout: &DecoderLayout,
        layer_index: usize,
    ) -> Result<DecoderLayout, CudaSingleLayerStreamingError> {
        decoder_layout
            .single_layer(layer_index, self.activation_row_count)
            .ok_or(CudaSingleLayerStreamingError::LayerOutsideTheDecoder { layer_index })
    }

    fn backend_and_readouts_after_pass(
        BackendAndReadoutsAfterPasses {
            backend,
            mut readout_vectors_of_each_request_in_pass_order,
        }: BackendAndReadoutsAfterPasses,
        engine_plan: &InferenceEnginePlan,
        pass: &mut CudaSingleLayerPass<'_>,
    ) -> Result<BackendAndReadoutsAfterPasses, CudaSingleLayerStreamingError> {
        backend
            .repurposed(pass.forward_pass_purpose)
            .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotRepurposed)
            .and_then(|backend| {
                SingleLayerEngine::new(backend, engine_plan)
                    .map_err(CudaSingleLayerStreamingError::EngineNotCreated)
            })
            .and_then(|mut engine| {
                Self::readout_vectors_of_each_request(&mut engine, pass).map(|pass_readouts| {
                    readout_vectors_of_each_request_in_pass_order.extend(pass_readouts);

                    BackendAndReadoutsAfterPasses {
                        backend: engine.into_backend(),
                        readout_vectors_of_each_request_in_pass_order,
                    }
                })
            })
    }

    fn engine_plan_and_cache_capacity_of_profile(
        &mut self,
        profile: &BackendProfile,
    ) -> Result<EnginePlanAndCacheCapacity, CudaSingleLayerStreamingError> {
        match self
            .engine_plan_and_cache_capacity_of_each_profile
            .iter()
            .find(|EnginePlanAndCacheCapacity { engine_plan, .. }| {
                engine_plan.backend_profile == *profile
            }) {
            Some(engine_plan_and_cache_capacity) => Ok(engine_plan_and_cache_capacity.clone()),
            None => CapacityPlan::new(self.variant, self.single_layer_memory_budget_bytes, profile)
                .map_err(CudaSingleLayerStreamingError::SingleLayerCapacityNotPlanned)
                .and_then(|capacity_plan| {
                    CudaBackend::cache_capacity_of_plan(&capacity_plan)
                        .map_err(CudaSingleLayerStreamingError::SingleLayerCacheCapacityNotDerived)
                        .and_then(|cache_capacity| {
                            InferenceEnginePlan::new(&capacity_plan, profile)
                                .map_err(|source| {
                                    CudaSingleLayerStreamingError::SingleLayerEngineNotPlanned(
                                        Box::new(source),
                                    )
                                })
                                .map(|engine_plan| EnginePlanAndCacheCapacity {
                                    engine_plan: Arc::new(engine_plan),
                                    cache_capacity,
                                })
                        })
                })
                .inspect(|engine_plan_and_cache_capacity| {
                    self.engine_plan_and_cache_capacity_of_each_profile
                        .push(engine_plan_and_cache_capacity.clone());
                }),
        }
    }

    fn readout_vectors_of_each_request(
        engine: &mut SingleLayerEngine,
        CudaSingleLayerPass {
            requests,
            validated_requests_of_each_validation_context,
            ..
        }: &mut CudaSingleLayerPass<'_>,
    ) -> Result<Vec<Vec<DecisionRowReadoutVectors>>, CudaSingleLayerStreamingError> {
        let validation_context_of_engine = engine.decision_rows_validation_context();
        let validated_for_engine =
            |ValidatedDecisionRowsRequest {
                 validation_context, ..
             }: &&ValidatedDecisionRowsRequest| {
                *validation_context == validation_context_of_engine
            };
        let mut completed = ReadoutVectorsOfEachDecision::new();

        if !validated_requests_of_each_validation_context
            .iter()
            .any(|validated_request| validated_for_engine(&validated_request))
        {
            requests
                .iter()
                .enumerate()
                .map(|(request_index, request)| {
                    engine
                        .validated_decision_rows(request.clone())
                        .map_err(
                            |source| CudaSingleLayerStreamingError::RequestNotValidated {
                                request_index,
                                source: Box::new(source),
                            },
                        )
                })
                .collect::<Result<Vec<ValidatedDecisionRowsRequest>, _>>()
                .map(|newly_validated_requests| {
                    validated_requests_of_each_validation_context.extend(newly_validated_requests);
                })?;
        }

        validated_requests_of_each_validation_context
            .iter()
            .filter(validated_for_engine)
            .enumerate()
            .map(|(request_index, validated_request)| {
                Self::submit_retrying_while_over_capacity(
                    engine,
                    request_index,
                    validated_request,
                    &mut completed,
                )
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

    fn row_index_token_ids(activation_row_count: NonZeroU32) -> AllowedTokenIdSet {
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
        request_index: usize,
        validated_request: &ValidatedDecisionRowsRequest,
        completed: &mut ReadoutVectorsOfEachDecision,
    ) -> Result<DecisionId, CudaSingleLayerStreamingError> {
        match engine.submit_validated_decision_rows(validated_request) {
            Ok(decision_id) => Ok(decision_id),
            Err(rejection) if rejection.is_over_capacity() => {
                Self::step_collecting_decision_rows(engine, completed).and_then(|()| {
                    Self::submit_retrying_while_over_capacity(
                        engine,
                        request_index,
                        validated_request,
                        completed,
                    )
                })
            }
            Err(source) => Err(CudaSingleLayerStreamingError::RequestNotSubmitted {
                request_index,
                source: Box::new(source),
            }),
        }
    }
}
