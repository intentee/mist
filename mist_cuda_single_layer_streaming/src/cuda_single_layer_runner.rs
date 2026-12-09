use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::iter;
use std::num::NonZeroU32;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend_cuda::arena_bound_cuda_backend_state::ArenaBoundCudaBackendState;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_parts::CudaBackendParts;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::kernel_families_and_arena::KernelFamiliesAndArena;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_continuous_batching_engine::completed_decision_rows::CompletedDecisionRows;
use mist_continuous_batching_engine::decision_id::DecisionId;
use mist_continuous_batching_engine::engine_step_events::EngineStepEvents;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_continuous_batching_engine::validated_decision_rows_request::ValidatedDecisionRowsRequest;
use mist_cuda_arena_layout::cuda_cache_capacity::CudaCacheCapacity;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::layout_canonicalization::LayoutCanonicalization;
use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;

use crate::arena_and_cached_layer_backends::ArenaAndCachedLayerBackends;
use crate::cached_layer_backend::CachedLayerBackend;
use crate::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use crate::cuda_single_layer_pass::CudaSingleLayerPass;
use crate::cuda_single_layer_requests::CudaSingleLayerRequests;
use crate::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;
use crate::purpose_round_launches::PurposeRoundLaunches;
use crate::validated_requests_of_validation_context::ValidatedRequestsOfValidationContext;

type SingleLayerEngine = InferenceEngine<CudaBackend, LlguidanceTokenConstraint>;

type ReadoutVectorsOfEachDecision = BTreeMap<DecisionId, Vec<DecisionRowReadoutVectors>>;

struct BackendAndReadoutsAfterPasses {
    backend: CudaBackend,
    readout_vectors_of_each_request_in_pass_order: Vec<Vec<DecisionRowReadoutVectors>>,
    round_launches_of_each_purpose: Vec<PurposeRoundLaunches>,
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
    weight_upload_encoder: WeightUploadEncoder,
    engine_plan_and_cache_capacity_of_each_profile: Vec<EnginePlanAndCacheCapacity>,
    arena_and_cached_layer_backends: Option<ArenaAndCachedLayerBackends>,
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
            row_index_token_ids: Arc::new(AllowedTokenIdSet::every_token_id_below(
                activation_row_count,
            )),
            weight_upload_encoder:
                WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(
                    tensors_identical_in_every_loaded_checkpoint,
                ),
            engine_plan_and_cache_capacity_of_each_profile: Vec::new(),
            arena_and_cached_layer_backends: None,
        }
    }

    /// # Errors
    ///
    /// Returns [`CudaSingleLayerStreamingError::SingleLayerArenaNotFreed`] when the device does not free the arena the single-layer backends shared.
    pub fn released(self, device: &CudaDevice) -> Result<(), CudaSingleLayerStreamingError> {
        self.arena_and_cached_layer_backends.map_or(
            Ok(()),
            |ArenaAndCachedLayerBackends { arena, .. }| {
                device
                    .free_memory(arena)
                    .map_err(CudaSingleLayerStreamingError::SingleLayerArenaNotFreed)
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaSingleLayerStreamingError`] of a single-layer backend that cannot be reserved, planned, loaded, reloaded or repurposed, of a backend state that names a tensor its layer's layout does not, of a cached backend state that names a canonical tensor the reloaded layer's layout canonicalization does not hold, of an engine it cannot create over a backend, of a request or step the engine rejects or cannot run, or of a request whose decision rows never complete.
    pub fn run<'passes, 'requests>(
        &mut self,
        kernels: KernelFamilies,
        single_layer_layout: &DecoderLayout,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        first_pass: &mut CudaSingleLayerPass<'passes, 'requests>,
        later_passes: &mut [CudaSingleLayerPass<'passes, 'requests>],
    ) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingError> {
        let layout_canonicalization = LayoutCanonicalization::of_layout(single_layer_layout);
        let first_pass_purpose = first_pass.forward_pass_purpose;
        let mut cached_layer_backends = Vec::new();
        let arena = self.arena_and_cached_layer_backends.take().map(
            |ArenaAndCachedLayerBackends {
                 arena,
                 cached_layer_backends: cached_in_arena,
             }| {
                cached_layer_backends = cached_in_arena;

                arena
            },
        );
        let cached_layer_backend = cached_layer_backends
            .iter()
            .position(
                |CachedLayerBackend {
                     canonically_named_layout: cached_layout,
                     first_pass_purpose: cached_first_pass_purpose,
                     ..
                 }| {
                    *cached_layout == layout_canonicalization.canonically_named_layout
                        && *cached_first_pass_purpose == first_pass_purpose
                },
            )
            .map(|index| cached_layer_backends.swap_remove(index));

        match (&cached_layer_backend, arena) {
            (Some(cached), Some(arena)) => self.reloaded_backend(
                cached,
                &layout_canonicalization,
                KernelFamiliesAndArena { kernels, arena },
                checkpoint,
            ),
            (_, arena) => self.loaded_backend(
                kernels,
                arena,
                single_layer_layout,
                checkpoint,
                first_pass_purpose,
            ),
        }
        .and_then(|backend| {
            let round_launches_of_each_purpose =
                Self::round_launches_to_start_from(cached_layer_backend.as_ref(), &backend);

            self.engine_plan_and_cache_capacity_of_profile(&backend.profile())
                .and_then(|EnginePlanAndCacheCapacity { engine_plan, .. }| {
                    iter::once(first_pass)
                        .chain(later_passes.iter_mut())
                        .try_fold(
                            BackendAndReadoutsAfterPasses {
                                backend,
                                readout_vectors_of_each_request_in_pass_order: Vec::new(),
                                round_launches_of_each_purpose,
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
        })
        .and_then(
            |BackendAndReadoutsAfterPasses {
                 backend,
                 readout_vectors_of_each_request_in_pass_order,
                 round_launches_of_each_purpose,
             }| {
                let CudaBackendParts {
                    state,
                    kernel_families_and_arena: KernelFamiliesAndArena { kernels, arena },
                } = backend.into_parts();

                Self::kept_layer_backend(
                    cached_layer_backend,
                    layout_canonicalization,
                    first_pass_purpose,
                    state,
                    round_launches_of_each_purpose,
                )
                .map(|kept_layer_backend| {
                    cached_layer_backends.push(kept_layer_backend);
                    self.arena_and_cached_layer_backends = Some(ArenaAndCachedLayerBackends {
                        arena,
                        cached_layer_backends,
                    });

                    CudaDecisionRowReadouts {
                        kernels,
                        readout_vectors_of_each_request:
                            readout_vectors_of_each_request_in_pass_order,
                    }
                })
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
            mut round_launches_of_each_purpose,
        }: BackendAndReadoutsAfterPasses,
        engine_plan: &InferenceEnginePlan,
        pass: &mut CudaSingleLayerPass<'_, '_>,
    ) -> Result<BackendAndReadoutsAfterPasses, CudaSingleLayerStreamingError> {
        let forward_pass_purpose = pass.forward_pass_purpose;
        let cached_round_launches = round_launches_of_each_purpose
            .iter()
            .find(
                |PurposeRoundLaunches {
                     forward_pass_purpose: cached_purpose,
                     ..
                 }| *cached_purpose == forward_pass_purpose,
            )
            .map(|PurposeRoundLaunches { round_launches, .. }| round_launches.clone());

        match cached_round_launches {
            Some(round_launches) => {
                Ok(backend.repurposed_with_round_launches(forward_pass_purpose, round_launches))
            }
            None => backend
                .repurposed_with_rebuilt_forward_pass_launches(forward_pass_purpose)
                .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotRepurposed)
                .inspect(|repurposed| {
                    round_launches_of_each_purpose.push(PurposeRoundLaunches {
                        forward_pass_purpose,
                        round_launches: repurposed.round_launches().clone(),
                    });
                }),
        }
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
                    round_launches_of_each_purpose,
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
                                .map_err(Box::new)
                                .map_err(CudaSingleLayerStreamingError::SingleLayerEngineNotPlanned)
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

    fn kept_layer_backend(
        cached_layer_backend: Option<CachedLayerBackend>,
        LayoutCanonicalization {
            canonically_named_layout,
            canonical_name_of_each_tensor,
        }: LayoutCanonicalization,
        first_pass_purpose: CudaForwardPassPurpose,
        backend_state: ArenaBoundCudaBackendState,
        round_launches_of_each_purpose: Vec<PurposeRoundLaunches>,
    ) -> Result<CachedLayerBackend, CudaSingleLayerStreamingError> {
        cached_layer_backend
            .map_or_else(
                || {
                    backend_state
                        .with_mapped_tensor_names(&|tensor_name: String| {
                            canonical_name_of_each_tensor
                                .get(&tensor_name)
                                .cloned()
                                .ok_or(tensor_name)
                        })
                        .map_err(
                            CudaSingleLayerStreamingError::BackendStateTensorNameNotInLayerLayout,
                        )
                        .map(|canonically_named_backend_state| CachedLayerBackend {
                            canonically_named_layout,
                            first_pass_purpose,
                            canonically_named_backend_state,
                            round_launches_of_purposes_other_than_backend_state: Vec::new(),
                        })
                },
                Ok,
            )
            .map(|cache_entry| {
                let purpose_of_backend_state = cache_entry
                    .canonically_named_backend_state
                    .forward_pass_purpose();

                CachedLayerBackend {
                    round_launches_of_purposes_other_than_backend_state:
                        round_launches_of_each_purpose
                            .into_iter()
                            .filter(
                                |PurposeRoundLaunches {
                                     forward_pass_purpose,
                                     ..
                                 }| {
                                    *forward_pass_purpose != purpose_of_backend_state
                                },
                            )
                            .collect(),
                    ..cache_entry
                }
            })
    }

    fn loaded_backend(
        &mut self,
        kernels: KernelFamilies,
        reused_arena: Option<CudaDeviceAllocation>,
        single_layer_layout: &DecoderLayout,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        first_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<CudaBackend, CudaSingleLayerStreamingError> {
        match reused_arena {
            Some(arena) => ReservedCudaBackend::in_arena(
                KernelFamiliesAndArena { kernels, arena },
                single_layer_layout,
                CudaLogitReadout::Disabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                &self.step_capacity,
                first_pass_purpose,
            ),
            None => ReservedCudaBackend::reserve(
                kernels,
                single_layer_layout,
                CudaLogitReadout::Disabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                self.single_layer_memory_budget_bytes,
                &self.step_capacity,
                first_pass_purpose,
            ),
        }
        .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotReserved)
        .and_then(|reserved_backend| {
            self.engine_plan_and_cache_capacity_of_profile(&reserved_backend.fixed_memory.profile)
                .and_then(|EnginePlanAndCacheCapacity { cache_capacity, .. }| {
                    CudaBackend::load(
                        reserved_backend,
                        checkpoint,
                        cache_capacity,
                        Arc::clone(&self.row_index_token_ids),
                        &mut self.weight_upload_encoder,
                    )
                    .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotLoaded)
                })
        })
    }

    fn readout_vectors_of_each_request(
        engine: &mut SingleLayerEngine,
        CudaSingleLayerPass {
            requests:
                CudaSingleLayerRequests {
                    requests,
                    validations_of_each_validation_context,
                },
            ..
        }: &mut CudaSingleLayerPass<'_, '_>,
    ) -> Result<Vec<Vec<DecisionRowReadoutVectors>>, CudaSingleLayerStreamingError> {
        let validation_context = engine.decision_rows_validation_context();
        let validated_for_engine =
            |ValidatedRequestsOfValidationContext {
                 validation_context: context_of_validations,
                 ..
             }: &&ValidatedRequestsOfValidationContext| {
                *context_of_validations == validation_context
            };
        let mut completed = ReadoutVectorsOfEachDecision::new();

        if !validations_of_each_validation_context
            .iter()
            .any(|validations| validated_for_engine(&validations))
        {
            let validated_requests = Self::validated_requests(
                engine,
                requests,
                validations_of_each_validation_context.first(),
            )?;

            validations_of_each_validation_context.push(ValidatedRequestsOfValidationContext {
                validation_context: validation_context.clone(),
                validated_requests,
            });
        }

        validations_of_each_validation_context
            .iter()
            .filter(validated_for_engine)
            .flat_map(
                |ValidatedRequestsOfValidationContext {
                     validated_requests, ..
                 }| validated_requests,
            )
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

    fn reloaded_backend(
        &mut self,
        CachedLayerBackend {
            canonically_named_backend_state,
            ..
        }: &CachedLayerBackend,
        layout_canonicalization: &LayoutCanonicalization,
        kernel_families_and_arena: KernelFamiliesAndArena,
        checkpoint: &ValidatedSafetensorsCheckpoint,
    ) -> Result<CudaBackend, CudaSingleLayerStreamingError> {
        let tensor_name_of_each_canonical_name =
            layout_canonicalization.tensor_name_of_each_canonical_name();

        canonically_named_backend_state
            .clone()
            .with_mapped_tensor_names(&|canonical_name: String| {
                tensor_name_of_each_canonical_name
                    .get(canonical_name.as_str())
                    .map(|&tensor_name| tensor_name.to_owned())
                    .ok_or(canonical_name)
            })
            .map_err(CudaSingleLayerStreamingError::CachedBackendStateCanonicalNameNotInLayoutCanonicalization)
            .and_then(|state| {
                CudaBackend::reloaded(
                    CudaBackendParts {
                        state,
                        kernel_families_and_arena,
                    },
                    checkpoint,
                    &mut self.weight_upload_encoder,
                )
                .map_err(CudaSingleLayerStreamingError::SingleLayerBackendNotReloaded)
            })
    }

    fn round_launches_to_start_from(
        cached_layer_backend: Option<&CachedLayerBackend>,
        backend: &CudaBackend,
    ) -> Vec<PurposeRoundLaunches> {
        cached_layer_backend
            .map_or_else(
                Vec::new,
                |CachedLayerBackend {
                     round_launches_of_purposes_other_than_backend_state,
                     ..
                 }| round_launches_of_purposes_other_than_backend_state.clone(),
            )
            .into_iter()
            .chain(iter::once(PurposeRoundLaunches {
                forward_pass_purpose: backend.forward_pass_purpose(),
                round_launches: backend.round_launches().clone(),
            }))
            .collect()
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
        engine
            .submit_validated_decision_rows(validated_request)
            .map_err(CudaSingleLayerStreamingError::EngineFailedOnSubmission)
            .and_then(|submission| match submission {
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
                Err(source) => Err(CudaSingleLayerStreamingError::RequestRejectedOnSubmission {
                    request_index,
                    source: Box::new(source),
                }),
            })
    }

    fn validated_requests(
        engine: &SingleLayerEngine,
        requests: &[DecisionRowsRequest],
        first_validations: Option<&ValidatedRequestsOfValidationContext>,
    ) -> Result<Vec<ValidatedDecisionRowsRequest>, CudaSingleLayerStreamingError> {
        match first_validations {
            Some(ValidatedRequestsOfValidationContext {
                validated_requests, ..
            }) => validated_requests
                .iter()
                .map(|validated_request| {
                    engine
                        .replanned_decision_rows(validated_request)
                        .map_err(Box::new)
                        .map_err(CudaSingleLayerStreamingError::RequestNotReplanned)
                })
                .collect(),
            None => requests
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
                .collect(),
        }
    }
}
