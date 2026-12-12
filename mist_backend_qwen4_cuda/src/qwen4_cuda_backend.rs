use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_backend::backend::Backend;
use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::token_logit::TokenLogit;

use crate::decode_graph_cache::DecodeGraphCache;
use crate::forward_context::ForwardContext;
use crate::prepared_round::PreparedRound;
use crate::prepared_step_rounds::PreparedStepRounds;
use crate::qwen4_backend_capacity::Qwen4BackendCapacity;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_device_pools::Qwen4DevicePools;
use crate::qwen4_device_weights::Qwen4DeviceWeights;
use crate::qwen4_host_ple_table::Qwen4HostPleTable;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::readout_destination::ReadoutDestination;
use crate::round_readout_kind::RoundReadoutKind;
use crate::slot_preparation::SlotPreparation;
use crate::slot_resident_state::SlotResidentState;
use crate::snapshot_save_op::SnapshotSaveOp;

const MAX_CACHED_DECODE_GRAPHS: usize = 32;
const DECODE_GRAPH_POOL_BYTES: u64 = 128 * 1024 * 1024;

fn decode_graph_batch_size(
    PreparedRound {
        token_count,
        sequence_count,
        conv_chunk_count,
        delta_rule_chunk_count,
        readout_kind,
        readout_row_indices,
        ..
    }: &PreparedRound,
) -> Option<NonZeroU32> {
    let tokens = token_count.get() as usize;
    let is_identity_decode = *token_count == *sequence_count
        && *conv_chunk_count == *token_count
        && *delta_rule_chunk_count == *token_count
        && *readout_kind == RoundReadoutKind::HighestLogit
        && readout_row_indices.len() == tokens
        && readout_row_indices
            .iter()
            .enumerate()
            .all(|(index, &row)| row as usize == index);
    is_identity_decode.then_some(*token_count)
}

fn read_i64_tensor(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
) -> Result<Vec<i64>, Qwen4CudaBackendError> {
    checkpoint
        .tensor(name)
        .and_then(LocatedTensor::read_bytes)
        .map_err(|source| Qwen4CudaBackendError::CheckpointTensorUnreadable {
            name: name.to_owned(),
            source: Box::new(source),
        })
        .and_then(|raw| {
            let (chunks, remainder) = raw.as_chunks::<8>();
            remainder
                .is_empty()
                .then(|| {
                    chunks
                        .iter()
                        .map(|&bytes| i64::from_le_bytes(bytes))
                        .collect()
                })
                .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                    name: name.to_owned(),
                    reason: "I64 tensor byte length is not a multiple of 8",
                })
        })
}

fn load_ngram_hash_parameters(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    &Qwen4ModelDimensions {
        ple_layer_index,
        ple_shard_count,
        eos_token_id,
        ..
    }: &Qwen4ModelDimensions,
) -> Result<Qwen4NgramHashParameters, Qwen4CudaBackendError> {
    let ple_prefix = format!("model.language_model.layers.{ple_layer_index}.ple.ple_embedding");
    let first_shard_name = format!("{ple_prefix}.ngram_embedding.shard_0.weight");

    read_i64_tensor(checkpoint, &format!("{ple_prefix}.layer_multipliers")).and_then(
        |multipliers| {
            read_i64_tensor(checkpoint, &format!("{ple_prefix}.ngram_heads_offsets")).and_then(
                |offsets| {
                    read_i64_tensor(checkpoint, &format!("{ple_prefix}.ngram_heads_vocab_sizes"))
                        .and_then(|vocab_sizes| {
                            checkpoint
                                .tensor(&first_shard_name)
                                .map_err(|source| {
                                    Qwen4CudaBackendError::CheckpointTensorUnreadable {
                                        name: first_shard_name.clone(),
                                        source: Box::new(source),
                                    }
                                })
                                .and_then(|LocatedTensor { schema_entry, .. }| {
                                    schema_entry.shape.first().copied().ok_or_else(|| {
                                        Qwen4CudaBackendError::CheckpointTensorInvalid {
                                            name: first_shard_name.clone(),
                                            reason: "PLE shard tensor has empty shape",
                                        }
                                    })
                                })
                                .and_then(|rows_per_shard| {
                                    rows_per_shard
                                        .checked_mul(u64::from(ple_shard_count.get()))
                                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                })
                                .and_then(|total_rows| {
                                    Qwen4NgramHashParameters::from_checkpoint_buffers(
                                        &multipliers,
                                        &offsets,
                                        &vocab_sizes,
                                        eos_token_id,
                                        total_rows,
                                    )
                                    .map_err(Qwen4CudaBackendError::NgramHash)
                                })
                        })
                },
            )
        },
    )
}

fn build_backend_profile(
    &Qwen4BackendCapacity {
        tokens_per_kv_page,
        max_tokens_per_step,
        max_kv_pages_per_sequence,
        max_sequences_per_step,
        recurrent_state_slot_count,
        recurrent_state_snapshot_slot_count,
        ..
    }: &Qwen4BackendCapacity,
    weights: &Qwen4DeviceWeights,
    host_ple_table: &Qwen4HostPleTable,
    pools: &Qwen4DevicePools,
) -> BackendProfile {
    let tokens_per_kv_page = NonZeroU64::from(tokens_per_kv_page);
    let step_token_budget = NonZeroU64::from(max_tokens_per_step);
    let weights_and_workspace_bytes = weights.byte_count().saturating_add(pools.workspace_bytes());
    let host_pinned_memory_bytes = host_ple_table
        .total_pinned_bytes()
        .saturating_add(pools.pinned_host_bytes());

    BackendProfile {
        tokens_per_kv_page,
        max_kv_pages_per_sequence: u64::from(max_kv_pages_per_sequence.get()),
        step_token_budget,
        batch_row_capacity: u64::from(max_sequences_per_step.get()),
        kv_pages_per_recurrent_state: 0,
        memory_footprint: BackendMemoryFootprint {
            weights_and_workspace_bytes,
            graph_pool_bytes: DECODE_GRAPH_POOL_BYTES,
            host_pinned_memory_bytes,
            bytes_per_kv_page: pools.bytes_per_kv_page,
            bytes_per_recurrent_state_slot: pools.total_recurrent_slot_bytes(),
            bytes_per_recurrent_state_snapshot_slot: pools.total_recurrent_snapshot_slot_bytes(),
            recurrent_state_slot_count: u64::from(recurrent_state_slot_count.get()),
            recurrent_state_snapshot_slot_count: u64::from(recurrent_state_snapshot_slot_count),
        },
    }
}

struct StreamBundle {
    compute: CudaStream,
    transfer: CudaStream,
    ple_ready: CudaEvent,
}

impl StreamBundle {
    fn new(device: &CudaDevice) -> Result<Self, Qwen4CudaBackendError> {
        CudaStream::new(device)
            .and_then(|compute| {
                CudaStream::new(device).and_then(|transfer| {
                    CudaEvent::new(device).map(|ple_ready| Self {
                        compute,
                        transfer,
                        ple_ready,
                    })
                })
            })
            .map_err(Qwen4CudaBackendError::CudaDriver)
    }
}

/// Single-model Qwen4 CUDA inference backend with dual-pool device memory and host-pinned PLE n-gram streaming.
///
/// Field declaration order matters for `Drop`: `compute_stream` and `transfer_stream` drop first
/// (synchronizing all queued GPU work on the owning context), then `ple_ready_event`, `decode_graphs`,
/// `pools`, `host_ple_table`, and `weights`, and finally `kernels` (which releases the primary context).
#[derive(Debug)]
pub struct Qwen4CudaBackend {
    compute_stream: CudaStream,
    transfer_stream: CudaStream,
    ple_ready_event: CudaEvent,
    decode_graphs: DecodeGraphCache,
    pools: Qwen4DevicePools,
    host_ple_table: Qwen4HostPleTable,
    weights: Qwen4DeviceWeights,
    ngram_hash: Qwen4NgramHashParameters,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    slot_states: Vec<SlotResidentState>,
    snapshot_prev_two: Vec<[u32; 2]>,
    dimensions: Qwen4ModelDimensions,
    capacity: Qwen4BackendCapacity,
    profile: BackendProfile,
    kernels: KernelFamilies,
}

impl Qwen4CudaBackend {
    /// Loads all Qwen4 weights, host-pinned PLE n-gram shards, and static dual-pool GPU arenas.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendError`] when configuration, checkpoint tensors, PLE shards,
    /// or CUDA allocations/streams fail. On any failure all acquired allocations are freed.
    pub fn load(
        kernels: KernelFamilies,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        dimensions: Qwen4ModelDimensions,
        precision: Qwen4CheckpointPrecision,
        capacity: Qwen4BackendCapacity,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    ) -> Result<Self, Qwen4CudaBackendError> {
        let loaded = dimensions
            .validate()
            .and_then(|()| capacity.validate(&dimensions))
            .and_then(|()| load_ngram_hash_parameters(checkpoint, &dimensions))
            .and_then(|ngram_hash| {
                let device = kernels.device();
                Qwen4HostPleTable::load(
                    device,
                    checkpoint,
                    &dimensions,
                    precision,
                    capacity.max_tokens_per_step.get() as usize,
                )
                .and_then(|host_ple_table| {
                    StreamBundle::new(device).and_then(|streams| {
                        Qwen4DeviceWeights::load_from_checkpoint(
                            device,
                            checkpoint,
                            &dimensions,
                            precision,
                        )
                        .and_then(|weights| {
                            match Qwen4DevicePools::allocate(
                                device,
                                &dimensions,
                                &capacity,
                                &vocabulary_token_ids,
                            ) {
                                Ok(pools) => {
                                    Ok((ngram_hash, streams, host_ple_table, pools, weights))
                                }
                                Err(err) => {
                                    let _: Result<(), Qwen4CudaBackendError> = weights.free(device);
                                    Err(err)
                                }
                            }
                        })
                    })
                })
            });

        loaded.map(|(ngram_hash, streams, host_ple_table, pools, weights)| {
            let profile = build_backend_profile(&capacity, &weights, &host_ple_table, &pools);
            let slot_states = (0..capacity.recurrent_state_slot_count.get())
                .map(|_| SlotResidentState {
                    kv_pages: Vec::with_capacity(capacity.max_kv_pages_per_sequence.get() as usize),
                    prev_two_tokens: [dimensions.eos_token_id, dimensions.eos_token_id],
                })
                .collect();
            let snapshot_prev_two = vec![
                [dimensions.eos_token_id, dimensions.eos_token_id];
                capacity.recurrent_state_snapshot_slot_count as usize
            ];
            Self {
                decode_graphs: DecodeGraphCache::with_max_batch_and_cached_graphs(
                    capacity.recurrent_state_slot_count.get() as usize,
                    MAX_CACHED_DECODE_GRAPHS,
                ),
                kernels,
                compute_stream: streams.compute,
                transfer_stream: streams.transfer,
                ple_ready_event: streams.ple_ready,
                weights,
                host_ple_table,
                pools,
                ngram_hash,
                vocabulary_token_ids,
                slot_states,
                snapshot_prev_two,
                dimensions,
                capacity,
                profile,
            }
        })
    }

    /// Derives the maximum deterministic serving capacity for `Qwen4-35B-A3B` (`Nvfp4Mixed`) within `memory_budget_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendError::InvalidConfiguration`] when `memory_budget_bytes` cannot fit
    /// model weights, 128K KV pages (`2048 * 64` tokens), workspace, and at least one active recurrent slot.
    pub fn qwen4_35b_a3b_capacity_for_memory_budget(
        memory_budget_bytes: u64,
    ) -> Result<Qwen4BackendCapacity, Qwen4CudaBackendError> {
        const MAX_ACTIVE_SLOTS: u32 = 128;

        Qwen4DeviceWeights::qwen4_35b_a3b_nvfp4_byte_count().and_then(|weights_bytes| {
            (1..=MAX_ACTIVE_SLOTS)
                .rev()
                .find_map(|active_slots| {
                    let slots = NonZeroU32::MIN.saturating_add(active_slots.saturating_sub(1));
                    Qwen4DevicePools::qwen4_35b_a3b_device_byte_count(slots)
                        .ok()
                        .filter(|&pools_bytes| {
                            weights_bytes
                                .saturating_add(pools_bytes)
                                .saturating_add(DECODE_GRAPH_POOL_BYTES)
                                <= memory_budget_bytes
                        })
                        .map(|_| Qwen4BackendCapacity::for_qwen4_35b_a3b_active_slots(slots))
                })
                .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                    reason: "device memory budget cannot fit Qwen4-35B-A3B weights, 128K KV pool, and one recurrent slot",
                })
        })
    }

    /// Explicitly frees all device allocations, pinned host allocations, streams, and events, returning `KernelFamilies`.
    ///
    /// # Errors
    ///
    /// Returns the first [`Qwen4CudaBackendError`] encountered while releasing resources.
    pub fn unload(self) -> Result<KernelFamilies, Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let results = [
            self.compute_stream
                .synchronize(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.transfer_stream
                .synchronize(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.decode_graphs.destroy(device),
            self.pools.free(device),
            self.host_ple_table.free(device),
            self.weights.free(device),
            self.ple_ready_event
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.transfer_stream
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.compute_stream
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
        ];
        results
            .into_iter()
            .fold(Ok(()), Result::and)
            .map(|()| self.kernels)
    }

    fn enqueue_copy_persistent_recurrent_state(
        &self,
        src_gdn: &CudaDeviceRegion,
        dst_gdn: &CudaDeviceRegion,
        source_physical_slot: u32,
        destination_physical_slot: u32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ple_slot_bytes = self.pools.ple_slot_bytes;
        let qsa_tail_slot_bytes = self.pools.qsa_tail_slot_bytes;

        self.compute_stream
            .copy_device_to_device_async(device, src_gdn, dst_gdn)
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|()| {
                self.pools
                    .ple_conv_states
                    .sub_region(
                        (source_physical_slot as usize).saturating_mul(ple_slot_bytes),
                        ple_slot_bytes,
                    )
                    .and_then(|src_ple| {
                        self.pools
                            .ple_conv_states
                            .sub_region(
                                (destination_physical_slot as usize).saturating_mul(ple_slot_bytes),
                                ple_slot_bytes,
                            )
                            .map(|dst_ple| (src_ple, dst_ple))
                    })
                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                    .and_then(|(src_ple, dst_ple)| {
                        self.compute_stream
                            .copy_device_to_device_async(device, &src_ple, &dst_ple)
                            .map_err(Qwen4CudaBackendError::CudaDriver)
                    })
            })
            .and_then(|()| {
                self.pools.qsa_tail_states.iter().try_for_each(|tail_pool| {
                    tail_pool
                        .sub_region(
                            (source_physical_slot as usize).saturating_mul(qsa_tail_slot_bytes),
                            qsa_tail_slot_bytes,
                        )
                        .and_then(|src_tail| {
                            tail_pool
                                .sub_region(
                                    (destination_physical_slot as usize)
                                        .saturating_mul(qsa_tail_slot_bytes),
                                    qsa_tail_slot_bytes,
                                )
                                .map(|dst_tail| (src_tail, dst_tail))
                        })
                        .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                        .and_then(|(src_tail, dst_tail)| {
                            self.compute_stream
                                .copy_device_to_device_async(device, &src_tail, &dst_tail)
                                .map_err(Qwen4CudaBackendError::CudaDriver)
                        })
                })
            })
    }

    fn enqueue_slot_preparations(
        &self,
        preparations: &[SlotPreparation],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ple_slot_bytes = self.pools.ple_slot_bytes;
        let qsa_tail_slot_bytes = self.pools.qsa_tail_slot_bytes;
        let persistent_gdn_bytes = self.pools.persistent_gdn_slot_byte_count;

        preparations.iter().try_for_each(|&prep| match prep {
            SlotPreparation::Zero { slot } => self
                .pools
                .active_gdn_slot_regions
                .get(slot as usize)
                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                .and_then(|gdn_region| {
                    self.compute_stream
                        .zero_memory_async(device, gdn_region)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })
                .and_then(|()| {
                    self.pools
                        .ple_conv_states
                        .sub_region(
                            (slot as usize).saturating_mul(ple_slot_bytes),
                            ple_slot_bytes,
                        )
                        .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                        .and_then(|ple_region| {
                            self.compute_stream
                                .zero_memory_async(device, &ple_region)
                                .map_err(Qwen4CudaBackendError::CudaDriver)
                        })
                })
                .and_then(|()| {
                    self.pools.qsa_tail_states.iter().try_for_each(|tail_pool| {
                        tail_pool
                            .sub_region(
                                (slot as usize).saturating_mul(qsa_tail_slot_bytes),
                                qsa_tail_slot_bytes,
                            )
                            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                            .and_then(|tail_region| {
                                self.compute_stream
                                    .zero_memory_async(device, &tail_region)
                                    .map_err(Qwen4CudaBackendError::CudaDriver)
                            })
                    })
                }),
            SlotPreparation::CopyFromSnapshot {
                destination_slot,
                snapshot_slot,
            } => self
                .capacity
                .recurrent_state_slot_count
                .get()
                .checked_add(snapshot_slot)
                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                .and_then(|physical_snapshot_slot| {
                    self.pools
                        .snapshot_gdn_slot_regions
                        .get(snapshot_slot as usize)
                        .zip(
                            self.pools
                                .active_gdn_slot_regions
                                .get(destination_slot as usize),
                        )
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .and_then(|(src_gdn, dst_active_gdn)| {
                            dst_active_gdn
                                .sub_region(0, persistent_gdn_bytes)
                                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                .and_then(|dst_persistent_gdn| {
                                    self.enqueue_copy_persistent_recurrent_state(
                                        src_gdn,
                                        &dst_persistent_gdn,
                                        physical_snapshot_slot,
                                        destination_slot,
                                    )
                                })
                        })
                }),
        })
    }

    fn enqueue_snapshot_saves(
        &self,
        saves: &[SnapshotSaveOp],
    ) -> Result<(), Qwen4CudaBackendError> {
        let active_slots = self.capacity.recurrent_state_slot_count.get();
        let persistent_gdn_bytes = self.pools.persistent_gdn_slot_byte_count;
        saves.iter().try_for_each(
            |&SnapshotSaveOp {
                 source_slot,
                 snapshot_slot,
             }| {
                active_slots
                    .checked_add(snapshot_slot)
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|physical_snapshot_slot| {
                        self.pools
                            .active_gdn_slot_regions
                            .get(source_slot as usize)
                            .zip(
                                self.pools
                                    .snapshot_gdn_slot_regions
                                    .get(snapshot_slot as usize),
                            )
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(|(src_active_gdn, dst_gdn)| {
                                src_active_gdn
                                    .sub_region(0, persistent_gdn_bytes)
                                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                    .and_then(|src_persistent_gdn| {
                                        self.enqueue_copy_persistent_recurrent_state(
                                            &src_persistent_gdn,
                                            dst_gdn,
                                            source_slot,
                                            physical_snapshot_slot,
                                        )
                                    })
                            })
                    })
            },
        )
    }

    fn execute_round(
        &mut self,
        round: &PreparedRound,
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        self.host_ple_table
            .gather_and_enqueue_h2d(
                device,
                &self.transfer_stream,
                &self.ple_ready_event,
                &self.pools.workspace.ple_fp8_staging,
                &self.pools.workspace.ple_embeddings,
                &round.ple_row_ids,
            )
            .and_then(|()| {
                self.pools
                    .upload_round_metadata_async(device, &self.compute_stream, round)
            })
            .and_then(|()| self.enqueue_slot_preparations(&round.preparations))
            .and_then(|()| {
                self.compute_stream
                    .wait_event(device, &self.ple_ready_event)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .and_then(|()| {
                let forward_ctx = ForwardContext {
                    kernels: &self.kernels,
                    stream: &self.compute_stream,
                    ple_fp8_weight_scale: self.host_ple_table.fp8_weight_scale(),
                    dimensions: &self.dimensions,
                    capacity: &self.capacity,
                    weights: &self.weights,
                    pools: &self.pools,
                    vocabulary_token_bits: self.pools.vocabulary_token_bits,
                    round,
                };
                match decode_graph_batch_size(round) {
                    Some(batch_size) => self.decode_graphs.launch_cached_or_capture(
                        device,
                        &self.compute_stream,
                        batch_size,
                        || forward_ctx.enqueue(),
                    ),
                    None => forward_ctx.enqueue(),
                }
            })
            .and_then(|()| self.enqueue_snapshot_saves(&round.snapshot_saves))
            .and_then(|()| self.read_round_outputs(round, outputs))
            .inspect_err(|_| {
                let device = self.kernels.device();
                let _: Result<(), CudaDriverError> = self.compute_stream.synchronize(device);
                let _: Result<(), CudaDriverError> = self.transfer_stream.synchronize(device);
            })
    }

    fn read_filtered_argmax_and_logit(
        &mut self,
        row_index: usize,
        disallowed_token_ids: &BTreeSet<u32>,
    ) -> Result<HighestLogit, Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let readout_offset = self.pools.pinned_readout_offset_bytes;
        let row_bytes =
            (self.dimensions.vocabulary_size.get() as usize).saturating_mul(size_of::<f32>());
        let device_offset = row_index.saturating_mul(row_bytes);

        self.compute_stream
            .copy_device_to_pinned_host_async(
                device,
                &self.pools.workspace.logits_f32,
                device_offset,
                &mut self.pools.pinned_host_staging,
                readout_offset,
                row_bytes,
            )
            .and_then(|()| self.compute_stream.synchronize(device))
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|()| {
                self.pools
                    .pinned_host_staging
                    .as_slice()
                    .get(readout_offset..readout_offset.saturating_add(row_bytes))
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|row_slice| {
                        let logits: Vec<f64> = row_slice
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&word| f64::from(f32::from_le_bytes(word)))
                            .collect();

                        HighestLogit::of_logits(logits, |token_id| {
                            self.vocabulary_token_ids.contains(token_id)
                                && !disallowed_token_ids.contains(&token_id)
                        })
                        .map_err(Qwen4CudaBackendError::InvalidLogits)
                    })
            })
    }

    fn read_full_logit_outputs(
        &mut self,
        PreparedRound {
            readout_destinations,
            ..
        }: &PreparedRound,
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let readout_offset = self.pools.pinned_readout_offset_bytes;
        let vocab = self.dimensions.vocabulary_size.get() as usize;
        let byte_count = readout_destinations
            .len()
            .saturating_mul(vocab)
            .saturating_mul(size_of::<f32>());

        self.compute_stream
            .copy_device_to_pinned_host_async(
                device,
                &self.pools.workspace.logits_f32,
                0,
                &mut self.pools.pinned_host_staging,
                readout_offset,
                byte_count,
            )
            .and_then(|()| self.compute_stream.synchronize(device))
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|()| {
                self.pools
                    .pinned_host_staging
                    .as_slice()
                    .get(readout_offset..readout_offset.saturating_add(byte_count))
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|bytes| {
                        let row_bytes = vocab.saturating_mul(size_of::<f32>());
                        bytes
                            .chunks_exact(row_bytes)
                            .zip(readout_destinations)
                            .try_for_each(
                                |(
                                    row_slice,
                                    ReadoutDestination {
                                        step_sequence_index,
                                        return_full_logits,
                                        disallowed_token_ids,
                                    },
                                )| {
                                    let logits: Vec<f64> = row_slice
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .map(|&word| f64::from(f32::from_le_bytes(word)))
                                        .collect();
                                    outputs
                                        .get_mut(*step_sequence_index)
                                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                        .and_then(
                                            |SequenceReadoutOutput {
                                                 vectors,
                                                 highest_vocabulary_logits,
                                             }| {
                                                if *return_full_logits {
                                                    vectors.push(logits);
                                                    Ok(())
                                                } else {
                                                    HighestLogit::of_logits(logits, |token_id| {
                                                        self.vocabulary_token_ids.contains(token_id)
                                                            && !disallowed_token_ids
                                                                .as_ref()
                                                                .is_some_and(|disallowed| {
                                                                    disallowed.contains(&token_id)
                                                                })
                                                    })
                                                    .map_err(Qwen4CudaBackendError::InvalidLogits)
                                                    .map(|highest| {
                                                        highest_vocabulary_logits.push(highest);
                                                    })
                                                }
                                            },
                                        )
                                },
                            )
                    })
            })
    }

    fn read_highest_logit_outputs(
        &mut self,
        PreparedRound {
            readout_destinations,
            ..
        }: &PreparedRound,
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let readout_offset = self.pools.pinned_readout_offset_bytes;
        let byte_count = readout_destinations
            .len()
            .saturating_mul(HighestVocabularyLogitRow::row_byte_count());

        self.compute_stream
            .copy_device_to_pinned_host_async(
                device,
                &self.pools.workspace.highest_logits,
                0,
                &mut self.pools.pinned_host_staging,
                readout_offset,
                byte_count,
            )
            .and_then(|()| self.compute_stream.synchronize(device))
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|()| {
                self.pools
                    .pinned_host_staging
                    .as_slice()
                    .get(readout_offset..readout_offset.saturating_add(byte_count))
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|bytes| {
                        HighestVocabularyLogitRow::decoded_rows(bytes)
                            .map_err(Qwen4CudaBackendError::HighestLogitDecoding)
                    })
                    .and_then(|rows| {
                        rows.into_iter()
                            .zip(readout_destinations)
                            .enumerate()
                            .try_for_each(
                                |(
                                    row_index,
                                    (
                                        row,
                                        ReadoutDestination {
                                            step_sequence_index,
                                            disallowed_token_ids,
                                            ..
                                        },
                                    ),
                                )| {
                                    let highest = match row {
                                        HighestVocabularyLogitRow::Finite { token_id, logit } => {
                                            disallowed_token_ids
                                                .as_deref()
                                                .filter(|disallowed| disallowed.contains(&token_id))
                                                .map_or_else(
                                                    || {
                                                        Ok(HighestLogit::Finite(TokenLogit {
                                                            token_id,
                                                            logit: f64::from(logit),
                                                        }))
                                                    },
                                                    |disallowed| {
                                                        self.read_filtered_argmax_and_logit(
                                                            row_index, disallowed,
                                                        )
                                                    },
                                                )
                                        }
                                        HighestVocabularyLogitRow::NonFinite {
                                            lowest_non_finite_token_id,
                                        } => Ok(HighestLogit::NonFinite {
                                            lowest_non_finite_token_id,
                                        }),
                                        HighestVocabularyLogitRow::NoVocabularyLogit => {
                                            Err(Qwen4CudaBackendError::InvalidStep {
                                                reason: "vocabulary token set contains no allowed token IDs",
                                            })
                                        }
                                    };
                                    highest.and_then(|value| {
                                        outputs
                                            .get_mut(*step_sequence_index)
                                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                            .map(|SequenceReadoutOutput {
                                                 highest_vocabulary_logits,
                                                 ..
                                             }| {
                                                highest_vocabulary_logits.push(value);
                                            })
                                    })
                                },
                            )
                    })
            })
    }

    fn read_round_outputs(
        &mut self,
        round: &PreparedRound,
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();

        match round.readout_kind {
            RoundReadoutKind::None => self
                .compute_stream
                .synchronize(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            RoundReadoutKind::HighestLogit => self.read_highest_logit_outputs(round, outputs),
            RoundReadoutKind::FullLogits => self.read_full_logit_outputs(round, outputs),
        }
    }
}

impl Backend for Qwen4CudaBackend {
    type Error = Qwen4CudaBackendError;

    fn embedding_row_count(&self) -> u32 {
        self.dimensions.vocabulary_size.get()
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn run_step(&mut self, step: &BackendStep) -> Result<BackendStepOutput, Self::Error> {
        PreparedStepRounds::plan(
            step,
            &self.dimensions,
            &self.capacity,
            &self.ngram_hash,
            &mut self.slot_states,
            &mut self.snapshot_prev_two,
        )
        .and_then(|PreparedStepRounds { rounds }| {
            let mut outputs: Vec<SequenceReadoutOutput> = step
                .sequences
                .iter()
                .map(|_| SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits: Vec::new(),
                })
                .collect();
            rounds
                .iter()
                .try_for_each(|round| self.execute_round(round, &mut outputs))
                .map(|()| BackendStepOutput { sequences: outputs })
        })
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}

#[cfg(test)]
mod tests {
    use super::DECODE_GRAPH_POOL_BYTES;
    use super::Qwen4CudaBackend;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
    use crate::qwen4_device_pools::Qwen4DevicePools;
    use crate::qwen4_device_weights::Qwen4DeviceWeights;
    use crate::qwen4_model_dimensions::Qwen4ModelDimensions;

    #[test]
    fn rtx_5090_budget_derives_valid_qwen4_35b_capacity_within_budget() {
        let rtx_5090_budget = 32_749_125_632_u64;
        let capacity =
            Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(rtx_5090_budget).unwrap();
        let dims = Qwen4ModelDimensions::qwen4_35b_a3b();
        let weights_bytes = Qwen4DeviceWeights::qwen4_35b_a3b_nvfp4_byte_count().unwrap();
        let pools_bytes =
            Qwen4DevicePools::qwen4_35b_a3b_device_byte_count(capacity.recurrent_state_slot_count)
                .unwrap();
        let total = weights_bytes
            .saturating_add(pools_bytes)
            .saturating_add(DECODE_GRAPH_POOL_BYTES);

        assert!(capacity.validate(&dims).is_ok());
        assert!(capacity.recurrent_state_slot_count.get() >= 64);
        assert!(total <= rtx_5090_budget);
    }

    #[test]
    fn tiny_budget_is_rejected_for_qwen4_35b() {
        assert!(matches!(
            Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(1),
            Err(Qwen4CudaBackendError::InvalidConfiguration { .. })
        ));
    }
}
