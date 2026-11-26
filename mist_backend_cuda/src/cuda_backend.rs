use std::collections::BTreeMap;
use std::num::NonZeroU32;

use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::sequence_readout_vectors::SequenceReadoutVectors;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernels::linear_rows::LinearRows;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;
use mist_cuda_memory_layout::cuda_lm_head_region::CudaLmHeadRegion;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::region_copy::RegionCopy;
use mist_cuda_memory_layout::weight_upload::WeightUpload;
use mist_dtype::dtype::Dtype;
use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_forward_pass::CudaForwardPass;
use crate::cuda_model_weights::CudaModelWeights;
use crate::cuda_weight_checkpoint::CudaWeightCheckpoint;
use crate::encoded_weight_upload::encoded_weight_upload;
use crate::lm_head_weight::LmHeadWeight;
use crate::planned_sequence::PlannedSequence;
use crate::readout_key::ReadoutKey;
use crate::reserved_cuda_backend::ReservedCudaBackend;
use crate::round_batch::RoundBatch;
use crate::round_readout::RoundReadout;
use crate::round_segment::RoundSegment;
use crate::sequence_segment::SequenceSegment;
use crate::step_limits::StepLimits;
use crate::step_plan::StepPlan;

#[derive(Debug)]
pub struct CudaBackend {
    kernels: CudaKernels,
    arena: CudaDeviceAllocation,
    memory: CudaMemoryLayout,
    limits: StepLimits,
    profile: BackendProfile,
    hidden_width: usize,
    vocabulary_width: usize,
}

impl CudaBackend {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a capacity plan that does not fit the reserved memory or 32-bit indices, or of checkpoints whose weights cannot be uploaded exactly.
    pub fn load(
        reserved_backend: ReservedCudaBackend,
        weights: &CudaModelWeights<'_>,
        capacity_plan: &CapacityPlan,
    ) -> Result<Self, CudaBackendError> {
        reserved_backend
            .step_limits(&weights.decoder_layout, capacity_plan)
            .and_then(|limits| {
                let ReservedCudaBackend {
                    kernels,
                    arena,
                    fixed_layout,
                    profile,
                    ..
                } = reserved_backend;
                let cache_start_device_pointer = fixed_layout.end_device_pointer;

                fixed_layout
                    .with_caches(CudaCacheCapacity {
                        kv_page_count: limits.kv_page_count,
                        state_slot_count: limits.state_slot_count.get(),
                        tokens_per_kv_page: limits.tokens_per_kv_page,
                    })
                    .map_err(CudaBackendError::DeviceMemoryNotLaidOut)
                    .and_then(|memory| {
                        Self::checked_cache_bytes(
                            weights.architecture,
                            capacity_plan,
                            memory
                                .end_device_pointer
                                .saturating_sub(cache_start_device_pointer),
                        )
                        .map(|()| memory)
                    })
                    .and_then(|memory| {
                        let laid_out_byte_count = memory
                            .end_device_pointer
                            .saturating_sub(arena.device_pointer);

                        u64::try_from(arena.byte_count)
                            .map_err(CudaBackendError::ArenaByteCountExceedsU64)
                            .and_then(|reserved_byte_count| {
                                (laid_out_byte_count <= reserved_byte_count)
                                    .then_some(memory)
                                    .ok_or(CudaBackendError::MemoryPastReservation {
                                        laid_out_byte_count,
                                        reserved_byte_count,
                                    })
                            })
                    })
                    .and_then(|memory| {
                        Self::upload_weights(&kernels, weights, &memory.weight_uploads)
                            .map(|()| memory)
                    })
                    .and_then(|memory| {
                        Self::widths(&memory).map(|[hidden_width, vocabulary_width]| Self {
                            kernels,
                            arena,
                            memory,
                            limits,
                            profile: BackendProfile {
                                state_slot_count: capacity_plan.state_slot_count,
                                ..profile
                            },
                            hidden_width,
                            vocabulary_width,
                        })
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of an arena the device does not free, of kernels that cannot be unloaded, or of a device that cannot be closed.
    pub fn close(self) -> Result<(), CudaBackendError> {
        self.unload().and_then(|kernels| {
            kernels
                .unload()
                .map_err(CudaBackendError::KernelsNotUnloaded)
                .and_then(|device| device.close().map_err(CudaBackendError::DeviceNotClosed))
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of an arena the device does not free.
    pub fn unload(self) -> Result<CudaKernels, CudaBackendError> {
        let Self { kernels, arena, .. } = self;

        kernels
            .device()
            .free_memory(arena)
            .map_err(CudaBackendError::ArenaNotFreed)
            .map(|()| kernels)
    }

    fn checked_cache_bytes(
        architecture: &dyn ModelArchitecture,
        &CapacityPlan {
            bytes_per_kv_page,
            kv_page_count,
            state_slot_count,
            ..
        }: &CapacityPlan,
        laid_out_byte_count: u64,
    ) -> Result<(), CudaBackendError> {
        architecture
            .checked_bytes_per_state_slot()
            .and_then(|bytes_per_state_slot| state_slot_count.checked_mul(bytes_per_state_slot))
            .zip(kv_page_count.checked_mul(bytes_per_kv_page))
            .and_then(|(state_bytes, kv_bytes)| state_bytes.checked_add(kv_bytes))
            .map_or(
                Err(CudaBackendError::CachePlanBytesOverflow),
                |planned_byte_count| {
                    (planned_byte_count == laid_out_byte_count)
                        .then_some(())
                        .ok_or(CudaBackendError::CacheLayoutDisagreesWithCapacityPlan {
                            laid_out_byte_count,
                            planned_byte_count,
                        })
                },
            )
    }

    fn copy_state(
        &self,
        sources: &[CudaDeviceRegion],
        destinations: &[CudaDeviceRegion],
    ) -> Result<(), CudaBackendError> {
        RegionCopy::pairing(sources, destinations)
            .iter()
            .try_for_each(
                |RegionCopy {
                     source,
                     destination,
                 }| {
                    self.kernels
                        .device()
                        .copy_within_device(source, destination)
                        .map_err(CudaBackendError::StateNotCopied)
                },
            )
    }

    fn downloaded(
        &self,
        region: &CudaDeviceRegion,
        byte_offset: usize,
        byte_count: usize,
        dtype: &dyn Dtype,
    ) -> Result<Vec<f64>, CudaBackendError> {
        let mut bytes = vec![0_u8; byte_count];

        self.kernels
            .device()
            .copy_from_device(region, byte_offset, &mut bytes)
            .map_err(CudaBackendError::ReadoutNotRead)
            .and_then(|()| {
                dtype
                    .decode_to_f64(&bytes)
                    .ok_or(CudaBackendError::ReadoutBytesNotDecodable)
            })
    }

    fn execute(&self, plan: &StepPlan<'_>) -> Result<BackendStepOutput, CudaBackendError> {
        let mut readouts = BTreeMap::new();

        plan.sequences
            .iter()
            .try_for_each(|planned| self.prepare_state(planned))
            .and_then(|()| {
                (0..plan.round_count()).try_for_each(|round_index| {
                    RoundBatch::new(plan, round_index).and_then(|round| {
                        CudaForwardPass {
                            kernels: &self.kernels,
                            memory: &self.memory,
                            limits: &self.limits,
                        }
                        .run(&round)
                        .and_then(|()| self.read_out(&round, &mut readouts))
                        .and_then(|()| self.save_round_snapshots(&round))
                    })
                })
            })
            .and_then(|()| {
                plan.sequences
                    .iter()
                    .enumerate()
                    .map(
                        |(
                            sequence_index,
                            PlannedSequence {
                                readout_requests, ..
                            },
                        )| {
                            (0..readout_requests.len())
                                .map(|request_index| {
                                    readouts
                                        .remove(&ReadoutKey {
                                            sequence_index,
                                            request_index,
                                        })
                                        .ok_or(CudaBackendError::ReadoutNotProduced {
                                            sequence_index,
                                            request_index,
                                        })
                                })
                                .collect::<Result<Vec<Vec<f64>>, CudaBackendError>>()
                                .map(|vectors| SequenceReadoutVectors { vectors })
                        },
                    )
                    .collect::<Result<Vec<SequenceReadoutVectors>, CudaBackendError>>()
            })
            .map(|sequences| BackendStepOutput { sequences })
    }

    fn insert_rows(
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
        round_readouts: &[RoundReadout],
        values: &[f64],
        row_width: usize,
    ) {
        round_readouts
            .iter()
            .zip(values.chunks(row_width))
            .for_each(|(&RoundReadout { key, .. }, row)| {
                readouts.insert(key, row.to_vec());
            });
    }

    fn page_fragments(
        &self,
        state_pages: &[u32],
    ) -> Result<Vec<CudaDeviceRegion>, CudaBackendError> {
        state_pages
            .iter()
            .map(|&state_page| {
                self.memory.checked_kv_page_fragments(state_page).ok_or(
                    CudaBackendError::StatePageOutsideCache {
                        state_page,
                        kv_page_count: self.limits.kv_page_count,
                    },
                )
            })
            .collect::<Result<Vec<Vec<CudaDeviceRegion>>, CudaBackendError>>()
            .map(|fragments| fragments.concat())
    }

    fn prepare_state(
        &self,
        PlannedSequence {
            scheduled,
            initial_saves,
            ..
        }: &PlannedSequence<'_>,
    ) -> Result<(), CudaBackendError> {
        let state_slot = scheduled.state_slot;

        self.state_slot_fragments(state_slot)
            .and_then(|slot_fragments| match &scheduled.recurrent_state_source {
                RecurrentStateSource::Resident => Ok(()),
                RecurrentStateSource::Snapshot { state_pages } => self
                    .snapshot_fragments(state_pages, &slot_fragments)
                    .and_then(|page_fragments| self.copy_state(&page_fragments, &slot_fragments)),
                RecurrentStateSource::Zeroed => slot_fragments.iter().try_for_each(|fragment| {
                    self.kernels
                        .device()
                        .zero_memory(fragment)
                        .map_err(CudaBackendError::StateSlotNotZeroed)
                }),
            })
            .and_then(|()| {
                initial_saves
                    .iter()
                    .try_for_each(|save| self.save_snapshot(state_slot, save))
            })
    }

    fn read_out(
        &self,
        RoundBatch {
            token_count,
            logit_readouts,
            hidden_state_readouts,
            ..
        }: &RoundBatch<'_, '_>,
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
    ) -> Result<(), CudaBackendError> {
        let workspace = &self.memory.workspace;
        let embedding_layout = &self.memory.embedding.layout;
        let lm_head = match self.memory.lm_head {
            CudaLmHeadRegion::TiedToEmbedding => LmHeadWeight {
                rows: self.memory.embedding.rows,
                dtype: embedding_layout.dtype,
            },
            CudaLmHeadRegion::Untied(region) => LmHeadWeight {
                rows: region,
                dtype: SafetensorsDtype::Bf16,
            },
        };
        let row_byte_count = self.hidden_width.saturating_mul(size_of::<u16>());
        let readout_count = logit_readouts
            .len()
            .saturating_add(hidden_state_readouts.len());

        u32::try_from(readout_count)
            .map_err(CudaBackendError::ReadoutCountExceedsU32)
            .and_then(|readout_count| {
                NonZeroU32::new(readout_count).map_or(Ok(()), |readout_count| {
                    self.kernels
                        .gather_embedding_rows(GatherEmbeddingRows {
                            embedding_rows: &workspace.final_hidden,
                            embedding_row_count: token_count.get(),
                            column_count: embedding_layout.width,
                            token_ids: &workspace.metadata.readout_row_indices,
                            token_count: readout_count,
                            gathered_rows: &workspace.readout_rows,
                        })
                        .map_err(CudaBackendError::KernelFailed)
                })
            })
            .and_then(|()| {
                logit_readouts
                    .chunks(self.limits.batch_row_capacity.get())
                    .zip((0_usize..).step_by(self.limits.batch_row_capacity.get()))
                    .try_for_each(|(chunk, first_row)| {
                        u32::try_from(chunk.len())
                            .map_err(CudaBackendError::ReadoutChunkRowsExceedU32)
                            .and_then(|row_count| {
                                NonZeroU32::new(row_count)
                                    .ok_or(CudaBackendError::ReadoutChunkEmpty)
                            })
                            .and_then(|row_count| {
                                workspace
                                    .readout_rows
                                    .sub_region(
                                        first_row.saturating_mul(row_byte_count),
                                        chunk.len().saturating_mul(row_byte_count),
                                    )
                                    .map_err(CudaBackendError::DeviceRegionNotAddressable)
                                    .and_then(|input_rows| {
                                        let logit_rows = LinearRows {
                                            input_rows: &input_rows,
                                            weight: &lm_head.rows,
                                            row_count,
                                            input_column_count: embedding_layout.width,
                                            output_column_count: embedding_layout.row_count,
                                            output_rows: &workspace.logits,
                                        };

                                        match lm_head.dtype {
                                            SafetensorsDtype::Bf16 => {
                                                self.kernels.logit_rows(logit_rows)
                                            }
                                            SafetensorsDtype::F32 => {
                                                self.kernels.f32_weight_logit_rows(logit_rows)
                                            }
                                        }
                                        .map_err(CudaBackendError::KernelFailed)
                                    })
                            })
                            .and_then(|()| {
                                self.downloaded(
                                    &workspace.logits,
                                    0,
                                    chunk
                                        .len()
                                        .saturating_mul(self.vocabulary_width)
                                        .saturating_mul(size_of::<f32>()),
                                    &F32Dtype,
                                )
                            })
                            .map(|values| {
                                Self::insert_rows(readouts, chunk, &values, self.vocabulary_width);
                            })
                    })
            })
            .and_then(|()| {
                self.downloaded(
                    &workspace.readout_rows,
                    logit_readouts.len().saturating_mul(row_byte_count),
                    hidden_state_readouts.len().saturating_mul(row_byte_count),
                    &Bf16Dtype,
                )
                .map(|values| {
                    Self::insert_rows(readouts, hidden_state_readouts, &values, self.hidden_width);
                })
            })
    }

    fn save_round_snapshots(
        &self,
        RoundBatch { segments, .. }: &RoundBatch<'_, '_>,
    ) -> Result<(), CudaBackendError> {
        segments.iter().try_for_each(
            |RoundSegment {
                 planned,
                 segment: SequenceSegment { saves, .. },
                 ..
             }| {
                saves
                    .iter()
                    .try_for_each(|save| self.save_snapshot(planned.scheduled.state_slot, save))
            },
        )
    }

    fn save_snapshot(
        &self,
        state_slot: u32,
        RecurrentStateSnapshotSave { state_pages, .. }: &RecurrentStateSnapshotSave,
    ) -> Result<(), CudaBackendError> {
        self.state_slot_fragments(state_slot)
            .and_then(|slot_fragments| {
                self.snapshot_fragments(state_pages, &slot_fragments)
                    .and_then(|page_fragments| self.copy_state(&slot_fragments, &page_fragments))
            })
    }

    fn snapshot_fragments(
        &self,
        state_pages: &[u32],
        slot_fragments: &[CudaDeviceRegion],
    ) -> Result<Vec<CudaDeviceRegion>, CudaBackendError> {
        let byte_count = |fragments: &[CudaDeviceRegion]| {
            fragments
                .iter()
                .map(|&CudaDeviceRegion { byte_count, .. }| byte_count)
                .fold(0_usize, usize::saturating_add)
        };
        let state_slot_byte_count = byte_count(slot_fragments);

        self.page_fragments(state_pages).and_then(|page_fragments| {
            let snapshot_byte_count = byte_count(&page_fragments);

            (snapshot_byte_count >= state_slot_byte_count)
                .then_some(page_fragments)
                .ok_or(CudaBackendError::SnapshotStatePagesHoldLessThanStateSlot {
                    state_page_count: state_pages.len(),
                    snapshot_byte_count,
                    state_slot_byte_count,
                })
        })
    }

    fn state_slot_fragments(
        &self,
        state_slot: u32,
    ) -> Result<Vec<CudaDeviceRegion>, CudaBackendError> {
        let state_slot_count = self.limits.state_slot_count.get();
        let outside_backend = CudaBackendError::StateSlotOutsideBackend {
            state_slot,
            state_slot_count,
        };

        self.memory
            .checked_state_slot_fragments(state_slot)
            .ok_or(outside_backend)
    }

    fn upload_weights(
        kernels: &CudaKernels,
        CudaModelWeights { checkpoints, .. }: &CudaModelWeights<'_>,
        weight_uploads: &[WeightUpload],
    ) -> Result<(), CudaBackendError> {
        checkpoints
            .iter()
            .map(
                |CudaWeightCheckpoint {
                     tensor_schemas,
                     shard_paths,
                 }| {
                    ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                        *tensor_schemas,
                        shard_paths,
                    )
                    .map_err(CudaBackendError::CheckpointNotValidated)
                },
            )
            .collect::<Result<Vec<ValidatedSafetensorsCheckpoint>, CudaBackendError>>()
            .and_then(|validated_checkpoints| {
                let tensor_count = validated_checkpoints
                    .iter()
                    .map(|ValidatedSafetensorsCheckpoint { tensors }| tensors.len())
                    .sum();
                let located_tensors = validated_checkpoints
                    .into_iter()
                    .flat_map(|ValidatedSafetensorsCheckpoint { tensors }| tensors)
                    .map(|located_tensor| {
                        (located_tensor.schema_entry.name.clone(), located_tensor)
                    })
                    .collect::<BTreeMap<String, LocatedTensor>>();
                let repeated_across_checkpoints =
                    CudaBackendError::WeightTensorsRepeatedAcrossCheckpoints {
                        tensor_count,
                        distinct_tensor_count: located_tensors.len(),
                    };

                (located_tensors.len() == tensor_count)
                    .then_some(located_tensors)
                    .ok_or(repeated_across_checkpoints)
            })
            .and_then(|located_tensors| {
                weight_uploads
                    .iter()
                    .try_for_each(|WeightUpload { region, source }| {
                        encoded_weight_upload(source, &located_tensors).and_then(|bytes| {
                            let size_mismatch = CudaBackendError::WeightUploadSizeMismatch {
                                upload_source: source.clone(),
                                upload_byte_count: bytes.len(),
                                region_byte_count: region.byte_count,
                            };

                            (bytes.len() == region.byte_count)
                                .then_some(bytes)
                                .ok_or(size_mismatch)
                                .and_then(|bytes| {
                                    kernels
                                        .device()
                                        .copy_to_device(region, 0, &bytes)
                                        .map_err(CudaBackendError::WeightNotWritten)
                                })
                        })
                    })
            })
    }

    fn widths(
        CudaMemoryLayout { embedding, .. }: &CudaMemoryLayout,
    ) -> Result<[usize; 2], CudaBackendError> {
        usize::try_from(embedding.layout.width.get())
            .and_then(|hidden_width| {
                usize::try_from(embedding.layout.row_count.get())
                    .map(|vocabulary_width| [hidden_width, vocabulary_width])
            })
            .map_err(CudaBackendError::WidthExceedsUsize)
    }
}

impl Backend for CudaBackend {
    type Error = CudaBackendError;

    fn embedding_row_count(&self) -> u32 {
        self.limits.embedding_row_count
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn run_step(&mut self, step: &BackendStep) -> Result<BackendStepOutput, Self::Error> {
        StepPlan::new(step, &self.limits).and_then(|plan| self.execute(&plan))
    }
}
