use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::kv_page_table_source::KvPageTableSource;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout_vectors::SequenceReadoutVectors;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::forward_pass_counts::ForwardPassCounts;
use mist_cuda_kernels::readout_gather_counts::ReadoutGatherCounts;
use mist_cuda_kernels::readout_program_counts::ReadoutProgramCounts;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::region_copy::RegionCopy;
use mist_cuda_memory_layout::weight_upload::WeightUpload;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_fixed_memory::CudaFixedMemory;
use crate::cuda_hidden_state_readout_launches::CudaHiddenStateReadoutLaunches;
use crate::cuda_logit_projection::CudaLogitProjection;
use crate::cuda_model_weights::CudaModelWeights;
use crate::cuda_readout_program_launches::CudaReadoutProgramLaunches;
use crate::cuda_readout_row_sizes::CudaReadoutRowSizes;
use crate::cuda_returned_readout_plane::CudaReturnedReadoutPlane;
use crate::cuda_round_launches::CudaRoundLaunches;
use crate::cuda_state_slot::CudaStateSlot;
use crate::cuda_state_slot_regions::CudaStateSlotRegions;
use crate::encoded_weight_upload::encoded_weight_upload;
use crate::host_step_capacity::HostStepCapacity;
use crate::planned_sequence::PlannedSequence;
use crate::readout_key::ReadoutKey;
use crate::reserved_cuda_backend::ReservedCudaBackend;
use crate::round_batch::RoundBatch;
use crate::round_readout::RoundReadout;
use crate::round_segment::RoundSegment;
use crate::sequence_segment::SequenceSegment;
use crate::step_plan::StepPlan;

#[derive(Debug)]
pub struct CudaBackend {
    kernels: CudaKernels,
    arena: CudaDeviceAllocation,
    memory: CudaMemoryLayout,
    host_step_capacity: HostStepCapacity,
    cache_capacity: CudaCacheCapacity,
    profile: BackendProfile,
    readout_row_sizes: CudaReadoutRowSizes,
    state_slot_regions: CudaStateSlotRegions,
    resident_kv_page_tables: BTreeMap<u32, Vec<u32>>,
    round_launches: CudaRoundLaunches,
}

impl CudaBackend {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a capacity plan that does not fit the reserved memory or 32-bit indices, or of checkpoints whose weights cannot be uploaded exactly.
    pub fn load(
        reserved_backend: ReservedCudaBackend,
        weights: &CudaModelWeights,
        capacity_plan: &CapacityPlan,
    ) -> Result<Self, CudaBackendError> {
        HostStepCapacity::of_cuda_step_capacity(&reserved_backend.fixed_memory.step_capacity)
            .and_then(|host_step_capacity| {
                Self::cache_capacity(capacity_plan).and_then(|cache_capacity| {
                    let ReservedCudaBackend {
                        kernels,
                        arena,
                        fixed_memory:
                            CudaFixedMemory {
                                fixed_layout,
                                step_capacity,
                                profile,
                            },
                    } = reserved_backend;
                    fixed_layout
                        .place_caches(cache_capacity)
                        .map_err(CudaBackendError::DeviceMemoryNotLaidOut)
                        .and_then(|memory| {
                            let laid_out_byte_count = memory
                                .end_device_pointer
                                .saturating_sub(arena.device_pointer);

                            u64::try_from(arena.byte_count)
                                .map_err(CudaBackendError::ArenaByteCountExceedsU64)
                                .and_then(|reserved_byte_count| {
                                    (laid_out_byte_count <= reserved_byte_count)
                                        .then_some(memory)
                                        .ok_or(CudaBackendError::LaidOutMemoryExceedsReservation {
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
                            CudaReadoutRowSizes::of_embedding_layout(&memory.embedding.layout)
                                .and_then(|readout_row_sizes| {
                                    CudaStateSlotRegions::of_memory_layout(
                                        &memory,
                                        cache_capacity,
                                        &step_capacity,
                                    )
                                    .and_then(
                                        |state_slot_regions| {
                                            CudaRoundLaunches::of_memory_layout(
                                                &memory,
                                                cache_capacity,
                                                &step_capacity,
                                            )
                                            .map(
                                                |round_launches| Self {
                                                    kernels,
                                                    arena,
                                                    memory,
                                                    host_step_capacity,
                                                    cache_capacity,
                                                    profile: BackendProfile {
                                                        state_slot_count: capacity_plan
                                                            .state_slot_count,
                                                        ..profile
                                                    },
                                                    readout_row_sizes,
                                                    state_slot_regions,
                                                    resident_kv_page_tables: BTreeMap::new(),
                                                    round_launches,
                                                },
                                            )
                                        },
                                    )
                                })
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

    fn cache_capacity(
        &CapacityPlan {
            kv_page_count,
            state_slot_count,
            ..
        }: &CapacityPlan,
    ) -> Result<CudaCacheCapacity, CudaBackendError> {
        NonZeroU64::new(state_slot_count)
            .ok_or(CudaBackendError::CapacityPlanWithoutStateSlots)
            .and_then(|state_slot_count| {
                NonZeroU32::try_from(state_slot_count)
                    .map_err(CudaBackendError::CapacityPlanStateSlotsExceedU32)
            })
            .and_then(|state_slots| {
                NonZeroU64::new(kv_page_count)
                    .ok_or(CudaBackendError::CapacityPlanWithoutKvPages)
                    .and_then(|kv_page_count| {
                        NonZeroU32::try_from(kv_page_count)
                            .map_err(CudaBackendError::CapacityPlanKvPagesExceedU32)
                    })
                    .map(|kv_pages| CudaCacheCapacity {
                        kv_pages,
                        state_slots,
                    })
            })
    }

    fn copy_state(
        &self,
        sources: &[CudaDeviceRegion],
        destinations: &[CudaDeviceRegion],
    ) -> Result<(), CudaBackendError> {
        RegionCopy::pairing(sources, destinations)
            .map_err(CudaBackendError::StateCopyRemainderNotCarved)
            .and_then(|copies| {
                copies.iter().try_for_each(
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
            })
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
            .try_for_each(|planned| {
                self.upload_assigned_kv_page_table(planned)
                    .and_then(|()| self.prepare_state(planned))
            })
            .and_then(|()| {
                (0..plan.round_count()).try_for_each(|round_index| {
                    RoundBatch::new(plan, round_index).and_then(|round| {
                        self.upload_metadata(&round)
                            .and_then(|()| {
                                self.round_launches
                                    .forward_pass
                                    .launch_all(
                                        &self.kernels,
                                        ForwardPassCounts {
                                            tokens: round.token_count,
                                            sequences: round.sequence_count,
                                        },
                                    )
                                    .map_err(CudaBackendError::KernelFailed)
                            })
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

    fn make_assigned_kv_page_tables_resident(&mut self, BackendStep { sequences }: &BackendStep) {
        for ScheduledSequence {
            state_slot,
            kv_page_table_source,
            ..
        } in sequences
        {
            if let KvPageTableSource::Assigned { kv_pages } = kv_page_table_source {
                self.resident_kv_page_tables
                    .insert(*state_slot, kv_pages.clone());
            }
        }
    }

    fn page_fragments(
        &self,
        state_pages: &[u32],
    ) -> Result<Vec<CudaDeviceRegion>, CudaBackendError> {
        let kv_page_count = self.cache_capacity.kv_pages.get();

        state_pages
            .iter()
            .map(|&state_page| {
                self.memory.checked_kv_page_fragments(state_page).ok_or(
                    CudaBackendError::StatePageOutsideCache {
                        state_page,
                        kv_page_count,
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
            state_slot:
                CudaStateSlot {
                    recurrent_state_fragments,
                    ..
                },
            initial_saves,
            ..
        }: &PlannedSequence<'_>,
    ) -> Result<(), CudaBackendError> {
        match &scheduled.recurrent_state_source {
            RecurrentStateSource::Resident => Ok(()),
            RecurrentStateSource::Snapshot { state_pages } => self
                .snapshot_fragments(state_pages)
                .and_then(|page_fragments| {
                    self.copy_state(&page_fragments, recurrent_state_fragments)
                }),
            RecurrentStateSource::Zeroed => {
                recurrent_state_fragments.iter().try_for_each(|fragment| {
                    self.kernels
                        .device()
                        .zero_memory(fragment)
                        .map_err(CudaBackendError::StateSlotNotZeroed)
                })
            }
        }
        .and_then(|()| {
            initial_saves
                .iter()
                .try_for_each(|save| self.save_snapshot(recurrent_state_fragments, save))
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
        let CudaReadoutRowSizes {
            hidden_width,
            hidden_row_byte_count,
            ..
        } = self.readout_row_sizes;
        let readout_count = logit_readouts
            .len()
            .saturating_add(hidden_state_readouts.len());

        u32::try_from(readout_count)
            .map_err(CudaBackendError::ReadoutCountExceedsU32)
            .and_then(|readout_count| {
                NonZeroU32::new(readout_count).map_or(Ok(()), |readout_rows| {
                    self.round_launches
                        .readout_gather
                        .launch_all(
                            &self.kernels,
                            ReadoutGatherCounts {
                                final_hidden_state_rows: *token_count,
                                readout_rows,
                            },
                        )
                        .map_err(CudaBackendError::KernelFailed)
                })
            })
            .and_then(|()| self.read_out_logits(logit_readouts, readouts))
            .and_then(|()| match &self.round_launches.hidden_state_readout {
                CudaHiddenStateReadoutLaunches::FinalHiddenStates => self
                    .downloaded(
                        &workspace.readout_rows,
                        logit_readouts.len().saturating_mul(hidden_row_byte_count),
                        hidden_state_readouts
                            .len()
                            .saturating_mul(hidden_row_byte_count),
                        &Bf16Dtype,
                    )
                    .map(|values| {
                        Self::insert_rows(readouts, hidden_state_readouts, &values, hidden_width);
                    }),
                CudaHiddenStateReadoutLaunches::Program(readout_program) => self
                    .read_out_through_program(
                        readout_program,
                        logit_readouts.len(),
                        hidden_state_readouts,
                        readouts,
                    ),
            })
    }

    fn read_out_logits(
        &self,
        logit_readouts: &[RoundReadout],
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
    ) -> Result<(), CudaBackendError> {
        match self.round_launches.logit_projection {
            CudaLogitProjection::Enabled(logit_projection) => logit_readouts
                .chunks(self.host_step_capacity.batch_row_capacity.get())
                .try_fold(0_usize, |first_input_row, chunk| {
                    u32::try_from(chunk.len())
                        .map_err(CudaBackendError::ReadoutChunkRowsExceedU32)
                        .and_then(|row_count| {
                            NonZeroU32::new(row_count).ok_or(CudaBackendError::ReadoutChunkEmpty)
                        })
                        .and_then(|row_count| {
                            logit_projection
                                .launch_chunk(&self.kernels, first_input_row, row_count)
                                .map_err(CudaBackendError::KernelFailed)
                        })
                        .and_then(|()| {
                            self.downloaded(
                                &logit_projection.logit_chunk_region(),
                                0,
                                chunk
                                    .len()
                                    .saturating_mul(self.readout_row_sizes.logit_row_byte_count),
                                &F32Dtype,
                            )
                        })
                        .map(|values| {
                            Self::insert_rows(
                                readouts,
                                chunk,
                                &values,
                                self.readout_row_sizes.vocabulary_width,
                            );

                            first_input_row.saturating_add(chunk.len())
                        })
                })
                .map(drop),
            CudaLogitProjection::Disabled => {
                let requested_row_count = logit_readouts.len();

                (requested_row_count == 0).then_some(()).ok_or(
                    CudaBackendError::LogitReadoutDisabled {
                        requested_row_count,
                    },
                )
            }
        }
    }

    fn read_out_through_program(
        &self,
        CudaReadoutProgramLaunches {
            kernel_launch_list,
            final_hidden_state_rows,
            returned_planes,
            returned_width,
            chunk_row_capacity,
        }: &CudaReadoutProgramLaunches,
        first_readout_row: usize,
        hidden_state_readouts: &[RoundReadout],
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
    ) -> Result<(), CudaBackendError> {
        let hidden_row_byte_count = self.readout_row_sizes.hidden_row_byte_count;

        hidden_state_readouts
            .chunks(chunk_row_capacity.get())
            .try_fold(first_readout_row, |chunk_first_row, chunk| {
                let chunk_byte_count = chunk.len().saturating_mul(hidden_row_byte_count);

                u32::try_from(chunk.len())
                    .map_err(CudaBackendError::ReadoutChunkRowsExceedU32)
                    .and_then(|chunk_rows| {
                        NonZeroU32::new(chunk_rows).ok_or(CudaBackendError::ReadoutChunkEmpty)
                    })
                    .and_then(|chunk_rows| {
                        self.memory
                            .workspace
                            .readout_rows
                            .sub_region(
                                chunk_first_row.saturating_mul(hidden_row_byte_count),
                                chunk_byte_count,
                            )
                            .and_then(|source| {
                                final_hidden_state_rows.sub_region(0, chunk_byte_count).map(
                                    |destination| RegionCopy {
                                        source,
                                        destination,
                                    },
                                )
                            })
                            .map_err(CudaBackendError::ReadoutChunkNotCarved)
                            .and_then(
                                |RegionCopy {
                                     source,
                                     destination,
                                 }| {
                                    self.kernels
                                        .device()
                                        .copy_within_device(&source, &destination)
                                        .map_err(CudaBackendError::ReadoutChunkNotCopied)
                                },
                            )
                            .and_then(|()| {
                                kernel_launch_list
                                    .launch_all(&self.kernels, ReadoutProgramCounts { chunk_rows })
                                    .map_err(CudaBackendError::KernelFailed)
                            })
                    })
                    .and_then(|()| {
                        returned_planes
                            .iter()
                            .map(|CudaReturnedReadoutPlane { rows, width }| {
                                self.downloaded(
                                    rows,
                                    0,
                                    chunk
                                        .len()
                                        .saturating_mul(*width)
                                        .saturating_mul(size_of::<f32>()),
                                    &F32Dtype,
                                )
                            })
                            .collect::<Result<Vec<Vec<f64>>, CudaBackendError>>()
                    })
                    .map(|plane_values| {
                        let values: Vec<f64> = (0..chunk.len())
                            .flat_map(|row_index| {
                                plane_values.iter().zip(returned_planes).flat_map(
                                    move |(values, CudaReturnedReadoutPlane { width, .. })| {
                                        values
                                            .chunks(*width)
                                            .nth(row_index)
                                            .into_iter()
                                            .flatten()
                                            .copied()
                                    },
                                )
                            })
                            .collect();

                        Self::insert_rows(readouts, chunk, &values, *returned_width);

                        chunk_first_row.saturating_add(chunk.len())
                    })
            })
            .map(drop)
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
                saves.iter().try_for_each(|save| {
                    self.save_snapshot(&planned.state_slot.recurrent_state_fragments, save)
                })
            },
        )
    }

    fn save_snapshot(
        &self,
        state_slot_fragments: &[CudaDeviceRegion],
        RecurrentStateSnapshotSave { state_pages, .. }: &RecurrentStateSnapshotSave,
    ) -> Result<(), CudaBackendError> {
        self.snapshot_fragments(state_pages)
            .and_then(|page_fragments| self.copy_state(state_slot_fragments, &page_fragments))
    }

    fn snapshot_fragments(
        &self,
        state_pages: &[u32],
    ) -> Result<Vec<CudaDeviceRegion>, CudaBackendError> {
        let bytes_per_state_slot = self.state_slot_regions.bytes_per_state_slot;

        self.page_fragments(state_pages).and_then(|page_fragments| {
            let snapshot_byte_count = page_fragments
                .iter()
                .map(|&CudaDeviceRegion { byte_count, .. }| byte_count)
                .fold(0_usize, usize::saturating_add);

            (snapshot_byte_count >= bytes_per_state_slot)
                .then_some(page_fragments)
                .ok_or(CudaBackendError::SnapshotStatePagesHoldLessThanStateSlot {
                    state_page_count: state_pages.len(),
                    snapshot_byte_count,
                    bytes_per_state_slot,
                })
        })
    }

    fn upload_assigned_kv_page_table(
        &self,
        PlannedSequence {
            scheduled,
            state_slot:
                CudaStateSlot {
                    kv_page_table_region,
                    ..
                },
            ..
        }: &PlannedSequence<'_>,
    ) -> Result<(), CudaBackendError> {
        match &scheduled.kv_page_table_source {
            KvPageTableSource::Assigned { kv_pages } => self
                .kernels
                .device()
                .copy_to_device(
                    kv_page_table_region,
                    0,
                    &kv_pages
                        .iter()
                        .flat_map(|kv_page| kv_page.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .map_err(CudaBackendError::KvPageTableNotWritten),
            KvPageTableSource::Resident => Ok(()),
        }
    }

    fn upload_metadata(
        &self,
        RoundBatch { metadata, .. }: &RoundBatch<'_, '_>,
    ) -> Result<(), CudaBackendError> {
        let regions = &self.memory.workspace.metadata;
        let write = |region: &CudaDeviceRegion, values: &[u32]| {
            self.kernels
                .device()
                .copy_to_device(
                    region,
                    0,
                    &values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .map_err(CudaBackendError::StepMetadataNotWritten)
        };

        write(&regions.token_ids, &metadata.token_ids)
            .and_then(|()| write(&regions.token_positions, &metadata.token_positions))
            .and_then(|()| {
                write(
                    &regions.token_key_value_slots,
                    &metadata.token_key_value_slots,
                )
            })
            .and_then(|()| {
                write(
                    &regions.token_page_table_offsets,
                    &metadata.token_page_table_offsets,
                )
            })
            .and_then(|()| write(&regions.readout_row_indices, &metadata.readout_row_indices))
            .and_then(|()| {
                write(
                    &regions.sequence_token_starts,
                    &metadata.sequence_token_starts,
                )
            })
            .and_then(|()| {
                write(
                    &regions.sequence_token_counts,
                    &metadata.sequence_token_counts,
                )
            })
            .and_then(|()| {
                write(
                    &regions.sequence_state_slots,
                    &metadata.sequence_state_slots,
                )
            })
    }

    fn upload_weights(
        kernels: &CudaKernels,
        CudaModelWeights { checkpoints, .. }: &CudaModelWeights,
        weight_uploads: &[WeightUpload],
    ) -> Result<(), CudaBackendError> {
        let tensor_count = checkpoints
            .iter()
            .map(|ValidatedSafetensorsCheckpoint { tensors }| tensors.len())
            .sum();
        let located_tensors = checkpoints
            .iter()
            .flat_map(|ValidatedSafetensorsCheckpoint { tensors }| tensors)
            .map(|located_tensor| (located_tensor.schema_entry.name.as_str(), located_tensor))
            .collect::<BTreeMap<&str, &LocatedTensor>>();
        let repeated_across_checkpoints =
            CudaBackendError::WeightTensorsRepeatedAcrossCheckpoints {
                tensor_count,
                distinct_tensor_count: located_tensors.len(),
            };

        (located_tensors.len() == tensor_count)
            .then_some(located_tensors)
            .ok_or(repeated_across_checkpoints)
            .and_then(|located_tensors| {
                weight_uploads
                    .iter()
                    .try_for_each(|WeightUpload { region, source }| {
                        encoded_weight_upload(source, region.byte_count, &located_tensors).and_then(
                            |bytes| {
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
                            },
                        )
                    })
            })
    }
}

impl Backend for CudaBackend {
    type Error = CudaBackendError;

    fn embedding_row_count(&self) -> u32 {
        self.memory.embedding.layout.row_count.get()
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn run_step(&mut self, step: &BackendStep) -> Result<BackendStepOutput, Self::Error> {
        StepPlan::new(
            step,
            &self.host_step_capacity,
            self.cache_capacity,
            &self.state_slot_regions,
            &self.resident_kv_page_tables,
        )
        .and_then(|plan| self.execute(&plan))
        .inspect(|_| self.make_assigned_kv_page_tables_resident(step))
    }
}
