use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_model_variant::model_variant::ModelVariant;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::constants::MAX_BATCH_ROWS;
use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_fixed_memory::CudaFixedMemory;
use crate::planned_fixed_memory::PlannedFixedMemory;
use crate::reserved_cuda_backend::ReservedCudaBackend;

pub struct PlannedCudaBackend {
    pub reserved_backend: ReservedCudaBackend,
    pub capacity_plan: CapacityPlan,
}

impl PlannedCudaBackend {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a layout that overflows, or the [`CudaBackendError::SingleBatchRowNotFitting`] of a single batch row when not even one fits beside one full-context sequence.
    pub fn with_most_batch_rows(
        reserved_backend: ReservedCudaBackend,
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        variant: &dyn ModelVariant,
        device: &dyn DeviceProfile,
    ) -> Result<Self, CudaBackendError> {
        match CapacityPlan::new(variant, device, &reserved_backend.fixed_memory.profile) {
            Ok(capacity_plan) => Ok(Self {
                reserved_backend,
                capacity_plan,
            }),
            Err(_most_batch_rows_not_fitting) => {
                let ReservedCudaBackend {
                    kernels,
                    arena,
                    fixed_memory:
                        CudaFixedMemory {
                            step_capacity:
                                CudaStepCapacity {
                                    max_kv_pages_per_sequence,
                                    ..
                                },
                            ..
                        },
                } = reserved_backend;
                let planned_fixed_memory = |batch_row_capacity: NonZeroU32| {
                    ReservedCudaBackend::laid_out_fixed_memory(
                        decoder_layout,
                        logit_readout,
                        hidden_state_readout,
                        arena.device_pointer,
                        max_kv_pages_per_sequence,
                        batch_row_capacity,
                    )
                    .and_then(|fixed_memory| {
                        CapacityPlan::new(variant, device, &fixed_memory.profile)
                            .map_err(CudaBackendError::SingleBatchRowNotFitting)
                            .map(|capacity_plan| PlannedFixedMemory {
                                fixed_memory,
                                capacity_plan,
                            })
                    })
                };

                planned_fixed_memory(NonZeroU32::MIN)
                    .map(|fewest_batch_rows| {
                        let mut fitting = fewest_batch_rows;
                        let mut fewest_unfitting_batch_rows = MAX_BATCH_ROWS;
                        let mut batch_row_gap = MAX_BATCH_ROWS.get().saturating_sub(1);

                        while batch_row_gap > 1 {
                            let batch_row_capacity = fitting
                                .fixed_memory
                                .step_capacity
                                .batch_row_capacity
                                .saturating_add(batch_row_gap / 2);

                            match planned_fixed_memory(batch_row_capacity) {
                                Ok(planned) => fitting = planned,
                                Err(_batch_rows_not_fitting) => {
                                    fewest_unfitting_batch_rows = batch_row_capacity;
                                }
                            }

                            batch_row_gap = fewest_unfitting_batch_rows.get().saturating_sub(
                                fitting.fixed_memory.step_capacity.batch_row_capacity.get(),
                            );
                        }

                        fitting
                    })
                    .map(
                        |PlannedFixedMemory {
                             fixed_memory,
                             capacity_plan,
                         }| Self {
                            reserved_backend: ReservedCudaBackend {
                                kernels,
                                arena,
                                fixed_memory,
                            },
                            capacity_plan,
                        },
                    )
            }
        }
    }
}
