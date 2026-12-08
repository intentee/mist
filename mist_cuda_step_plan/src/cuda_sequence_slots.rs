use mist_backend::backend_step::BackendStep;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;

use crate::assigned_sequence_pages::AssignedSequencePages;
use crate::cuda_sequence_slot::CudaSequenceSlot;
use crate::cuda_sequence_slot_pages::CudaSequenceSlotPages;
use crate::cuda_sequence_slot_tables::CudaSequenceSlotTables;
use crate::cuda_step_plan_error::CudaStepPlanError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaSequenceSlots {
    pub sequence_slots: Vec<CudaSequenceSlot>,
}

impl CudaSequenceSlots {
    /// # Errors
    ///
    /// Returns the [`CudaStepPlanError`] of a slot, KV page table offset or recurrent state fragment count past its integer type, or of a slot's KV page table or fragment address row whose bytes overflow or that cannot be carved out of the workspace.
    pub fn of_memory_layout(
        CudaMemoryLayout {
            workspace,
            recurrent_state_fragment_map,
            ..
        }: &CudaMemoryLayout,
        &CudaStepCapacity {
            batch_row_capacity,
            max_kv_pages_per_sequence,
            ..
        }: &CudaStepCapacity,
    ) -> Result<Self, CudaStepPlanError> {
        let slot_row_of_table =
            |table: &CudaDeviceRegion,
             slot_index: usize,
             row_byte_count: usize,
             overflow: CudaStepPlanError,
             not_carved: fn(CudaDeviceRegionError) -> CudaStepPlanError| {
                slot_index
                    .checked_mul(row_byte_count)
                    .ok_or(overflow)
                    .and_then(|byte_offset| {
                        table
                            .sub_region(byte_offset, row_byte_count)
                            .map_err(not_carved)
                    })
            };

        u32::try_from(recurrent_state_fragment_map.placements.len())
            .map_err(CudaStepPlanError::RecurrentStateFragmentCountExceedsU32)
            .and_then(|fragment_count| {
                checked_region_byte_count(&[fragment_count], size_of::<u64>())
                    .ok_or(CudaStepPlanError::RecurrentStateFragmentAddressRowOverflow)
            })
            .and_then(|fragment_address_row_byte_count| {
                checked_region_byte_count(&[max_kv_pages_per_sequence.get()], size_of::<u32>())
                    .ok_or(CudaStepPlanError::KvPageTableRegionByteCountOverflow)
                    .and_then(|kv_page_table_row_byte_count| {
                        (0..batch_row_capacity.get())
                            .map(|sequence_slot| {
                                let kv_page_table_offset = sequence_slot
                                    .checked_mul(max_kv_pages_per_sequence.get())
                                    .ok_or(CudaStepPlanError::KvPageTableOffsetExceedsU32 {
                                        sequence_slot,
                                    });

                                usize::try_from(sequence_slot)
                                    .map_err(CudaStepPlanError::SequenceSlotExceedsUsize)
                                    .and_then(|slot_index| {
                                        kv_page_table_offset.and_then(|kv_page_table_offset| {
                                            slot_row_of_table(
                                                &workspace.kv_page_tables,
                                                slot_index,
                                                kv_page_table_row_byte_count,
                                                CudaStepPlanError::KvPageTableRegionByteCountOverflow,
                                                CudaStepPlanError::KvPageTableRegionNotCarved,
                                            )
                                            .and_then(|kv_page_table_region| {
                                                slot_row_of_table(
                                                    &workspace.recurrent_state_fragment_addresses,
                                                    slot_index,
                                                    fragment_address_row_byte_count,
                                                    CudaStepPlanError::RecurrentStateFragmentAddressRowOverflow,
                                                    CudaStepPlanError::RecurrentStateFragmentAddressRowNotCarved,
                                                )
                                                .map(|recurrent_state_fragment_addresses| {
                                                    CudaSequenceSlot {
                                                        tables: CudaSequenceSlotTables {
                                                            kv_page_table_region,
                                                            kv_page_table_offset,
                                                            recurrent_state_fragment_addresses,
                                                        },
                                                        pages: CudaSequenceSlotPages::NotAssigned,
                                                    }
                                                })
                                            })
                                        })
                                    })
                            })
                            .collect::<Result<Vec<CudaSequenceSlot>, CudaStepPlanError>>()
                    })
            })
            .map(|sequence_slots| Self { sequence_slots })
    }

    /// # Errors
    ///
    /// Returns [`CudaStepPlanError::SequenceSlotOutsideBackend`] for a sequence that assigns pages to a slot past the backend's.
    pub fn set_slot_pages_to_new_assignments_of_successful_step(
        &mut self,
        BackendStep { sequences }: &BackendStep,
    ) -> Result<(), CudaStepPlanError> {
        let sequence_slot_count = self.sequence_slots.len();

        sequences.iter().try_for_each(
            |ScheduledSequence {
                 sequence_slot,
                 pages_source,
                 ..
             }| match pages_source {
                SequencePagesSource::Assigned {
                    kv_pages,
                    recurrent_state_pages,
                } => usize::try_from(*sequence_slot)
                    .ok()
                    .and_then(|slot_index| self.sequence_slots.get_mut(slot_index))
                    .map(|CudaSequenceSlot { pages, .. }| {
                        *pages = CudaSequenceSlotPages::Assigned(AssignedSequencePages {
                            kv_page_table_length: kv_pages.len(),
                            recurrent_state_pages: recurrent_state_pages.clone(),
                        });
                    })
                    .ok_or(CudaStepPlanError::SequenceSlotOutsideBackend {
                        sequence_slot: *sequence_slot,
                        sequence_slot_count,
                    }),
                SequencePagesSource::Resident => Ok(()),
            },
        )
    }
}
