use std::num::NonZeroU32;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::schedule_counts::ScheduleCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundCounts {
    pub tokens: NonZeroU32,
    pub sequences: NonZeroU32,
    pub page_table_entries: NonZeroU32,
}

impl ScheduleCounts for RoundCounts {
    fn ensure_within(
        self,
        Self {
            tokens: token_capacity,
            sequences: sequence_capacity,
            page_table_entries: page_table_entry_capacity,
        }: Self,
    ) -> Result<(), CudaKernelsError> {
        let Self {
            tokens: token_count,
            sequences: sequence_count,
            page_table_entries: page_table_entry_count,
        } = self;

        if token_count > token_capacity {
            Err(CudaKernelsError::RoundTokensPastScheduleCapacity {
                token_count,
                token_capacity,
            })
        } else if sequence_count > sequence_capacity {
            Err(CudaKernelsError::RoundSequencesPastScheduleCapacity {
                sequence_count,
                sequence_capacity,
            })
        } else if page_table_entry_count > page_table_entry_capacity {
            Err(
                CudaKernelsError::RoundPageTableEntriesPastScheduleCapacity {
                    page_table_entry_count,
                    page_table_entry_capacity,
                },
            )
        } else {
            Ok(())
        }
    }
}
