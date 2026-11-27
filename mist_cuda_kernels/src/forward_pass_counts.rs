use std::num::NonZeroU32;

use crate::count_values::CountValues;
use crate::cuda_kernels_error::CudaKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ForwardPassCounts {
    pub tokens: NonZeroU32,
    pub sequences: NonZeroU32,
    pub page_table_entries: NonZeroU32,
}

impl CountValues for ForwardPassCounts {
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
            Err(CudaKernelsError::ForwardPassTokensExceedStepCapacity {
                token_count,
                token_capacity,
            })
        } else if sequence_count > sequence_capacity {
            Err(CudaKernelsError::ForwardPassSequencesExceedStepCapacity {
                sequence_count,
                sequence_capacity,
            })
        } else if page_table_entry_count > page_table_entry_capacity {
            Err(
                CudaKernelsError::ForwardPassPageTableEntriesExceedStepCapacity {
                    page_table_entry_count,
                    page_table_entry_capacity,
                },
            )
        } else {
            Ok(())
        }
    }
}
