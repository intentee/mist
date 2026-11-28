use crate::cuda_sequence_slot_pages::CudaSequenceSlotPages;
use crate::cuda_sequence_slot_tables::CudaSequenceSlotTables;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaSequenceSlot {
    pub tables: CudaSequenceSlotTables,
    pub pages: CudaSequenceSlotPages,
}
