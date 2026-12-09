use crate::assigned_sequence_pages::AssignedSequencePages;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaSequenceSlotPages {
    NotAssigned,
    Assigned(AssignedSequencePages),
}
