use crate::weight_upload::WeightUpload;

#[derive(Clone, Debug, PartialEq)]
pub struct FinishedMemoryLayout {
    pub weight_uploads: Vec<WeightUpload>,
    pub fixed_end_device_pointer: u64,
    pub kv_page_byte_count: u64,
    pub state_slot_byte_count: u64,
}
