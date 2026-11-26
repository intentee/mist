use crate::weight_upload::WeightUpload;

#[derive(Clone, Debug, PartialEq)]
pub struct FinishedMemoryLayout {
    pub weight_uploads: Vec<WeightUpload>,
    pub fixed_end_device_pointer: u64,
    pub bytes_per_kv_page: u64,
    pub bytes_per_state_slot: u64,
}
