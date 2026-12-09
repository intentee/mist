use crate::cuda_recurrent_state_fragment_map::CudaRecurrentStateFragmentMap;
use crate::unplaced_kv_page_pool::UnplacedKvPagePool;
use crate::weight_upload::WeightUpload;

#[derive(Clone, Debug, PartialEq)]
pub struct FinishedMemoryLayout {
    pub weight_uploads: Vec<WeightUpload>,
    pub fixed_end_device_pointer: u64,
    pub kv_page_pool: UnplacedKvPagePool,
    pub recurrent_state_fragment_map: CudaRecurrentStateFragmentMap,
}
