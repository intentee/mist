use mist_backend::backend_profile::BackendProfile;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::unplaced_kv_page_pool::UnplacedKvPagePool;
use mist_cuda_memory_layout::unplaced_layer_key_or_value_slice_of_every_kv_page::UnplacedLayerKeyOrValueSliceOfEveryKvPage;

use crate::cuda_backend_step_capacity::CudaBackendStepCapacity;

pub struct CudaFixedMemory {
    pub fixed_layout:
        CudaMemoryLayout<UnplacedLayerKeyOrValueSliceOfEveryKvPage, UnplacedKvPagePool>,
    pub step_capacity: CudaBackendStepCapacity,
    pub profile: BackendProfile,
    pub forward_pass_purpose: CudaForwardPassPurpose,
}
