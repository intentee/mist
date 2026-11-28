use mist_backend::backend_profile::BackendProfile;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;
use mist_cuda_memory_layout::unplaced_kv_page_pool::UnplacedKvPagePool;
use mist_cuda_memory_layout::unplaced_layer_key_or_value_slice_of_every_kv_page::UnplacedLayerKeyOrValueSliceOfEveryKvPage;

pub struct CudaFixedMemory {
    pub fixed_layout:
        CudaMemoryLayout<UnplacedLayerKeyOrValueSliceOfEveryKvPage, UnplacedKvPagePool>,
    pub step_capacity: CudaStepCapacity,
    pub profile: BackendProfile,
}
