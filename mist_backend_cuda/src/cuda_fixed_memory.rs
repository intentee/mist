use mist_backend::backend_profile::BackendProfile;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;
use mist_cuda_memory_layout::unplaced_arena_array::UnplacedArenaArray;

pub struct CudaFixedMemory {
    pub fixed_layout: CudaMemoryLayout<UnplacedArenaArray>,
    pub step_capacity: CudaStepCapacity,
    pub profile: BackendProfile,
}
