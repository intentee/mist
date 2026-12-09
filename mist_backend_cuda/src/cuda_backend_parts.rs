use crate::arena_bound_cuda_backend_state::ArenaBoundCudaBackendState;
use crate::kernel_families_and_arena::KernelFamiliesAndArena;

pub struct CudaBackendParts {
    pub state: ArenaBoundCudaBackendState,
    pub kernel_families_and_arena: KernelFamiliesAndArena,
}
