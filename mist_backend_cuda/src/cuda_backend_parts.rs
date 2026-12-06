use crate::arena_bound_cuda_backend_state::ArenaBoundCudaBackendState;
use crate::cuda_kernels_and_arena::CudaKernelsAndArena;

pub struct CudaBackendParts {
    pub state: ArenaBoundCudaBackendState,
    pub kernels_and_arena: CudaKernelsAndArena,
}
