use crate::cuda_backend_geometry::CudaBackendGeometry;
use crate::cuda_kernels_and_arena::CudaKernelsAndArena;

pub struct UnloadedCudaBackend {
    pub geometry: CudaBackendGeometry,
    pub kernels_and_arena: CudaKernelsAndArena,
}
