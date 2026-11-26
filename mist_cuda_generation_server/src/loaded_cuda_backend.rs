use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

pub struct LoadedCudaBackend {
    pub backend: CudaBackend,
    pub capacity_plan: CapacityPlan,
}
