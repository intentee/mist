use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

pub struct CudaQuantizedShard {
    pub kernels: CudaKernels,
    pub checkpoint: ValidatedSafetensorsCheckpoint,
}
