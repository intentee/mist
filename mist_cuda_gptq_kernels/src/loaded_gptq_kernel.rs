use mist_cuda_driver_api::cuda_function::CudaFunction;
use mist_cuda_driver_api::cuda_module::CudaModule;

use crate::gptq_kernel::GptqKernel;

#[derive(Debug)]
pub struct LoadedGptqKernel {
    pub kernel: GptqKernel,
    pub module: CudaModule,
    pub function: CudaFunction,
}
