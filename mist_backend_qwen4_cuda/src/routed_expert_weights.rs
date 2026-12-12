use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub enum RoutedExpertWeights {
    Nvfp4 {
        gate_up_packed: CudaDeviceRegion,
        gate_up_block_scales: CudaDeviceRegion,
        gate_up_shared_input_global_scale: CudaDeviceRegion,
        gate_up_accumulator_scales: CudaDeviceRegion,
        down_packed: CudaDeviceRegion,
        down_block_scales: CudaDeviceRegion,
        down_input_global_scales: CudaDeviceRegion,
        down_accumulator_scales: CudaDeviceRegion,
    },
    Bf16 {
        gate_up_proj: CudaDeviceRegion,
        down_proj: CudaDeviceRegion,
    },
}
