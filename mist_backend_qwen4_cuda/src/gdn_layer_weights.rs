use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct GdnLayerWeights {
    pub decay_rates_f64: CudaDeviceRegion,
    pub dt_biases_f64: CudaDeviceRegion,
    pub conv1d_f32: CudaDeviceRegion,
    pub in_proj_qkv: CudaDeviceRegion,
    pub in_proj_z: CudaDeviceRegion,
    pub in_proj_a: CudaDeviceRegion,
    pub in_proj_b: CudaDeviceRegion,
    pub norm_f32: CudaDeviceRegion,
    pub out_proj: CudaDeviceRegion,
}
