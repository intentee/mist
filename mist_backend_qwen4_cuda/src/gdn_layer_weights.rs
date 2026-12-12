use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct GdnLayerWeights {
    pub decay_rates_f64: CudaDeviceRegion,
    pub dt_biases_f64: CudaDeviceRegion,
    pub conv1d_f32: CudaDeviceRegion,
    pub in_proj_qkv_gate_decay_beta: CudaDeviceRegion,
    pub norm_f32: CudaDeviceRegion,
    pub out_proj: CudaDeviceRegion,
}
