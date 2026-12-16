use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::static_bf16_matrix::StaticBf16Matrix;

#[derive(Clone, Copy, Debug)]
pub struct GdnLayerWeights {
    pub decay_rates_f64: CudaDeviceRegion,
    pub dt_biases_f64: CudaDeviceRegion,
    pub conv1d_f32: CudaDeviceRegion,
    pub in_proj_qkv_gate_decay_beta: StaticBf16Matrix,
    pub norm_f32: CudaDeviceRegion,
    pub out_proj: StaticBf16Matrix,
}
