use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CudaReadoutOperationRegions {
    Affine {
        weight: CudaDeviceRegion,
        bias: CudaDeviceRegion,
    },
    LayerNorm {
        weight: CudaDeviceRegion,
        bias: CudaDeviceRegion,
        epsilon: f64,
    },
}
