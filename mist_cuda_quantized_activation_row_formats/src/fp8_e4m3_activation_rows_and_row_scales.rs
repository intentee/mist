use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fp8E4m3ActivationRowsAndRowScales {
    pub code_rows: CudaDeviceRegion,
    pub row_scales: CudaDeviceRegion,
}

impl WithoutBuffers for Fp8E4m3ActivationRowsAndRowScales {
    fn without_buffers(self) -> Self {
        Self {
            code_rows: self.code_rows.without_buffers(),
            row_scales: self.row_scales.without_buffers(),
        }
    }
}
