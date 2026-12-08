use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4OperandTensorMaps {
    pub packed_codes: CudaTensorMap,
    pub block_scales: CudaTensorMap,
}
