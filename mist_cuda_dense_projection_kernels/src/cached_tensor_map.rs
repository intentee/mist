use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;

use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CachedTensorMap {
    pub layout: TensorMapLayout,
    pub tensor_map: CudaTensorMap,
}
