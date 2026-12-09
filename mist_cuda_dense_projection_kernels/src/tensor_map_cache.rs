use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;

use crate::cached_tensor_map::CachedTensorMap;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Debug, Default)]
pub struct TensorMapCache {
    cached: Vec<CachedTensorMap>,
}

impl TensorMapCache {
    pub(crate) fn tensor_map(
        &mut self,
        layout: TensorMapLayout,
    ) -> Result<CudaTensorMap, DenseProjectionKernelsError> {
        self.cached
            .iter()
            .find(|CachedTensorMap { layout: known, .. }| *known == layout)
            .map(|&CachedTensorMap { tensor_map, .. }| tensor_map)
            .map_or_else(
                || {
                    layout.encoded().inspect(|&tensor_map| {
                        self.cached.push(CachedTensorMap { layout, tensor_map });
                    })
                },
                Ok,
            )
    }
}
