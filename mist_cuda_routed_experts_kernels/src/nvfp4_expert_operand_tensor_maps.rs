use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;
use mist_cuda_driver_api::cuda_tensor_map_byte_rows::CudaTensorMapByteRows;
use mist_cuda_driver_api::cuda_tensor_map_swizzle::CudaTensorMapSwizzle;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4ExpertOperandTensorMaps {
    pub packed_codes: CudaTensorMap,
    pub block_scales: CudaTensorMap,
}

impl Nvfp4ExpertOperandTensorMaps {
    pub(crate) fn encode(
        packed_codes: CudaDeviceRegion,
        block_scales: CudaDeviceRegion,
        row_bytes: Nvfp4RowBytes,
        box_rows: u32,
        chunk_packed_bytes: u32,
        chunk_scale_bytes: u32,
    ) -> Result<Self, RoutedExpertsKernelsError> {
        Self::encode_region(
            packed_codes,
            row_bytes.packed_byte_count(),
            chunk_packed_bytes,
            box_rows,
            CudaTensorMapSwizzle::Bytes128,
        )
        .and_then(|packed_map| {
            Self::encode_region(
                block_scales,
                row_bytes.block_scale_byte_count(),
                chunk_scale_bytes,
                box_rows,
                CudaTensorMapSwizzle::Unswizzled,
            )
            .map(|scale_map| Self {
                packed_codes: packed_map,
                block_scales: scale_map,
            })
        })
    }

    fn encode_region(
        CudaDeviceRegion {
            device_pointer,
            byte_count,
        }: CudaDeviceRegion,
        row_bytes: NonZeroU32,
        box_row_bytes: u32,
        box_rows: u32,
        swizzle: CudaTensorMapSwizzle,
    ) -> Result<CudaTensorMap, RoutedExpertsKernelsError> {
        let row_byte_count = NonZeroU64::from(row_bytes);
        let region_bytes = u64::try_from(byte_count).unwrap_or(u64::MAX);
        let byte_rows = CudaTensorMapByteRows {
            device_pointer,
            row_byte_count,
            row_count: region_bytes / row_byte_count,
            box_row_bytes,
            box_rows,
            swizzle,
        };

        CudaTensorMap::of_byte_rows(byte_rows)
            .map_err(|source| RoutedExpertsKernelsError::TensorMapNotEncoded { byte_rows, source })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
    use mist_cuda_driver_api::cuda_tensor_map_swizzle::CudaTensorMapSwizzle;

    use super::Nvfp4ExpertOperandTensorMaps;
    use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;

    #[test]
    fn unaligned_region_reports_tensor_map_not_encoded() {
        let result = Nvfp4ExpertOperandTensorMaps::encode_region(
            CudaDeviceRegion {
                device_pointer: 1,
                byte_count: 4096,
            },
            NonZeroU32::new(128).unwrap(),
            128,
            32,
            CudaTensorMapSwizzle::Bytes128,
        );
        assert!(matches!(
            result,
            Err(RoutedExpertsKernelsError::TensorMapNotEncoded { .. })
        ));
    }
}
