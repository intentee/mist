use std::num::NonZeroU64;

use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;
use mist_cuda_driver_api::cuda_tensor_map_byte_rows::CudaTensorMapByteRows;

use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::tensor_map_box::TensorMapBox;
use crate::tensor_map_global_rows::TensorMapGlobalRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorMapLayout {
    pub global: TensorMapGlobalRows,
    pub copied_box: TensorMapBox,
}

impl TensorMapLayout {
    pub(crate) fn encoded(self) -> Result<CudaTensorMap, DenseProjectionKernelsError> {
        let Self {
            global: TensorMapGlobalRows { region, row_bytes },
            copied_box:
                TensorMapBox {
                    row_bytes: box_row_bytes,
                    rows: box_rows,
                    swizzle,
                },
        } = self;

        u64::try_from(region.byte_count)
            .map_err(DenseProjectionKernelsError::TensorMapRegionByteCountExceedsU64)
            .and_then(|region_byte_count| {
                let row_byte_count = NonZeroU64::from(row_bytes);

                let byte_rows = CudaTensorMapByteRows {
                    device_pointer: region.device_pointer,
                    row_byte_count,
                    row_count: region_byte_count / row_byte_count,
                    box_row_bytes,
                    box_rows,
                    swizzle,
                };

                CudaTensorMap::of_byte_rows(byte_rows).map_err(|source| {
                    DenseProjectionKernelsError::TensorMapNotEncoded { byte_rows, source }
                })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
    use mist_cuda_driver_api::cuda_device::CudaDevice;
    use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
    use mist_cuda_driver_api::cuda_status::CudaStatus;
    use mist_cuda_driver_api::cuda_tensor_map_swizzle::CudaTensorMapSwizzle;

    use super::TensorMapLayout;
    use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
    use crate::tensor_map_box::TensorMapBox;
    use crate::tensor_map_global_rows::TensorMapGlobalRows;

    #[test]
    fn rows_at_a_misaligned_address_are_named_by_the_error() {
        let device = CudaDevice::open(0).unwrap();

        device.make_current().unwrap();

        let encoded = TensorMapLayout {
            global: TensorMapGlobalRows {
                region: CudaDeviceRegion {
                    device_pointer: 8,
                    byte_count: 4_096,
                },
                row_bytes: NonZeroU32::new(128).unwrap(),
            },
            copied_box: TensorMapBox {
                row_bytes: 128,
                rows: 8,
                swizzle: CudaTensorMapSwizzle::Bytes128,
            },
        }
        .encoded();

        assert!(
            matches!(
                &encoded,
                Err(DenseProjectionKernelsError::TensorMapNotEncoded {
                    byte_rows,
                    source: CudaDriverError::TensorMapNotEncoded(CudaStatus { code: 1 })
                }) if byte_rows.device_pointer == 8 && byte_rows.row_count == 32
            ),
            "{encoded:?}"
        );
    }
}
