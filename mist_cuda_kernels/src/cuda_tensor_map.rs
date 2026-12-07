use std::ffi::c_uint;
use std::num::NonZeroU64;

use mist_cuda_driver_api::cuda_status::CudaStatus;

use crate::constants::TENSOR_MAP_ELEMENT_STRIDES;
use crate::constants::TENSOR_MAP_INTERLEAVE_NONE;
use crate::constants::TENSOR_MAP_L2_128_BYTE_PROMOTION;
use crate::constants::TENSOR_MAP_OUT_OF_BOUNDS_ZERO_FILL;
use crate::constants::TENSOR_MAP_UINT8_DATA_TYPE;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::tensor_map_box::TensorMapBox;
use crate::tensor_map_global_rows::TensorMapGlobalRows;
use crate::tensor_map_layout::TensorMapLayout;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuTensorMapEncodeTiled"]
    fn cu_tensor_map_encode_tiled(
        tensor_map: *mut CudaTensorMap,
        tensor_data_type: c_uint,
        tensor_rank: c_uint,
        global_address: u64,
        global_dimensions: *const u64,
        global_strides: *const u64,
        box_dimensions: *const u32,
        element_strides: *const u32,
        interleave: c_uint,
        swizzle: c_uint,
        l2_promotion: c_uint,
        out_of_bounds_fill: c_uint,
    ) -> c_uint;
}

/// `CUtensorMap` of CUDA 13.2's `cuda.h`: `CU_TENSOR_MAP_NUM_QWORDS` = 16 words, aligned to 128 bytes.
#[repr(C, align(128))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaTensorMap {
    opaque: [u64; 16],
}

impl CudaTensorMap {
    pub(crate) fn encoded(layout: TensorMapLayout) -> Result<Self, CudaKernelsError> {
        let TensorMapLayout {
            global: TensorMapGlobalRows { region, row_bytes },
            copied_box:
                TensorMapBox {
                    row_bytes: box_row_bytes,
                    rows: box_rows,
                    swizzle,
                },
        } = layout;

        u64::try_from(region.byte_count)
            .map_err(CudaKernelsError::TensorMapRegionByteCountExceedsU64)
            .and_then(|region_byte_count| {
                let row_byte_count = NonZeroU64::from(row_bytes);
                let global_dimensions = [row_byte_count.get(), region_byte_count / row_byte_count];
                let global_strides = [row_byte_count.get()];
                let box_dimensions = [box_row_bytes, box_rows];
                let mut tensor_map = Self { opaque: [0; 16] };
                let status = CudaStatus {
                    code: unsafe {
                        cu_tensor_map_encode_tiled(
                            &raw mut tensor_map,
                            TENSOR_MAP_UINT8_DATA_TYPE,
                            2,
                            region.device_pointer,
                            global_dimensions.as_ptr(),
                            global_strides.as_ptr(),
                            box_dimensions.as_ptr(),
                            TENSOR_MAP_ELEMENT_STRIDES.as_ptr(),
                            TENSOR_MAP_INTERLEAVE_NONE,
                            swizzle.code(),
                            TENSOR_MAP_L2_128_BYTE_PROMOTION,
                            TENSOR_MAP_OUT_OF_BOUNDS_ZERO_FILL,
                        )
                    },
                };

                status
                    .is_success()
                    .then_some(tensor_map)
                    .ok_or(CudaKernelsError::TensorMapNotEncoded { layout, status })
            })
    }
}
