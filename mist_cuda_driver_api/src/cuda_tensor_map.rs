use std::ffi::c_uint;

use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_status::CudaStatus;
use crate::cuda_tensor_map_byte_rows::CudaTensorMapByteRows;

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

/// `CU_TENSOR_MAP_DATA_TYPE_UINT8` = 0 in CUDA 13.2's `cuda.h`: the map addresses its rows as bytes.
const UINT8_DATA_TYPE: c_uint = 0;
/// `CU_TENSOR_MAP_INTERLEAVE_NONE` = 0 in CUDA 13.2's `cuda.h`.
const INTERLEAVE_NONE: c_uint = 0;
/// `CU_TENSOR_MAP_L2_PROMOTION_L2_128B` = 2 in CUDA 13.2's `cuda.h`, the promotion the vendored CUTLASS v4.8.1 gives its tensor maps (`tma_l2Promotion` in `cute/atom/copy_traits_sm90_tma.hpp`).
const L2_128_BYTE_PROMOTION: c_uint = 2;
/// `CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE` = 0 in CUDA 13.2's `cuda.h`: elements past the tensor are copied as zeros, not as the NaN of `CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA`.
const OUT_OF_BOUNDS_ZERO_FILL: c_uint = 0;
/// Element strides of a dense two-dimensional byte box.
const ELEMENT_STRIDES: [u32; 2] = [1, 1];

/// `CUtensorMap` of CUDA 13.2's `cuda.h`: `CU_TENSOR_MAP_NUM_QWORDS` = 16 words, aligned to 128 bytes.
#[repr(C, align(128))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaTensorMap {
    opaque: [u64; 16],
}

impl CudaTensorMap {
    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of rows the driver does not encode.
    pub fn of_byte_rows(
        CudaTensorMapByteRows {
            device_pointer,
            row_byte_count,
            row_count,
            box_row_bytes,
            box_rows,
            swizzle,
        }: CudaTensorMapByteRows,
    ) -> Result<Self, CudaDriverError> {
        let global_dimensions = [row_byte_count.get(), row_count];
        let global_strides = [row_byte_count.get()];
        let box_dimensions = [box_row_bytes, box_rows];
        let mut tensor_map = Self { opaque: [0; 16] };

        CudaStatus::result_of(
            unsafe {
                cu_tensor_map_encode_tiled(
                    &raw mut tensor_map,
                    UINT8_DATA_TYPE,
                    2,
                    device_pointer,
                    global_dimensions.as_ptr(),
                    global_strides.as_ptr(),
                    box_dimensions.as_ptr(),
                    ELEMENT_STRIDES.as_ptr(),
                    INTERLEAVE_NONE,
                    swizzle.code(),
                    L2_128_BYTE_PROMOTION,
                    OUT_OF_BOUNDS_ZERO_FILL,
                )
            },
            CudaDriverError::TensorMapNotEncoded,
        )
        .map(|()| tensor_map)
    }
}
