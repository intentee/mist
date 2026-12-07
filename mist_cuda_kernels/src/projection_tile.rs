use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::mma_row_grid_tile::MmaRowGridTile;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProjectionTile {
    pub rows: c_uint,
    pub warps: c_uint,
    pub columns_per_warp: c_uint,
    pub chunk_input_columns: c_uint,
    pub vector_load_bytes: u16,
    pub mma_output_columns_per_warp: c_uint,
    pub mma_k_group_row_bytes: c_uint,
    pub mma_short_tile_rows: c_uint,
    pub mma_tall_tile_rows: c_uint,
    pub mma_tall_tiles_max_call_rows: c_uint,
    pub mma_row_grid_tile: MmaRowGridTile,
    pub mma_large_row_grid_tile: MmaRowGridTile,
    pub mma_large_row_grid_tile_staged_by_tma: MmaRowGridTile,
    pub mma_row_grid_chunk_input_column_bytes: c_uint,
    pub nvfp4_expert_tile_mma_warps: c_uint,
    pub nvfp4_expert_tile_rows: c_uint,
    pub nvfp4_expert_tile_warps_with_staging: c_uint,
}

impl ProjectionTile {
    pub(crate) fn admits_vector_loads(
        self,
        CudaDeviceRegion { device_pointer, .. }: CudaDeviceRegion,
        row_element_count: NonZeroU32,
        element_byte_count: usize,
    ) -> bool {
        device_pointer.is_multiple_of(u64::from(self.vector_load_bytes))
            && checked_region_byte_count(&[row_element_count.get()], element_byte_count)
                .is_some_and(|row_byte_count| {
                    row_byte_count.is_multiple_of(usize::from(self.vector_load_bytes))
                })
    }

    pub(crate) const fn columns(self) -> c_uint {
        self.warps.saturating_mul(self.columns_per_warp)
    }

    pub(crate) fn ensure_mma_operands_vector_aligned(
        self,
        kernel: CudaKernel,
        operands: &[CudaDeviceRegion],
    ) -> Result<(), CudaKernelsError> {
        operands
            .iter()
            .all(|&CudaDeviceRegion { device_pointer, .. }| {
                device_pointer.is_multiple_of(u64::from(self.vector_load_bytes))
            })
            .then_some(())
            .ok_or(CudaKernelsError::MmaOperandsNotVectorAligned { kernel })
    }

    pub(crate) fn ensure_nvfp4_mma_input_columns_whole_k_groups(
        self,
        kernel: CudaKernel,
        row_bytes: Nvfp4RowBytes,
    ) -> Result<(), CudaKernelsError> {
        let input_column_count = row_bytes.columns();

        let k_group_input_columns = self
            .mma_k_group_row_bytes
            .saturating_mul(Nvfp4RowBytes::elements_per_packed_byte().get());

        input_column_count
            .get()
            .is_multiple_of(k_group_input_columns)
            .then_some(())
            .ok_or_else(|| CudaKernelsError::Nvfp4MmaInputColumnsNotWholeKGroups {
                kernel,
                input_column_count: input_column_count.get(),
                k_group_input_columns,
            })
    }
}
