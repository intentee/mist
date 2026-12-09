use std::ffi::c_uint;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::routed_experts_buffer_argument::RoutedExpertsBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertTiles {
    pub experts: CudaDeviceRegion,
    pub first_rows: CudaDeviceRegion,
    pub row_counts: CudaDeviceRegion,
    pub count: CudaDeviceRegion,
}

impl ExpertTiles {
    pub(crate) fn requirements(
        self,
        max_tile_count: c_uint,
        [
            tile_experts_argument,
            tile_first_rows_argument,
            tile_row_counts_argument,
            tile_count_argument,
        ]: [RoutedExpertsBufferArgument; 4],
    ) -> [BufferArgumentRequiredBytes<RoutedExpertsBufferArgument>; 4] {
        let Self {
            experts,
            first_rows,
            row_counts,
            count,
        } = self;
        let tile_array_byte_count = checked_region_byte_count(&[max_tile_count], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: tile_experts_argument,
                allocation: experts,
                required_byte_count: tile_array_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: tile_first_rows_argument,
                allocation: first_rows,
                required_byte_count: tile_array_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: tile_row_counts_argument,
                allocation: row_counts,
                required_byte_count: tile_array_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: tile_count_argument,
                allocation: count,
                required_byte_count: Some(size_of::<u32>()),
            },
        ]
    }
}

impl WithoutBuffers for ExpertTiles {
    fn without_buffers(self) -> Self {
        Self {
            experts: self.experts.without_buffers(),
            first_rows: self.first_rows.without_buffers(),
            row_counts: self.row_counts.without_buffers(),
            count: self.count.without_buffers(),
        }
    }
}
