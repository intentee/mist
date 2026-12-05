use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum CudaDeviceRegionError {
    #[error("the byte counts of the consecutive sub-regions overflow when summed")]
    ConsecutiveSubRegionsByteCountsOverflow,
    #[error(
        "the consecutive sub-regions of {byte_count_sum} bytes in all go past their region of {region_byte_count} bytes"
    )]
    ConsecutiveSubRegionsOutsideRegion {
        byte_count_sum: usize,
        region_byte_count: usize,
    },
    #[error(
        "the sub-region at offset {byte_offset} of the region at device pointer {device_pointer} has an address that does not fit 64 bits"
    )]
    SubRegionAddressExceedsU64 {
        device_pointer: u64,
        byte_offset: u64,
    },
    #[error("the sub-region offset does not fit a 64-bit device address")]
    SubRegionOffsetExceedsU64(#[source] TryFromIntError),
    #[error(
        "the sub-region of {byte_count} bytes at offset {byte_offset} goes past its region of {region_byte_count} bytes"
    )]
    SubRegionOutsideRegion {
        byte_offset: usize,
        byte_count: usize,
        region_byte_count: usize,
    },
}
