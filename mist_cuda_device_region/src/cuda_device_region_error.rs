use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum CudaDeviceRegionError {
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
    #[error(
        "the sub-region at offset {byte_offset} of the region at device pointer {device_pointer} lies past the device address space"
    )]
    SubRegionPastDeviceAddressSpace {
        device_pointer: u64,
        byte_offset: u64,
    },
}
