use thiserror::Error;

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum CudaDeviceRegionError {
    #[error(
        "the sub-region of {byte_count} bytes at offset {byte_offset} goes past its region of {region_byte_count} bytes"
    )]
    SubRegionOutsideRegion {
        byte_offset: usize,
        byte_count: usize,
        region_byte_count: usize,
    },
}
