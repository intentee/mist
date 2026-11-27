use crate::cuda_device_region_error::CudaDeviceRegionError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaDeviceRegion {
    pub device_pointer: u64,
    pub byte_count: usize,
}

impl CudaDeviceRegion {
    /// # Errors
    ///
    /// Returns the [`CudaDeviceRegionError`] of a sub-region that does not lie inside this region, whose offset does not fit a 64-bit device address, or that lies past the device address space.
    pub fn sub_region(
        &self,
        byte_offset: usize,
        byte_count: usize,
    ) -> Result<Self, CudaDeviceRegionError> {
        byte_offset
            .checked_add(byte_count)
            .filter(|&byte_end| byte_end <= self.byte_count)
            .ok_or(CudaDeviceRegionError::SubRegionOutsideRegion {
                byte_offset,
                byte_count,
                region_byte_count: self.byte_count,
            })
            .and_then(|_byte_end| {
                u64::try_from(byte_offset).map_err(CudaDeviceRegionError::SubRegionOffsetExceedsU64)
            })
            .and_then(|device_offset| {
                self.device_pointer.checked_add(device_offset).ok_or(
                    CudaDeviceRegionError::SubRegionPastDeviceAddressSpace {
                        device_pointer: self.device_pointer,
                        byte_offset: device_offset,
                    },
                )
            })
            .map(|device_pointer| Self {
                device_pointer,
                byte_count,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::CudaDeviceRegion;
    use crate::cuda_device_region_error::CudaDeviceRegionError;

    const REGION: CudaDeviceRegion = CudaDeviceRegion {
        device_pointer: 4096,
        byte_count: 10,
    };

    #[test]
    fn sub_region_starts_at_its_offset_into_the_region() {
        assert_eq!(
            REGION.sub_region(4, 6),
            Ok(CudaDeviceRegion {
                device_pointer: 4100,
                byte_count: 6
            })
        );
    }

    #[test]
    fn sub_region_past_the_device_address_space_is_rejected() {
        assert_eq!(
            CudaDeviceRegion {
                device_pointer: u64::MAX,
                byte_count: 2,
            }
            .sub_region(1, 1),
            Err(CudaDeviceRegionError::SubRegionPastDeviceAddressSpace {
                device_pointer: u64::MAX,
                byte_offset: 1,
            })
        );
    }

    #[test]
    fn sub_region_past_its_region_is_rejected() {
        assert_eq!(
            REGION.sub_region(4, 7),
            Err(CudaDeviceRegionError::SubRegionOutsideRegion {
                byte_offset: 4,
                byte_count: 7,
                region_byte_count: 10,
            })
        );
    }
}
