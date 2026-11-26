use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArenaArray {
    pub region: CudaDeviceRegion,
    pub unit_byte_count: usize,
}

impl ArenaArray {
    #[must_use]
    pub fn checked_unit(&self, index: u32) -> Option<CudaDeviceRegion> {
        usize::try_from(index)
            .ok()
            .and_then(|index| index.checked_mul(self.unit_byte_count))
            .and_then(|byte_offset| {
                self.region
                    .sub_region(byte_offset, self.unit_byte_count)
                    .ok()
            })
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

    use super::ArenaArray;

    fn array() -> ArenaArray {
        ArenaArray {
            region: CudaDeviceRegion {
                device_pointer: 1000,
                byte_count: 30,
            },
            unit_byte_count: 10,
        }
    }

    #[test]
    fn unit_is_its_index_times_the_unit_size_into_the_array() {
        assert_eq!(
            array().checked_unit(2),
            Some(CudaDeviceRegion {
                device_pointer: 1020,
                byte_count: 10
            })
        );
    }

    #[test]
    fn unit_past_the_array_is_rejected() {
        assert_eq!(array().checked_unit(3), None);
    }
}
