use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::arena_array::ArenaArray;
use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::laid_out_region::LaidOutRegion;
use crate::unplaced_arena_array::UnplacedArenaArray;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArenaCursor {
    next_device_pointer: Result<u64, CudaMemoryLayoutError>,
}

impl ArenaCursor {
    #[must_use]
    pub const fn starting_at(device_pointer: u64) -> Self {
        Self {
            next_device_pointer: Ok(device_pointer),
        }
    }

    pub fn checked_byte_count(&mut self, byte_count: Option<u64>) -> u64 {
        byte_count.unwrap_or_else(|| {
            self.reject(CudaMemoryLayoutError::ArenaByteCountOverflow);

            0
        })
    }

    pub fn checked_nonzero(
        &mut self,
        value: Option<NonZeroU32>,
        failure: CudaMemoryLayoutError,
    ) -> NonZeroU32 {
        value.unwrap_or_else(|| {
            self.reject(failure);

            NonZeroU32::MIN
        })
    }

    pub fn checked_width(&mut self, width: Option<u32>) -> u32 {
        width.unwrap_or_else(|| {
            self.reject(CudaMemoryLayoutError::WidthOverflow);

            0
        })
    }

    /// # Errors
    ///
    /// Returns the first [`CudaMemoryLayoutError`] met while laying out regions.
    pub fn end_device_pointer(self) -> Result<u64, CudaMemoryLayoutError> {
        self.next_device_pointer
    }

    pub fn placed_array(
        &mut self,
        unit_count: u32,
        UnplacedArenaArray {
            unit_byte_count,
            element_byte_count,
        }: UnplacedArenaArray,
    ) -> ArenaArray {
        ArenaArray {
            region: self.region_of_elements(&[unit_count], unit_byte_count, element_byte_count),
            unit_byte_count,
        }
    }

    pub fn region_of_elements(
        &mut self,
        element_counts: &[u32],
        element_byte_count: usize,
        alignment: usize,
    ) -> CudaDeviceRegion {
        let laid_out = self
            .next_device_pointer
            .clone()
            .and_then(|next_device_pointer| {
                checked_region_byte_count(element_counts, element_byte_count)
                    .and_then(|byte_count| {
                        u64::try_from(alignment)
                            .ok()
                            .and_then(|alignment| {
                                next_device_pointer.checked_next_multiple_of(alignment)
                            })
                            .and_then(|device_pointer| {
                                u64::try_from(byte_count)
                                    .ok()
                                    .and_then(|device_byte_count| {
                                        device_pointer.checked_add(device_byte_count)
                                    })
                                    .map(|end_device_pointer| LaidOutRegion {
                                        region: CudaDeviceRegion {
                                            device_pointer,
                                            byte_count,
                                        },
                                        end_device_pointer,
                                    })
                            })
                    })
                    .ok_or(CudaMemoryLayoutError::ArenaByteCountOverflow)
            });

        match laid_out {
            Ok(LaidOutRegion {
                region,
                end_device_pointer,
            }) => {
                self.next_device_pointer = Ok(end_device_pointer);

                region
            }
            Err(error) => {
                self.next_device_pointer = Err(error);

                CudaDeviceRegion {
                    device_pointer: 0,
                    byte_count: 0,
                }
            }
        }
    }

    pub fn reject(&mut self, error: CudaMemoryLayoutError) {
        self.next_device_pointer = self.next_device_pointer.clone().and(Err(error));
    }

    pub fn unplaced_array(
        &mut self,
        unit_element_counts: &[u32],
        element_byte_count: usize,
    ) -> UnplacedArenaArray {
        UnplacedArenaArray {
            unit_byte_count: checked_region_byte_count(unit_element_counts, element_byte_count)
                .unwrap_or_else(|| {
                    self.reject(CudaMemoryLayoutError::ArenaByteCountOverflow);

                    0
                }),
            element_byte_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

    use super::ArenaCursor;
    use crate::cuda_memory_layout_error::CudaMemoryLayoutError;

    #[test]
    fn regions_start_at_the_next_aligned_device_pointer() {
        let mut cursor = ArenaCursor::starting_at(3);

        assert_eq!(
            [
                cursor.region_of_elements(&[2, 3], 4, 256),
                cursor.region_of_elements(&[1], 2, 2),
            ],
            [
                CudaDeviceRegion {
                    device_pointer: 256,
                    byte_count: 24
                },
                CudaDeviceRegion {
                    device_pointer: 280,
                    byte_count: 2
                },
            ]
        );
    }

    #[test]
    fn region_whose_size_overflows_fails_the_layout() {
        let mut cursor = ArenaCursor::starting_at(0);

        cursor.region_of_elements(&[u32::MAX, u32::MAX, u32::MAX], 8, 1);

        assert_eq!(
            cursor.end_device_pointer(),
            Err(CudaMemoryLayoutError::ArenaByteCountOverflow)
        );
    }

    #[test]
    fn absent_value_fails_the_layout_with_the_given_failure() {
        let mut cursor = ArenaCursor::starting_at(0);

        cursor.checked_nonzero(None, CudaMemoryLayoutError::RotaryEmbeddingWithoutPairs);

        assert_eq!(
            cursor.end_device_pointer(),
            Err(CudaMemoryLayoutError::RotaryEmbeddingWithoutPairs)
        );
    }

    #[test]
    fn width_that_overflows_fails_the_layout() {
        let mut cursor = ArenaCursor::starting_at(0);

        cursor.checked_width(None);

        assert_eq!(
            cursor.end_device_pointer(),
            Err(CudaMemoryLayoutError::WidthOverflow)
        );
    }

    #[test]
    fn unplaced_array_whose_unit_size_overflows_fails_the_layout() {
        let mut cursor = ArenaCursor::starting_at(0);

        cursor.unplaced_array(&[u32::MAX, u32::MAX, u32::MAX], 8);

        assert_eq!(
            cursor.end_device_pointer(),
            Err(CudaMemoryLayoutError::ArenaByteCountOverflow)
        );
    }

    #[test]
    fn byte_count_that_overflows_fails_the_layout() {
        let mut cursor = ArenaCursor::starting_at(0);

        cursor.checked_byte_count(None);

        assert_eq!(
            cursor.end_device_pointer(),
            Err(CudaMemoryLayoutError::ArenaByteCountOverflow)
        );
    }

    #[test]
    fn rejection_keeps_the_first_failure() {
        let mut cursor = ArenaCursor::starting_at(0);

        cursor.reject(CudaMemoryLayoutError::WidthOverflow);
        cursor.region_of_elements(&[u32::MAX, u32::MAX, u32::MAX], 8, 1);

        assert_eq!(
            cursor.end_device_pointer(),
            Err(CudaMemoryLayoutError::WidthOverflow)
        );
    }
}
