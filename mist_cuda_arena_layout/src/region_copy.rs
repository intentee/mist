use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_memory_layout_error::CudaMemoryLayoutError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RegionCopy {
    pub source: CudaDeviceRegion,
    pub destination: CudaDeviceRegion,
}

impl RegionCopy {
    /// # Errors
    ///
    /// Returns the [`CudaMemoryLayoutError`] of a fragment whose remainder after a copy cannot be carved from it.
    pub fn pairing(
        sources: &[CudaDeviceRegion],
        destinations: &[CudaDeviceRegion],
    ) -> Result<Vec<Self>, CudaMemoryLayoutError> {
        let non_empty = |&CudaDeviceRegion { byte_count, .. }: &CudaDeviceRegion| byte_count > 0;
        let mut pending_sources = sources.iter().copied().filter(non_empty);
        let mut pending_destinations = destinations.iter().copied().filter(non_empty);
        let mut source_remainder = pending_sources.next().map(Ok);
        let mut destination_remainder = pending_destinations.next().map(Ok);
        let mut copies = Vec::new();

        while let Some(Ok(source)) = source_remainder
            && let Some(Ok(destination)) = destination_remainder
        {
            let byte_count = source.byte_count.min(destination.byte_count);

            copies.push(Self {
                source: CudaDeviceRegion {
                    device_pointer: source.device_pointer,
                    byte_count,
                },
                destination: CudaDeviceRegion {
                    device_pointer: destination.device_pointer,
                    byte_count,
                },
            });
            source_remainder = Self::remainder_after(source, byte_count)
                .or_else(|| pending_sources.next().map(Ok));
            destination_remainder = Self::remainder_after(destination, byte_count)
                .or_else(|| pending_destinations.next().map(Ok));
        }

        source_remainder
            .transpose()
            .and_then(|_source_left_uncopied| destination_remainder.transpose())
            .map(|_destination_left_unfilled| copies)
    }

    fn remainder_after(
        region: CudaDeviceRegion,
        copied_byte_count: usize,
    ) -> Option<Result<CudaDeviceRegion, CudaMemoryLayoutError>> {
        region
            .byte_count
            .checked_sub(copied_byte_count)
            .filter(|&remaining_byte_count| remaining_byte_count > 0)
            .map(|remaining_byte_count| {
                region
                    .sub_region(copied_byte_count, remaining_byte_count)
                    .map_err(CudaMemoryLayoutError::RegionCopyRemainderNotCarved)
            })
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
    use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;

    use super::RegionCopy;
    use crate::cuda_memory_layout_error::CudaMemoryLayoutError;

    const fn region(device_pointer: u64, byte_count: usize) -> CudaDeviceRegion {
        CudaDeviceRegion {
            device_pointer,
            byte_count,
        }
    }

    #[test]
    fn fragments_are_copied_in_order_across_their_boundaries() {
        assert_eq!(
            RegionCopy::pairing(
                &[region(0, 3), region(10, 5)],
                &[region(100, 4), region(200, 4)]
            ),
            Ok(vec![
                RegionCopy {
                    source: region(0, 3),
                    destination: region(100, 3)
                },
                RegionCopy {
                    source: region(10, 1),
                    destination: region(103, 1)
                },
                RegionCopy {
                    source: region(11, 4),
                    destination: region(200, 4)
                },
            ])
        );
    }

    #[test]
    fn copying_stops_when_the_destinations_are_full() {
        assert_eq!(
            RegionCopy::pairing(&[region(0, 8)], &[region(100, 0), region(200, 5)]),
            Ok(vec![RegionCopy {
                source: region(0, 5),
                destination: region(200, 5)
            }])
        );
    }

    #[test]
    fn fragment_remainder_whose_address_exceeds_u64_is_rejected() {
        assert_eq!(
            RegionCopy::pairing(&[region(u64::MAX, 2)], &[region(0, 1), region(10, 1)]),
            Err(CudaMemoryLayoutError::RegionCopyRemainderNotCarved(
                CudaDeviceRegionError::SubRegionAddressExceedsU64 {
                    device_pointer: u64::MAX,
                    byte_offset: 1,
                }
            ))
        );
    }
}
