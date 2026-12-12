use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::arena_slice_plan::ArenaSlicePlan;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

/// Carves planned sub-regions from one static device arena, latching the first region error.
pub struct ArenaCarver<'arena> {
    arena: &'arena CudaDeviceRegion,
    first_error: Option<Qwen4CudaBackendError>,
}

impl<'arena> ArenaCarver<'arena> {
    pub const fn new(arena: &'arena CudaDeviceRegion) -> Self {
        Self {
            arena,
            first_error: None,
        }
    }

    pub fn carve(&mut self, plan: ArenaSlicePlan) -> CudaDeviceRegion {
        match plan.carve(self.arena) {
            Ok(region) => region,
            Err(error) => {
                if self.first_error.is_none() {
                    self.first_error = Some(error);
                }
                *self.arena
            }
        }
    }

    pub fn finish(self) -> Result<(), Qwen4CudaBackendError> {
        self.first_error.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

    use crate::arena_carver::ArenaCarver;
    use crate::arena_slice_plan::ArenaSlicePlan;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

    #[test]
    fn arena_carver_latches_first_out_of_bounds_error() {
        let arena = CudaDeviceRegion {
            device_pointer: 4096,
            byte_count: 256,
        };
        let mut carver = ArenaCarver::new(&arena);
        let _: CudaDeviceRegion = carver.carve(ArenaSlicePlan {
            byte_offset: 128,
            byte_count: 512,
        });
        let _: CudaDeviceRegion = carver.carve(ArenaSlicePlan {
            byte_offset: 512,
            byte_count: 16,
        });
        assert!(matches!(
            carver.finish(),
            Err(Qwen4CudaBackendError::CudaDeviceRegion(_))
        ));
    }
}
