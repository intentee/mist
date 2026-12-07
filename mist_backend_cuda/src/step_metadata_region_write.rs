use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

pub struct StepMetadataRegionWrite<'values> {
    pub region_byte_offset_in_span: usize,
    pub region_byte_count: usize,
    pub values: &'values [u32],
}

impl<'values> StepMetadataRegionWrite<'values> {
    pub const fn for_region(
        &CudaDeviceRegion { byte_count, .. }: &CudaDeviceRegion,
        region_byte_offset_in_span: usize,
        values: &'values [u32],
    ) -> Self {
        Self {
            region_byte_offset_in_span,
            region_byte_count: byte_count,
            values,
        }
    }
}
