use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_step_plan_error::CudaStepPlanError;
use crate::step_metadata_region::StepMetadataRegion;

pub struct StepMetadataRegionEncoding<'values> {
    pub region: StepMetadataRegion,
    pub device_region: &'values CudaDeviceRegion,
    pub byte_offset_in_span: usize,
    pub values: &'values [u32],
}

impl StepMetadataRegionEncoding<'_> {
    pub fn encoded_end_in_span(
        self,
        step_metadata_bytes: &mut [u8],
    ) -> Result<usize, CudaStepPlanError> {
        let Self {
            region,
            device_region:
                &CudaDeviceRegion {
                    byte_count: region_byte_count,
                    ..
                },
            byte_offset_in_span,
            values,
        } = self;
        let value_byte_count = values.len().saturating_mul(size_of::<u32>());
        let encoded_end_in_span = byte_offset_in_span.saturating_add(value_byte_count);
        let span_byte_count = step_metadata_bytes.len();

        (value_byte_count <= region_byte_count)
            .then_some(byte_offset_in_span)
            .ok_or(CudaStepPlanError::StepMetadataPastItsRegion {
                region,
                value_byte_count,
                region_byte_count,
            })
            .and_then(|byte_offset_in_span| {
                step_metadata_bytes
                    .get_mut(byte_offset_in_span..encoded_end_in_span)
                    .ok_or(CudaStepPlanError::StepMetadataRegionPastItsSpan {
                        region,
                        byte_offset_in_span,
                        value_byte_count,
                        span_byte_count,
                    })
            })
            .map(|region_bytes| {
                region_bytes
                    .as_chunks_mut::<{ size_of::<u32>() }>()
                    .0
                    .iter_mut()
                    .zip(values)
                    .for_each(|(value_bytes, value)| {
                        *value_bytes = value.to_le_bytes();
                    });

                encoded_end_in_span
            })
    }
}
