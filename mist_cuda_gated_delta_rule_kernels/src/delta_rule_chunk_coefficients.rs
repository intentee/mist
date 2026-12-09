use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::DELTA_RULE_CHUNK_TOKENS;
use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleChunkCoefficients {
    pub residual_weights: CudaDeviceRegion,
    pub query_coefficients: CudaDeviceRegion,
    pub decays_to_chunk_end: CudaDeviceRegion,
    pub decays_since_chunk_start: CudaDeviceRegion,
}

impl DeltaRuleChunkCoefficients {
    #[must_use]
    pub const fn tokens_per_chunk() -> NonZeroU32 {
        DELTA_RULE_CHUNK_TOKENS
    }

    pub(crate) fn buffer_requirements(
        &self,
        token_count: NonZeroU32,
        value_head_count: NonZeroU32,
        [
            residual_weights_argument,
            query_scores_argument,
            decays_to_chunk_end_argument,
            decays_since_chunk_start_argument,
        ]: [GatedDeltaRuleBufferArgument; 4],
    ) -> [BufferArgumentRequiredBytes<GatedDeltaRuleBufferArgument>; 4] {
        let &Self {
            residual_weights,
            query_coefficients,
            decays_to_chunk_end,
            decays_since_chunk_start,
        } = self;
        let row_score_byte_count = checked_region_byte_count(
            &[
                token_count.get(),
                value_head_count.get(),
                DELTA_RULE_CHUNK_TOKENS.get(),
            ],
            size_of::<f32>(),
        );

        [
            BufferArgumentRequiredBytes {
                argument: residual_weights_argument,
                allocation: residual_weights,
                required_byte_count: row_score_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: query_scores_argument,
                allocation: query_coefficients,
                required_byte_count: row_score_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: decays_to_chunk_end_argument,
                allocation: decays_to_chunk_end,
                required_byte_count: row_score_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: decays_since_chunk_start_argument,
                allocation: decays_since_chunk_start,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), value_head_count.get()],
                    size_of::<f32>(),
                ),
            },
        ]
    }
}

impl WithoutBuffers for DeltaRuleChunkCoefficients {
    fn without_buffers(self) -> Self {
        Self {
            residual_weights: self.residual_weights.without_buffers(),
            query_coefficients: self.query_coefficients.without_buffers(),
            decays_to_chunk_end: self.decays_to_chunk_end.without_buffers(),
            decays_since_chunk_start: self.decays_since_chunk_start.without_buffers(),
        }
    }
}
