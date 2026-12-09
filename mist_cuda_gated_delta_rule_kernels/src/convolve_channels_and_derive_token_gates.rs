use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::constants::CONVOLUTION_CHANNEL_BLOCK_THREADS;
use crate::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use crate::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use crate::segment_chunks::SegmentChunks;

const fn convolution_channel_blocks_fixed_launch_shape(
    channel_count: NonZeroU32,
) -> FixedLaunchShape {
    let channel_threads = if channel_count.get() < CONVOLUTION_CHANNEL_BLOCK_THREADS {
        channel_count.get()
    } else {
        CONVOLUTION_CHANNEL_BLOCK_THREADS
    };
    let threads_per_block = if channel_threads < THREADS_PER_WARP {
        THREADS_PER_WARP
    } else {
        channel_threads
    };

    FixedLaunchShape {
        block_count_y: channel_count.get().div_ceil(threads_per_block),
        threads_per_block,
        row_tiling: RowTiling::Unavailable,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConvolveChannelsAndDeriveTokenGates<TCount = NonZeroU32> {
    pub convolution: CausalConvolveChannels<TCount>,
    pub token_gates: DeriveDeltaRuleTokenGates<TCount>,
}

impl<TCount: CountExpression> ConvolveChannelsAndDeriveTokenGates<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> ConvolveChannelsAndDeriveTokenGates {
        let Self {
            convolution,
            token_gates,
        } = self;

        ConvolveChannelsAndDeriveTokenGates {
            convolution: convolution.resolve(counts),
            token_gates: token_gates.resolve(counts),
        }
    }
}

impl ConvolveChannelsAndDeriveTokenGates {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        convolution_channel_blocks_fixed_launch_shape(self.convolution.states.channel_count)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<GatedDeltaRuleKernel> {
        fixed_shape.planned_launch(
            GatedDeltaRuleKernel::ConvolveChannelsAndDeriveTokenGates,
            self.saturating_block_count_x(fixed_shape),
        )
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        self.convolution
            .validate(fixed_shape)
            .and_then(|()| self.token_gates.validate())
    }

    const fn saturating_block_count_x(
        &self,
        FixedLaunchShape {
            block_count_y,
            threads_per_block,
            ..
        }: FixedLaunchShape,
    ) -> c_uint {
        let CausalConvolveChannels {
            token_chunks: SegmentChunks { chunk_count, .. },
            ..
        } = self.convolution;

        chunk_count.get().saturating_add(
            self.token_gates
                .saturating_token_gate_count()
                .div_ceil(threads_per_block)
                .div_ceil(block_count_y),
        )
    }
}

impl<TCount> WithoutBuffers for ConvolveChannelsAndDeriveTokenGates<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            convolution: self.convolution.without_buffers(),
            token_gates: self.token_gates.without_buffers(),
        }
    }
}
