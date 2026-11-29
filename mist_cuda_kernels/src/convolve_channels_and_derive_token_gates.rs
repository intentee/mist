use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::constants::THREADS_PER_WARP;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::slotted_sequences::SlottedSequences;

#[derive(Clone, Copy, Debug)]
pub struct ConvolveChannelsAndDeriveTokenGates<TCount = NonZeroU32> {
    pub convolution: CausalConvolveChannels<TCount>,
    pub token_gates: DeriveDeltaRuleTokenGates<TCount>,
}

impl<TCount: CountExpression> ConvolveChannelsAndDeriveTokenGates<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> ConvolveChannelsAndDeriveTokenGates {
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
    pub(crate) const fn saturating_block_count_x(
        &self,
        FixedLaunchShape { block_count_y, .. }: FixedLaunchShape,
    ) -> c_uint {
        let CausalConvolveChannels {
            sequences: SlottedSequences { sequence_count, .. },
            ..
        } = self.convolution;

        sequence_count
            .get()
            .saturating_mul(self.convolution.max_token_chunks_per_sequence())
            .saturating_add(
                self.token_gates
                    .saturating_token_gate_count()
                    .div_ceil(THREADS_PER_WARP)
                    .div_ceil(block_count_y),
            )
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        self.convolution
            .validate(fixed_shape)
            .and_then(|()| self.token_gates.validate())
    }
}
