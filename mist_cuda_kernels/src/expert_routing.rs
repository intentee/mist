use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::constants::MIXTURE_OF_EXPERTS_LIMITS;
use crate::constants::PROJECTION_TILE;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::mixture_of_experts_limits::MixtureOfExpertsLimits;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertRouting {
    pub expert_count: NonZeroU32,
    pub experts_per_token: NonZeroU32,
}

impl ExpertRouting {
    #[must_use]
    pub const fn with_shared_expert(self) -> Self {
        Self {
            expert_count: self.expert_count.saturating_add(1),
            experts_per_token: self.experts_per_token.saturating_add(1),
        }
    }

    pub(crate) const fn max_tile_count(self, assignment_count: NonZeroU32) -> c_uint {
        let assignment_count = assignment_count.get();
        let occupied_expert_count = if self.expert_count.get() < assignment_count {
            self.expert_count.get()
        } else {
            assignment_count
        };

        assignment_count
            .saturating_add(
                PROJECTION_TILE
                    .nvfp4_expert_tile_rows
                    .saturating_sub(1)
                    .saturating_mul(occupied_expert_count),
            )
            .div_euclid(PROJECTION_TILE.nvfp4_expert_tile_rows)
    }

    pub(crate) const fn validate(self) -> Result<(), CudaKernelsError> {
        let MixtureOfExpertsLimits {
            max_expert_count,
            max_experts_per_token,
        } = MIXTURE_OF_EXPERTS_LIMITS;
        let Self {
            expert_count,
            experts_per_token,
        } = self;

        if expert_count.get() > max_expert_count
            || experts_per_token.get() > max_experts_per_token
            || experts_per_token.get() > expert_count.get()
        {
            Err(CudaKernelsError::ExpertRoutingPastKernelLimits {
                expert_count: expert_count.get(),
                experts_per_token: experts_per_token.get(),
                max_expert_count,
                max_experts_per_token,
            })
        } else {
            Ok(())
        }
    }
}
