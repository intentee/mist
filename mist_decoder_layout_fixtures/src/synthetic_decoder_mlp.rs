use std::num::NonZeroU32;

use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SyntheticDecoderMlp {
    Swiglu {
        intermediate_size: NonZeroU32,
        gate_and_up_format: ProjectionFormat,
        down_format: ProjectionFormat,
    },
    MixtureOfExperts {
        expert_count: NonZeroU32,
        experts_per_token: NonZeroU32,
        expert_intermediate_size: NonZeroU32,
        shared_expert_intermediate_size: NonZeroU32,
        shared_expert_format: ProjectionFormat,
    },
}
