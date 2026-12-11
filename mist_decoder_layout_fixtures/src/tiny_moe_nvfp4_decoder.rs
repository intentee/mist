use std::num::NonZeroU32;

use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::synthetic_decoder_mlp::SyntheticDecoderMlp;
use crate::synthetic_decoder_spec::SyntheticDecoderSpec;
use crate::tiny_nvfp4_decoder::tiny_nvfp4_decoder;

#[must_use]
pub const fn tiny_moe_nvfp4_decoder() -> SyntheticDecoderSpec {
    SyntheticDecoderSpec {
        mlp: SyntheticDecoderMlp::MixtureOfExperts {
            expert_count: NonZeroU32::MIN.saturating_add(3),
            experts_per_token: NonZeroU32::MIN.saturating_add(1),
            expert_intermediate_size: NonZeroU32::MIN.saturating_add(127),
            shared_expert_intermediate_size: NonZeroU32::MIN.saturating_add(127),
            shared_expert_format: ProjectionFormat::Nvfp4(
                Nvfp4WeightGlobalScaleForm::F32OneElement,
            ),
        },
        ..tiny_nvfp4_decoder()
    }
}
