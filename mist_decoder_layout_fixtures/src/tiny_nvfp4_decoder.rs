use std::num::NonZeroU32;

use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::synthetic_decoder_mlp::SyntheticDecoderMlp;
use crate::synthetic_decoder_spec::SyntheticDecoderSpec;
use crate::tiny_fp8_decoder::tiny_fp8_decoder;

#[must_use]
pub const fn tiny_nvfp4_decoder() -> SyntheticDecoderSpec {
    let nvfp4 = ProjectionFormat::Nvfp4(Nvfp4WeightGlobalScaleForm::F32OneElement);

    SyntheticDecoderSpec {
        attention_projection_format: nvfp4,
        linear_projection_format: ProjectionFormat::Unquantized,
        mlp: SyntheticDecoderMlp::Swiglu {
            intermediate_size: NonZeroU32::MIN.saturating_add(255),
            gate_and_up_format: nvfp4,
            down_format: nvfp4,
        },
        kv_cache_dtype: SafetensorsDtype::Bf16,
        ..tiny_fp8_decoder()
    }
}
