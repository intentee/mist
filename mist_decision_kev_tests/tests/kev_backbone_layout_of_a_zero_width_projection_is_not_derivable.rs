use std::num::NonZeroU32;

use mist_decision_kev::kev_backbone_layout_and_schemas::KevBackboneLayoutAndSchemas;
use mist_decision_kev::kev_error::KevError;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_lora_adapter_declaration::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_error::DecoderLayoutError;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[test]
fn kev_backbone_layout_of_a_zero_width_projection_is_not_derivable() {
    assert!(matches!(
        KevBackboneLayoutAndSchemas::new(
            &Qwen3_5Architecture {
                mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                    intermediate_size: 0,
                    formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Unquantized),
                }),
                ..tiny_qwen3_5_architecture()
            },
            &LoraAdapterLayout::new(NonZeroU32::MIN, 2.0, &F32Dtype),
        ),
        Err(KevError::BackboneLayoutAndSchemasNotDerivable(
            Qwen3_5ArchitectureError::DecoderLayoutInvalid(DecoderLayoutError::DimensionZero {
                dimension: DecoderLayoutDimension::IntermediateWidth
            })
        ))
    ));
}
