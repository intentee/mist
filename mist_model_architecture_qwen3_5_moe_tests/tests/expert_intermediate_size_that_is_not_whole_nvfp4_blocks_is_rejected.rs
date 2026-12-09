use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_model_architecture_qwen3_5::qwen3_5_mixture_of_experts::Qwen3_5MixtureOfExperts;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[test]
fn expert_intermediate_size_that_is_not_whole_nvfp4_blocks_is_rejected() {
    assert!(matches!(
        Qwen3_5Architecture {
            mlp: Qwen3_5Mlp::MixtureOfExperts(Qwen3_5MixtureOfExperts {
                expert_count: 4,
                experts_per_token: 2,
                expert_intermediate_size: 40,
                shared_expert_intermediate_size: 128,
                expert_nvfp4_weight_global_scale_form: Nvfp4WeightGlobalScaleForm::F32OneElement,
                shared_expert_format: ProjectionFormat::Nvfp4(
                    Nvfp4WeightGlobalScaleForm::F32OneElement,
                ),
            }),
            ..tiny_qwen3_5_moe_architecture()
        }
        .decoder_layout_and_tensor_schemas(),
        Err(Qwen3_5ArchitectureError::Nvfp4ExpertInputNotWholeBlocks {
            dimension: DecoderLayoutDimension::ExpertIntermediateWidth,
            columns,
            block_element_count,
        }) if [columns.get(), block_element_count.get()] == [40, 16]
    ));
}
