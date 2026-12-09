use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_error::DecoderLayoutError;

#[test]
fn nvfp4_projection_whose_input_is_not_whole_blocks_is_rejected() {
    let derivation = Qwen3_5Architecture {
        hidden_size: 40,
        ..tiny_nvfp4_qwen3_5_architecture()
    }
    .decoder_layout_and_tensor_schemas();

    assert!(
        matches!(
            &derivation,
        Err(Qwen3_5ArchitectureError::DecoderLayoutInvalid(
            DecoderLayoutError::Nvfp4ProjectionInputNotWholeBlocks {
                module_name,
                columns,
                block_element_count,
            }
        )) if module_name == "layers.0.mlp.gate_proj"
            && [columns.get(), block_element_count.get()] == [40, 16]
        ),
        "{derivation:?}"
    );
}
