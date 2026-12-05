use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[test]
fn nvfp4_projection_consumes_its_packed_weights_block_scales_and_global_scales() {
    let schema = tiny_nvfp4_qwen3_5_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .tensor_schemas
        .consumed;

    assert_eq!(
        [
            "layers.3.self_attn.q_proj.weight_packed",
            "layers.3.self_attn.q_proj.weight_scale",
            "layers.3.self_attn.q_proj.weight_global_scale",
            "layers.3.self_attn.q_proj.input_global_scale",
        ]
        .map(|expected_name| {
            schema
                .entries
                .iter()
                .find(|TensorSchemaEntry { name, .. }| name == expected_name)
                .map(|TensorSchemaEntry { shape, dtype, .. }| {
                    format!("{shape:?} {}", dtype.safetensors_dtype().tag())
                })
        }),
        [
            Some("[128, 32] U8".to_owned()),
            Some("[128, 4] F8_E4M3".to_owned()),
            Some("[1] F32".to_owned()),
            Some("[1] F32".to_owned()),
        ]
    );
}
