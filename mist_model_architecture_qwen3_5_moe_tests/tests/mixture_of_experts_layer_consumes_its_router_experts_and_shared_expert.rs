use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[test]
fn mixture_of_experts_layer_consumes_its_router_experts_and_shared_expert() {
    let schema = tiny_qwen3_5_moe_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .tensor_schemas
        .consumed;

    assert_eq!(
        [
            "layers.0.mlp.gate.weight",
            "layers.0.mlp.experts.3.down_proj.weight_packed",
            "layers.0.mlp.experts.3.down_proj.weight_scale",
            "layers.0.mlp.shared_expert.up_proj.weight_packed",
            "layers.0.mlp.shared_expert_gate.weight",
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
            Some("[4, 128] BF16".to_owned()),
            Some("[128, 64] U8".to_owned()),
            Some("[128, 8] F8_E4M3".to_owned()),
            Some("[128, 64] U8".to_owned()),
            Some("[1, 128] BF16".to_owned()),
        ]
    );
}
