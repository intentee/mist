use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[test]
fn nvfp4_projections_ignore_their_input_global_scales() {
    assert_eq!(
        tiny_nvfp4_qwen3_5_architecture()
            .checked_ignored_tensor_schema()
            .unwrap()
            .entries
            .iter()
            .map(|TensorSchemaEntry { name, .. }| name.clone())
            .collect::<Vec<String>>(),
        (0..4)
            .flat_map(|layer_index| {
                ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
                    .into_iter()
                    .chain(if layer_index == 3 {
                        vec![
                            "self_attn.q_proj",
                            "self_attn.k_proj",
                            "self_attn.v_proj",
                            "self_attn.o_proj",
                        ]
                    } else {
                        Vec::new()
                    })
                    .map(move |module| format!("layers.{layer_index}.{module}.input_global_scale"))
            })
            .collect::<Vec<String>>()
    );
}
