use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;

#[test]
fn decoder_layout_lists_the_projections_of_every_layer_in_order() {
    let decoder_layout = tiny_qwen3_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;

    assert_eq!(
        decoder_layout
            .projections()
            .iter()
            .map(|projection| projection.weights.checkpoint_name().to_owned())
            .collect::<Vec<String>>(),
        (0..2)
            .flat_map(|layer_index| {
                [
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ]
                .map(|module| format!("layers.{layer_index}.{module}.weight"))
            })
            .collect::<Vec<String>>()
    );
}
