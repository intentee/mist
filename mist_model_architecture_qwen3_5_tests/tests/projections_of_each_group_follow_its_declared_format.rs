use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;

#[test]
fn projections_of_each_group_follow_its_declared_format() {
    assert_eq!(
        tiny_nvfp4_qwen3_5_architecture()
            .checked_decoder_layout_and_tensor_schemas()
            .unwrap()
            .decoder_layout
            .projections()
            .iter()
            .map(|ProjectionLayout { weights, .. }| weights.checkpoint_name().to_owned())
            .collect::<Vec<String>>(),
        (0..4)
            .flat_map(|layer_index| {
                if layer_index == 3 {
                    [
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.o_proj",
                    ]
                    .to_vec()
                } else {
                    [
                        "linear_attn.in_proj_qkv.weight",
                        "linear_attn.in_proj_z.weight",
                        "linear_attn.in_proj_b.weight",
                        "linear_attn.in_proj_a.weight",
                        "linear_attn.out_proj.weight",
                    ]
                    .to_vec()
                }
                .into_iter()
                .chain(["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"])
                .map(move |name| format!("layers.{layer_index}.{name}"))
            })
            .collect::<Vec<String>>()
    );
}
