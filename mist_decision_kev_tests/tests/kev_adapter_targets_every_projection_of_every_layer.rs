use std::num::NonZeroU16;

use mist_decision_kev::kev_lora_layout::KevLoraLayout;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_lora_adapter::lora_target::LoraTarget;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn kev_adapter_targets_every_projection_of_every_layer() {
    let targets = KevLoraLayout {
        rank: NonZeroU16::MIN,
        alpha: 2.0,
        dtype: &F32Dtype,
    }
    .lora_adapter_layout(&tiny_qwen3_5_architecture())
    .unwrap()
    .targets;

    assert_eq!(
        targets
            .iter()
            .map(
                |LoraTarget {
                     adapter_module_name,
                     ..
                 }| adapter_module_name.as_str()
            )
            .collect::<Vec<&str>>()
            .get(..9)
            .unwrap(),
        [
            "base_model.model.layers.0.linear_attn.in_proj_qkv",
            "base_model.model.layers.0.linear_attn.in_proj_z",
            "base_model.model.layers.0.linear_attn.in_proj_a",
            "base_model.model.layers.0.linear_attn.in_proj_b",
            "base_model.model.layers.0.linear_attn.out_proj",
            "base_model.model.layers.0.mlp.gate_proj",
            "base_model.model.layers.0.mlp.up_proj",
            "base_model.model.layers.0.mlp.down_proj",
            "base_model.model.layers.1.linear_attn.in_proj_qkv",
        ]
    );
}
