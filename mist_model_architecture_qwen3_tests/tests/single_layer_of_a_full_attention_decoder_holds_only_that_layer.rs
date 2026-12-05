use std::num::NonZeroU32;

use mist_decoder_layout::decoder_stack_layout::DecoderStackLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;

#[test]
fn single_layer_of_a_full_attention_decoder_holds_only_that_layer() {
    let decoder_layout = tiny_qwen3_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;
    let expected_layers = match &decoder_layout.layers {
        DecoderStackLayout::FullAttention(layers) => layers.get(1..2),
        DecoderStackLayout::Hybrid(_) => None,
    };
    let single_layer = decoder_layout
        .single_layer(1, NonZeroU32::new(9).unwrap())
        .unwrap();

    assert!(matches!(
        &single_layer.layers,
        DecoderStackLayout::FullAttention(single_layers)
            if Some(single_layers.as_slice()) == expected_layers
    ));
}
