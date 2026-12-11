use mist_decoder_layout_fixtures::tiny_fp8_decoder::tiny_fp8_decoder;
use mist_decoder_layout_fixtures::tiny_full_attention_decoder::tiny_full_attention_decoder;
use mist_decoder_layout_fixtures::tiny_moe_nvfp4_decoder::tiny_moe_nvfp4_decoder;

#[test]
fn decoder_layouts_enumerate_all_projections() {
    let full = tiny_full_attention_decoder()
        .decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;
    let hybrid_swiglu = tiny_fp8_decoder()
        .decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;
    let hybrid_moe = tiny_moe_nvfp4_decoder()
        .decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;

    assert_eq!(
        [
            full.projections().len(),
            hybrid_swiglu.projections().len(),
            hybrid_moe.projections().len(),
        ],
        [14, 31, 31]
    );
}
