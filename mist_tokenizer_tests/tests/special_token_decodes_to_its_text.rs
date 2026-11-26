use mist_tokenizer_tests::cached_qwen3_5_0_8b_tokenizer::cached_qwen3_5_0_8b_tokenizer;

#[test]
fn special_token_decodes_to_its_text() {
    assert_eq!(
        cached_qwen3_5_0_8b_tokenizer()
            .unwrap()
            .decode(&[248_045])
            .unwrap(),
        "<|im_start|>"
    );
}
