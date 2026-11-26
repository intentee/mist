use mist_tokenizer_tests::cached_qwen3_5_0_8b_tokenizer::cached_qwen3_5_0_8b_tokenizer;

#[test]
fn special_token_resolves_to_its_single_id() {
    assert_eq!(
        cached_qwen3_5_0_8b_tokenizer()
            .unwrap()
            .token_id("<|im_start|>")
            .unwrap(),
        248_045
    );
}
