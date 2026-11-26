use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_tokenizer_tests::cached_qwen3_5_0_8b_tokenizer::cached_qwen3_5_0_8b_tokenizer;

#[test]
fn qwen3_5_0_8b_end_of_generation_tokens_are_the_published_end_tokens() {
    let tokenizer = cached_qwen3_5_0_8b_tokenizer().unwrap();

    assert_eq!(
        Qwen3_5_0_8b::default()
            .end_of_generation_token_texts()
            .iter()
            .map(|token| tokenizer.token_id(token).unwrap())
            .collect::<Vec<u32>>(),
        [248_046, 248_044]
    );
}
