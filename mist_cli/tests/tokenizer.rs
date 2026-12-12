use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::IM_END_TOKEN_ID;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[model_trial(fixture = Checkpoint)]
fn end_of_generation_tokens_are_the_published_end_tokens(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let end_of_generation_token_ids = tokenizer.token_id("<|im_end|>").and_then(|im_end_id| {
        tokenizer
            .token_id("<|endoftext|>")
            .map(|eos_id| EndOfGenerationTokenIds::new(im_end_id, [eos_id]))
    });

    assert!(
        matches!(
            &end_of_generation_token_ids,
            Ok(token_ids) if *token_ids == EndOfGenerationTokenIds::new(IM_END_TOKEN_ID, [END_OF_TEXT_TOKEN_ID])
        ),
        "{end_of_generation_token_ids:?}"
    );
}

#[model_trial(fixture = Checkpoint)]
fn id_outside_the_vocabulary_is_rejected(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert!(matches!(
        tokenizer.decode(&[248_045, u32::MAX]),
        Err(TokenizerError::TokenIdNotInVocabulary { id: u32::MAX })
    ));
}

#[model_trial(fixture = Checkpoint)]
fn non_special_added_token_text_encodes_as_plain_bytes(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let text = "before <think> after";
    let encoded = tokenizer.encode(text);

    assert!(
        matches!(&encoded, Ok(token_ids) if !token_ids.contains(&248_068) && matches!(tokenizer.decode(token_ids), Ok(decoded) if decoded == text)),
        "{encoded:?}"
    );
}

#[model_trial(fixture = Checkpoint)]
fn special_token_decodes_to_its_text(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let decoded = tokenizer.decode(&[248_045]);

    assert!(
        matches!(&decoded, Ok(text) if text == "<|im_start|>"),
        "{decoded:?}"
    );
}

#[model_trial(fixture = Checkpoint)]
fn special_token_resolves_to_its_single_id(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert!(matches!(tokenizer.token_id("<|im_start|>"), Ok(248_045)));
}

#[model_trial(fixture = Checkpoint)]
fn special_token_text_encodes_as_plain_bytes(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let text = "before <|im_start|> after";
    let encoded = tokenizer.encode(text);

    assert!(
        matches!(&encoded, Ok(token_ids) if !token_ids.contains(&248_045) && matches!(tokenizer.decode(token_ids), Ok(decoded) if decoded == text)),
        "{encoded:?}"
    );
}

#[model_trial(fixture = Checkpoint)]
fn text_that_is_not_one_token_has_no_id(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert!(matches!(
        tokenizer.token_id("<|not a token|>"),
        Err(TokenizerError::TokenStringNotInVocabulary { .. })
    ));
}
