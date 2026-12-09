use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant::end_of_generation_token_texts::EndOfGenerationTokenTexts;
use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;

fn end_of_generation_token_ids(
    variant: &dyn GenerationModelVariant,
    tokenizer: &ModelTokenizer,
) -> Result<EndOfGenerationTokenIds, TokenizerError> {
    let EndOfGenerationTokenTexts {
        eos_token,
        further_tokens,
    } = variant.end_of_generation_token_texts();

    tokenizer.token_id(eos_token).and_then(|eos_token_id| {
        further_tokens
            .iter()
            .map(|token| tokenizer.token_id(token))
            .collect::<Result<Vec<u32>, TokenizerError>>()
            .map(|further_token_ids| EndOfGenerationTokenIds::new(eos_token_id, further_token_ids))
    })
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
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
    let end_of_generation_token_ids =
        end_of_generation_token_ids(&Qwen3_5_0_8b::default(), tokenizer);

    assert!(
        matches!(&end_of_generation_token_ids, Ok(token_ids) if *token_ids == EndOfGenerationTokenIds::new(248_046, [248_044])),
        "{end_of_generation_token_ids:?}"
    );
}

#[model_trial(models = [Qwen3_6_35bA3b], fixture = Checkpoint)]
fn mixture_of_experts_end_of_generation_tokens_are_the_published_end_tokens(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let end_of_generation_token_ids =
        end_of_generation_token_ids(&Qwen3_6_35bA3b::default(), tokenizer);

    assert!(
        matches!(&end_of_generation_token_ids, Ok(token_ids) if *token_ids == EndOfGenerationTokenIds::new(248_046, [248_044])),
        "{end_of_generation_token_ids:?}"
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn qwen3_8_end_of_generation_tokens_are_the_published_end_tokens(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let end_of_generation_token_ids =
        end_of_generation_token_ids(&Qwen3_8_27b::default(), tokenizer);

    assert!(
        matches!(&end_of_generation_token_ids, Ok(token_ids) if *token_ids == EndOfGenerationTokenIds::new(248_046, [248_044])),
        "{end_of_generation_token_ids:?}"
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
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

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn non_special_added_token_text_is_rejected(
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
        tokenizer.encode("before <think> after"),
        Err(TokenizerError::AddedTokenInText {
            token_id: 248_068,
            ..
        })
    ));
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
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

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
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

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn special_token_text_is_rejected(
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
        tokenizer.encode("before <|im_start|> after"),
        Err(TokenizerError::AddedTokenInText {
            token_id: 248_045,
            ..
        })
    ));
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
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
