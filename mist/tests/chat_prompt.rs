use mist_chat_prompt::chat_marker::ChatMarker;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_prompt::ChatPrompt;
use mist_model_trials::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_model_trials_macros::model_trial;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn adjacent_text_pushes_encode_as_one_text(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let mut prompt = ChatPrompt::default();

    prompt.push_text("\n");
    prompt.push_text("\n");

    let pushed = prompt.encode(tokenizer, &ChatMarkerTokenIds::new(tokenizer));
    let whole = tokenizer.encode("\n\n");

    assert!(
        matches!(&pushed, Ok(pushed_ids) if matches!(&whole, Ok(whole_ids) if whole_ids == pushed_ids)),
        "{pushed:?} {whole:?}"
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn marker_encodes_to_its_single_vocabulary_id(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let mut prompt = ChatPrompt::default();

    prompt.push_marker(ChatMarker::MessageStart);

    let encoded = prompt.encode(tokenizer, &ChatMarkerTokenIds::new(tokenizer));

    assert!(
        matches!(&encoded, Ok(token_ids) if *token_ids == [248_045]),
        "{encoded:?}"
    );
}
