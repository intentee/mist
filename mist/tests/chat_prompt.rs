use mist_chat_prompt::chat_marker::ChatMarker;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_prompt::ChatPrompt;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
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

    let mut memoizing_tokenizer = MemoizingTokenizer::new(tokenizer);
    let chat_marker_token_ids = ChatMarkerTokenIds::new(&mut memoizing_tokenizer);
    let pushed = prompt.encode(
        tokenizer,
        &chat_marker_token_ids,
        &FixedTextTokenIds::new(&[], &mut memoizing_tokenizer),
    );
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

    let mut memoizing_tokenizer = MemoizingTokenizer::new(tokenizer);
    let chat_marker_token_ids = ChatMarkerTokenIds::new(&mut memoizing_tokenizer);
    let encoded = prompt.encode(
        tokenizer,
        &chat_marker_token_ids,
        &FixedTextTokenIds::new(&[], &mut memoizing_tokenizer),
    );

    assert!(
        matches!(&encoded, Ok(token_ids) if *token_ids == [248_045]),
        "{encoded:?}"
    );
}
