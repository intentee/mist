use mist_model_trials::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_model_trials_macros::model_trial;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_token_byte_table::token_bytes::TokenBytes;

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn added_tokens_are_control_tokens_and_padding_is_unassigned(
    ProvisionedCheckpoint {
        tokenizer_document, ..
    }: &ProvisionedCheckpoint,
) {
    let token_bytes =
        TokenByteTable::new(tokenizer_document, 248_320).map(|TokenByteTable { entries }| {
            [248_045_usize, 248_068, 248_319].map(|token_id| entries.get(token_id).cloned())
        });

    assert!(
        matches!(
            &token_bytes,
            Ok(entries) if *entries == [
                Some(TokenBytes::Control {
                    bytes: b"<|im_start|>".to_vec()
                }),
                Some(TokenBytes::Control {
                    bytes: b"<think>".to_vec()
                }),
                Some(TokenBytes::Unassigned),
            ]
        ),
        "{token_bytes:?}"
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn byte_level_tokens_are_text_with_their_bytes(
    ProvisionedCheckpoint {
        tokenizer_document, ..
    }: &ProvisionedCheckpoint,
) {
    let newline_bytes = TokenByteTable::new(tokenizer_document, 248_320)
        .map(|TokenByteTable { entries }| entries.get(198).cloned());

    assert!(
        matches!(
            &newline_bytes,
            Ok(Some(TokenBytes::Text { bytes })) if *bytes == b"\n"
        ),
        "{newline_bytes:?}"
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn tokenizer_with_more_tokens_than_logits_is_rejected(
    ProvisionedCheckpoint {
        tokenizer_document, ..
    }: &ProvisionedCheckpoint,
) {
    assert!(matches!(
        TokenByteTable::new(tokenizer_document, 10),
        Err(TokenByteTableError::VocabularyExceedsLogitCount {
            logit_count: 10,
            ..
        })
    ));
}
