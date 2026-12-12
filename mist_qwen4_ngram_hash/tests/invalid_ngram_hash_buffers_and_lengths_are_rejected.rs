use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_OFFSETS;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_VOCAB_SIZES;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_TOKEN_MULTIPLIERS;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_TOTAL_ROWS;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_error::Qwen4NgramHashError;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;

#[test]
fn invalid_ngram_hash_buffers_and_lengths_are_rejected() {
    assert!(matches!(
        Qwen4NgramHashParameters::from_checkpoint_buffers(
            &[1, 2],
            &PLE_NGRAM_HEAD_OFFSETS,
            &PLE_NGRAM_HEAD_VOCAB_SIZES,
            END_OF_TEXT_TOKEN_ID,
            PLE_NGRAM_TOTAL_ROWS,
        ),
        Err(Qwen4NgramHashError::BufferLengthMismatch {
            name: "layer_multipliers",
            expected: 3,
            actual: 2,
        })
    ));

    assert!(matches!(
        Qwen4NgramHashParameters::from_checkpoint_buffers(
            &PLE_NGRAM_TOKEN_MULTIPLIERS,
            &[0],
            &PLE_NGRAM_HEAD_VOCAB_SIZES,
            END_OF_TEXT_TOKEN_ID,
            PLE_NGRAM_TOTAL_ROWS,
        ),
        Err(Qwen4NgramHashError::BufferLengthMismatch {
            name: "ngram_heads_offsets",
            expected: 16,
            actual: 1,
        })
    ));

    assert!(matches!(
        Qwen4NgramHashParameters::from_checkpoint_buffers(
            &PLE_NGRAM_TOKEN_MULTIPLIERS,
            &PLE_NGRAM_HEAD_OFFSETS,
            &[1],
            END_OF_TEXT_TOKEN_ID,
            PLE_NGRAM_TOTAL_ROWS,
        ),
        Err(Qwen4NgramHashError::BufferLengthMismatch {
            name: "ngram_heads_vocab_sizes",
            expected: 16,
            actual: 1,
        })
    ));

    assert!(matches!(
        Qwen4NgramHashParameters::from_checkpoint_buffers(
            &[1, 0, 3],
            &PLE_NGRAM_HEAD_OFFSETS,
            &PLE_NGRAM_HEAD_VOCAB_SIZES,
            END_OF_TEXT_TOKEN_ID,
            PLE_NGRAM_TOTAL_ROWS,
        ),
        Err(Qwen4NgramHashError::NonPositiveMultiplier {
            multiplier_index: 1,
            multiplier: 0,
        })
    ));
}

#[test]
fn invalid_ngram_head_ranges_canonical_mismatch_and_output_length_are_rejected() {
    let mut bad_vocab = PLE_NGRAM_HEAD_VOCAB_SIZES;
    bad_vocab[2] = 0;
    assert!(matches!(
        Qwen4NgramHashParameters::from_checkpoint_buffers(
            &PLE_NGRAM_TOKEN_MULTIPLIERS,
            &PLE_NGRAM_HEAD_OFFSETS,
            &bad_vocab,
            END_OF_TEXT_TOKEN_ID,
            PLE_NGRAM_TOTAL_ROWS,
        ),
        Err(Qwen4NgramHashError::NonPositiveHeadVocabSize {
            head_index: 2,
            vocab_size: 0,
        })
    ));

    let mut bad_offsets = PLE_NGRAM_HEAD_OFFSETS;
    bad_offsets[1] = 999;
    assert!(matches!(
        Qwen4NgramHashParameters::from_checkpoint_buffers(
            &PLE_NGRAM_TOKEN_MULTIPLIERS,
            &bad_offsets,
            &PLE_NGRAM_HEAD_VOCAB_SIZES,
            END_OF_TEXT_TOKEN_ID,
            PLE_NGRAM_TOTAL_ROWS,
        ),
        Err(Qwen4NgramHashError::HeadOffsetMismatch {
            head_index: 1,
            actual: 999,
            ..
        })
    ));

    assert!(matches!(
        Qwen4NgramHashParameters::from_checkpoint_buffers(
            &PLE_NGRAM_TOKEN_MULTIPLIERS,
            &PLE_NGRAM_HEAD_OFFSETS,
            &PLE_NGRAM_HEAD_VOCAB_SIZES,
            END_OF_TEXT_TOKEN_ID,
            100,
        ),
        Err(Qwen4NgramHashError::TableTooSmallForHeads {
            total_row_count: 100,
            ..
        })
    ));

    let non_canonical = Qwen4NgramHashParameters::from_checkpoint_buffers(
        &[3, 5, 7],
        &PLE_NGRAM_HEAD_OFFSETS,
        &PLE_NGRAM_HEAD_VOCAB_SIZES,
        END_OF_TEXT_TOKEN_ID,
        PLE_NGRAM_TOTAL_ROWS,
    )
    .unwrap();
    assert!(matches!(
        non_canonical.verify_matches_canonical(),
        Err(Qwen4NgramHashError::CanonicalParametersMismatch)
    ));

    let mut short_output = [[0_u64; PLE_NGRAM_HEAD_COUNT]; 1];
    assert!(matches!(
        non_canonical.hash_sequence_tokens([0, 0], &[1, 2], &mut short_output),
        Err(Qwen4NgramHashError::OutputLengthMismatch {
            token_count: 2,
            output_len: 1,
        })
    ));
}
