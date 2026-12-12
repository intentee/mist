use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_OFFSETS;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_VOCAB_SIZES;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_TOKEN_MULTIPLIERS;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_TOTAL_ROWS;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;

#[test]
fn chunked_hashing_matches_full_sequence_hashing_including_eos_resets() {
    let parameters = Qwen4NgramHashParameters::from_checkpoint_buffers(
        &PLE_NGRAM_TOKEN_MULTIPLIERS,
        &PLE_NGRAM_HEAD_OFFSETS,
        &PLE_NGRAM_HEAD_VOCAB_SIZES,
        END_OF_TEXT_TOKEN_ID,
        PLE_NGRAM_TOTAL_ROWS,
    )
    .unwrap();
    parameters.verify_matches_canonical().unwrap();

    let eos = END_OF_TEXT_TOKEN_ID;
    let tokens = [10_u32, 20, eos, 30, 40, eos, eos, 50];
    let mut full_rows = vec![[0_u64; PLE_NGRAM_HEAD_COUNT]; tokens.len()];
    let full_tail = parameters
        .hash_sequence_tokens([eos, eos], &tokens, &mut full_rows)
        .unwrap();

    let mut chunked_rows = vec![[0_u64; PLE_NGRAM_HEAD_COUNT]; tokens.len()];
    let mut context = [eos, eos];
    let mut cursor = 0_usize;
    for chunk_size in [1_usize, 2, 1, 3, 1] {
        let end = cursor + chunk_size;
        let token_chunk = tokens.get(cursor..end).unwrap();
        let output_chunk = chunked_rows.get_mut(cursor..end).unwrap();
        context = parameters
            .hash_sequence_tokens(context, token_chunk, output_chunk)
            .unwrap();
        cursor = end;
    }

    assert_eq!(chunked_rows, full_rows);
    assert_eq!(context, full_tail);
    assert_eq!(full_tail, [eos, 50]);

    let mut fresh_rows = [[0_u64; PLE_NGRAM_HEAD_COUNT]; 2];
    parameters
        .hash_sequence_tokens([eos, eos], &[30, 40], &mut fresh_rows)
        .unwrap();
    assert_eq!(full_rows.get(3), fresh_rows.first());
    assert_eq!(full_rows.get(4), fresh_rows.get(1));

    for row_set in &full_rows {
        for ((&row, &offset), &vocab_size) in row_set
            .iter()
            .zip(PLE_NGRAM_HEAD_OFFSETS.iter())
            .zip(PLE_NGRAM_HEAD_VOCAB_SIZES.iter())
        {
            let start = u64::try_from(offset).unwrap();
            let size = u64::try_from(vocab_size).unwrap();
            assert!(row >= start && row < start + size);
        }
    }
}
