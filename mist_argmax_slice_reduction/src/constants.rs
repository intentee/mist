use std::num::NonZeroU32;

/// The 32-bit words of one slice's record: the five fields of the `RowRanking` that `mist_cuda_logit_argmax_kernels/kernels/highest_vocabulary_logit_rows.cu` writes per slice (`highest_logit_word_count`).
pub const HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT: usize = 5;

/// The slices one row's highest-logit search is split into, one block each: 64 measured fastest against 16, 32 and 128 slices, 88 to 3.25 µs per row (commit `c6337a4`; TODO.md, "splits the highest vocabulary logit scan into 64 block slices").
pub const HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT: NonZeroU32 = NonZeroU32::MIN.saturating_add(63);

pub const HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT_USIZE: usize =
    HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT.get() as usize;
