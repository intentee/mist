/// The KV cell pages the tiny backends' pool holds before its recurrent-state pages: a chosen small count above page 5, the highest KV cell page the tests assign (`sequence_logits_are_identical_alone_and_batched_with_another` and its FP8, NVFP4 and mixture-of-experts twins).
pub const TINY_KV_CELL_PAGE_COUNT: u32 = 8;

/// The sequence slots of the tiny backends: the fewest that hold slot 2, the highest slot the tests schedule (`sequence_logits_are_identical_alone_and_batched_with_another` and its FP8, NVFP4 and mixture-of-experts twins).
pub const TINY_SEQUENCE_SLOT_COUNT: u32 = 3;

/// The served context of the tiny backends: a chosen small context of two pages of `mist_cuda_step_plan`'s 64-token `TOKENS_PER_KV_PAGE`, a page limit the three-page table of `kv_page_table_longer_than_max_kv_pages_per_sequence_is_rejected` exceeds.
pub const TINY_MAX_CONTEXT_TOKENS: u64 = 128;

/// Two chosen calibration sequences of 5 and 3 tokens, which `TinyStatisticsOfTwoRuns::measured` runs as one calibration step; every id lies below the 32 `embedding_rows` of the tiny architectures, whose embedding `tiny_activation_rows` reads them from.
pub const TINY_CALIBRATION_TOKEN_IDS: &[&[u32]] = &[&[3, 7, 1, 9, 4], &[2, 5, 8]];
