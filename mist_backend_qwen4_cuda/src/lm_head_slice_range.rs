use std::num::NonZeroU32;

const MAX_LM_HEAD_SLICE_BYTES: usize = 12_416 * 2_048 * size_of::<u16>();
const LM_HEAD_SLICE_ROW_ALIGNMENT: u32 = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LmHeadSliceRange {
    pub vocabulary_offset: u32,
    pub vocabulary_count: NonZeroU32,
}

impl LmHeadSliceRange {
    #[must_use]
    pub fn split_vocabulary(vocabulary_size: NonZeroU32, hidden_size: NonZeroU32) -> Vec<Self> {
        let vocab = vocabulary_size.get();
        let row_bytes = (hidden_size.get() as usize).saturating_mul(size_of::<u16>());
        let max_rows_raw = MAX_LM_HEAD_SLICE_BYTES
            .checked_div(row_bytes)
            .and_then(|rows| u32::try_from(rows).ok())
            .unwrap_or(1)
            .max(1);
        let max_rows = if vocab <= max_rows_raw {
            vocab
        } else if max_rows_raw >= LM_HEAD_SLICE_ROW_ALIGNMENT {
            max_rows_raw
                .saturating_div(LM_HEAD_SLICE_ROW_ALIGNMENT)
                .saturating_mul(LM_HEAD_SLICE_ROW_ALIGNMENT)
        } else {
            max_rows_raw
        };

        let mut slices = Vec::new();
        let mut offset = 0_u32;
        while offset < vocab {
            let count = vocab.saturating_sub(offset).min(max_rows);
            slices.push(Self {
                vocabulary_offset: offset,
                vocabulary_count: NonZeroU32::MIN.saturating_add(count.saturating_sub(1)),
            });
            offset = offset.saturating_add(count);
        }
        slices
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use crate::lm_head_slice_range::LmHeadSliceRange;

    #[test]
    fn splits_qwen4_vocabulary_into_twenty_tma_aligned_slices() {
        let slices = LmHeadSliceRange::split_vocabulary(
            NonZeroU32::MIN.saturating_add(248_319),
            NonZeroU32::MIN.saturating_add(2_047),
        );
        assert_eq!(slices.len(), 20);
        for (idx, slice) in slices.iter().enumerate() {
            assert_eq!(slice.vocabulary_count.get(), 12_416);
            assert_eq!(
                slice.vocabulary_offset,
                u32::try_from(idx).unwrap().saturating_mul(12_416)
            );
        }

        let tiny = LmHeadSliceRange::split_vocabulary(
            NonZeroU32::MIN.saturating_add(63),
            NonZeroU32::MIN.saturating_add(63),
        );
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny.first().unwrap().vocabulary_count.get(), 64);

        let wide = LmHeadSliceRange::split_vocabulary(
            NonZeroU32::MIN.saturating_add(127),
            NonZeroU32::MIN.saturating_add(500_000),
        );
        assert!(wide.len() > 1);
    }
}
