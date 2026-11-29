use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_synthetic_safetensors_shard::split_mix64::SplitMix64;

use crate::constants::FIRST_SEEDED_BLOCK_SCALE_CODE;
use crate::constants::SEEDED_BLOCK_SCALE_CODE_COUNT;

#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4Rows {
    pub packed_rows: Vec<u8>,
    pub block_scale_rows: Vec<u8>,
    pub global_scale: f32,
}

impl Nvfp4Rows {
    #[must_use]
    pub fn seeded(
        seed: u64,
        output_row_count: u32,
        Nvfp4RowBytes {
            packed_byte_count,
            block_scale_byte_count,
        }: Nvfp4RowBytes,
        global_scale: f32,
    ) -> Self {
        let mut generator = SplitMix64::new(seed);
        let packed_rows = (0..u64::from(output_row_count)
            .saturating_mul(u64::from(packed_byte_count.get())))
            .map(|_| generator.next_u64().to_le_bytes()[0])
            .collect();
        let block_scale_rows = (0..u64::from(output_row_count)
            .saturating_mul(u64::from(block_scale_byte_count.get())))
            .map(|_| {
                let [offset, ..] =
                    (generator.next_u64() % SEEDED_BLOCK_SCALE_CODE_COUNT).to_le_bytes();

                FIRST_SEEDED_BLOCK_SCALE_CODE.saturating_add(offset)
            })
            .collect();

        Self {
            packed_rows,
            block_scale_rows,
            global_scale,
        }
    }
}
