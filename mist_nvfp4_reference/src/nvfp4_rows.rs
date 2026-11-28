use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_synthetic_safetensors_shard::split_mix64::SplitMix64;

use crate::constants::E2M1_MAGNITUDES;
use crate::constants::E2M1_SIGN_BIT;
use crate::constants::ELEMENTS_PER_BLOCK;
use crate::constants::ELEMENTS_PER_PACKED_BYTE;
use crate::constants::FIRST_SEEDED_BLOCK_SCALE_CODE;
use crate::constants::LOW_NIBBLE_MASK;
use crate::constants::NIBBLE_BITS;
use crate::constants::SEEDED_BLOCK_SCALE_CODE_COUNT;

#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4Rows {
    pub packed_rows: Vec<u8>,
    pub block_scale_rows: Vec<u8>,
    pub global_scale: f32,
    pub input_column_count: usize,
}

impl Nvfp4Rows {
    #[must_use]
    pub fn seeded(
        seed: u64,
        output_row_count: usize,
        input_column_count: usize,
        global_scale: f32,
    ) -> Self {
        let mut generator = SplitMix64::new(seed);
        let packed_rows = (0..output_row_count.saturating_mul(input_column_count)
            / ELEMENTS_PER_PACKED_BYTE)
            .map(|_| generator.next_u64().to_le_bytes()[0])
            .collect();
        let block_scale_rows = (0..output_row_count.saturating_mul(input_column_count)
            / ELEMENTS_PER_BLOCK)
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
            input_column_count,
        }
    }

    #[must_use]
    pub fn decompressed_values(&self) -> Option<Vec<f32>> {
        F8E4m3Dtype
            .decode_to_f32(&self.block_scale_rows)
            .and_then(|block_scales| {
                self.packed_rows
                    .iter()
                    .flat_map(|&byte| [byte & LOW_NIBBLE_MASK, byte >> NIBBLE_BITS])
                    .zip(block_scales.iter().flat_map(|&block_scale| {
                        [block_scale / self.global_scale; ELEMENTS_PER_BLOCK]
                    }))
                    .map(|(nibble, block_multiplier)| {
                        Self::e2m1_value(nibble).map(|value| value * block_multiplier)
                    })
                    .collect::<Option<Vec<f32>>>()
            })
            .and_then(|products| Bf16Dtype.decode_to_f32(&Bf16Dtype.encode_from_f32(&products)))
    }

    fn e2m1_value(nibble: u8) -> Option<f32> {
        E2M1_MAGNITUDES
            .get(usize::from(nibble & !E2M1_SIGN_BIT))
            .map(|&magnitude| {
                if nibble & E2M1_SIGN_BIT == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
    }
}
