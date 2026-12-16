use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::constants::DFLOAT11_CODEBOOK_END_CODE_WORD_OFFSET;
use crate::constants::DFLOAT11_CODEBOOK_FIRST_CODE_WORD_OFFSET;
use crate::constants::DFLOAT11_CODEBOOK_ORDERED_SYMBOLS_WORD_OFFSET;
use crate::constants::DFLOAT11_CODEBOOK_SYMBOL_OFFSETS_WORD_OFFSET;
use crate::constants::DFLOAT11_CODEBOOK_WORD_COUNT;
use crate::constants::DFLOAT11_EXPONENT_SYMBOL_COUNT;
use crate::constants::DFLOAT11_MAX_CODE_LENGTH_BITS;
use crate::constants::DFLOAT11_PRIMARY_LUT_BITS;
use crate::constants::DFLOAT11_PRIMARY_LUT_ENTRIES;
use crate::constants::DFLOAT11_SECONDARY_LENGTH_COUNT;
use crate::decoded_dfloat11_symbol::DecodedDfloat11Symbol;
use crate::dfloat11_code::Dfloat11Code;
use crate::dfloat11_error::Dfloat11Error;

const KRAFT_UNIT_MAX: u64 = 1_u64 << DFLOAT11_MAX_CODE_LENGTH_BITS;
const UNUSED_FIRST_CODE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct SymbolCount {
    symbol: u8,
    count: u64,
}

#[derive(Clone, Copy)]
struct SymbolDepth {
    symbol: u8,
    depth: u8,
}

/// Canonical length-limited (`<= 16` bits) Huffman codebook over 8-bit BF16 exponents.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dfloat11Codebook {
    encode_codes: [u16; DFLOAT11_EXPONENT_SYMBOL_COUNT],
    encode_lengths: [u8; DFLOAT11_EXPONENT_SYMBOL_COUNT],
    gpu_words: [u32; DFLOAT11_CODEBOOK_WORD_COUNT],
}

impl Dfloat11Codebook {
    /// Builds a length-limited canonical Huffman codebook from per-exponent frequencies.
    ///
    /// # Errors
    ///
    /// Returns [`Dfloat11Error::EmptyInput`] when all symbol counts are zero.
    pub fn from_exponent_counts(
        counts: &[u64; DFLOAT11_EXPONENT_SYMBOL_COUNT],
    ) -> Result<Self, Dfloat11Error> {
        let active = Self::active_symbol_counts(counts);
        if active.is_empty() {
            return Err(Dfloat11Error::EmptyInput);
        }

        let lengths = Self::compute_bounded_code_lengths(&active);
        Ok(Self::from_code_lengths(&lengths))
    }

    pub(crate) fn from_non_empty_exponent_counts(
        counts: &[u64; DFLOAT11_EXPONENT_SYMBOL_COUNT],
    ) -> Self {
        let active = Self::active_symbol_counts(counts);
        let lengths = Self::compute_bounded_code_lengths(&active);
        Self::from_code_lengths(&lengths)
    }

    fn from_code_lengths(lengths: &[u8; DFLOAT11_EXPONENT_SYMBOL_COUNT]) -> Self {
        let mut ordered: Vec<(u8, u8)> = Vec::new();
        for (symbol, length) in (0_u8..=u8::MAX).zip(lengths.iter().copied()) {
            if length > 0 {
                ordered.push((length, symbol));
            }
        }
        ordered.sort_unstable();

        let mut encode_codes = [0_u16; DFLOAT11_EXPONENT_SYMBOL_COUNT];
        let mut encode_lengths = [0_u8; DFLOAT11_EXPONENT_SYMBOL_COUNT];
        let mut primary_lut = [0_u16; DFLOAT11_PRIMARY_LUT_ENTRIES];
        let mut first_code = [UNUSED_FIRST_CODE; DFLOAT11_SECONDARY_LENGTH_COUNT];
        let mut end_code = [0_u32; DFLOAT11_SECONDARY_LENGTH_COUNT];
        let mut symbol_offset = [0_u32; DFLOAT11_SECONDARY_LENGTH_COUNT];
        let mut ordered_symbols = [0_u8; DFLOAT11_EXPONENT_SYMBOL_COUNT];

        let mut canonical_code = 0_u32;
        let mut prev_length = 0_u8;

        for (ordered_index, &(length, symbol)) in ordered.iter().enumerate() {
            let shift = length.saturating_sub(prev_length);
            canonical_code = canonical_code.wrapping_shl(u32::from(shift));
            prev_length = length;

            encode_codes
                .get_mut(usize::from(symbol))
                .into_iter()
                .for_each(|code_slot| *code_slot = u16::try_from(canonical_code).unwrap_or(0));
            encode_lengths
                .get_mut(usize::from(symbol))
                .into_iter()
                .for_each(|len_slot| *len_slot = length);
            ordered_symbols
                .get_mut(ordered_index)
                .into_iter()
                .for_each(|sym_slot| *sym_slot = symbol);

            if length <= DFLOAT11_PRIMARY_LUT_BITS {
                let pad_bits = DFLOAT11_PRIMARY_LUT_BITS.saturating_sub(length);
                let fill_count = 1_usize << usize::from(pad_bits);
                let start_prefix = usize::try_from(canonical_code)
                    .unwrap_or(0)
                    .saturating_mul(fill_count);
                let packed_entry = (u16::from(symbol) << 8) | u16::from(length);
                primary_lut
                    .iter_mut()
                    .skip(start_prefix)
                    .take(fill_count)
                    .for_each(|lut_slot| *lut_slot = packed_entry);
            } else {
                let sec_idx = usize::from(length.saturating_sub(9));
                first_code
                    .get_mut(sec_idx)
                    .into_iter()
                    .for_each(|first_slot| {
                        if *first_slot == UNUSED_FIRST_CODE {
                            *first_slot = canonical_code;
                            symbol_offset
                                .get_mut(sec_idx)
                                .into_iter()
                                .for_each(|offset_slot| {
                                    *offset_slot = u32::try_from(ordered_index).unwrap_or(0);
                                });
                        }
                    });
                end_code.get_mut(sec_idx).into_iter().for_each(|end_slot| {
                    *end_slot = canonical_code.saturating_add(1);
                });
            }

            canonical_code = canonical_code.saturating_add(1);
        }

        let gpu_words = Self::pack_gpu_words(
            &primary_lut,
            &first_code,
            &end_code,
            &symbol_offset,
            &ordered_symbols,
        );

        Self {
            encode_codes,
            encode_lengths,
            gpu_words,
        }
    }

    /// Decodes one 8-bit exponent symbol from the MSB-aligned 16-bit prefix `prefix_bits`.
    #[must_use]
    pub fn decode_msb_prefix(&self, prefix_bits: u16) -> Option<DecodedDfloat11Symbol> {
        let top8 = usize::from(prefix_bits >> DFLOAT11_PRIMARY_LUT_BITS);
        let lut_word = self.gpu_words.get(top8 >> 1).copied().unwrap_or(0);
        let shift = u32::from(u8::try_from(top8 & 1).unwrap_or(0)).saturating_mul(16);
        let entry = (lut_word >> shift) & 0xFFFF;
        let primary_len = u8::try_from(entry & 0xFF).unwrap_or(0);
        if primary_len != 0 {
            let symbol = u8::try_from((entry >> 8) & 0xFF).unwrap_or(0);
            return Some(DecodedDfloat11Symbol {
                symbol,
                bit_length: primary_len,
            });
        }

        for secondary_index in 0..DFLOAT11_SECONDARY_LENGTH_COUNT {
            let bit_length = u8::try_from(secondary_index).unwrap_or(0).saturating_add(9);
            let right_shift = DFLOAT11_MAX_CODE_LENGTH_BITS.saturating_sub(bit_length);
            let candidate = u32::from(prefix_bits >> right_shift);
            let first_code = self
                .gpu_words
                .get(DFLOAT11_CODEBOOK_FIRST_CODE_WORD_OFFSET.saturating_add(secondary_index))
                .copied()
                .unwrap_or(UNUSED_FIRST_CODE);
            let end_code = self
                .gpu_words
                .get(DFLOAT11_CODEBOOK_END_CODE_WORD_OFFSET.saturating_add(secondary_index))
                .copied()
                .unwrap_or(0);
            if candidate >= first_code && candidate < end_code {
                let sym_base = self
                    .gpu_words
                    .get(
                        DFLOAT11_CODEBOOK_SYMBOL_OFFSETS_WORD_OFFSET
                            .saturating_add(secondary_index),
                    )
                    .copied()
                    .unwrap_or(0);
                let sym_pos =
                    usize::try_from(sym_base.saturating_add(candidate.saturating_sub(first_code)))
                        .unwrap_or(0);
                let packed = self
                    .gpu_words
                    .get(DFLOAT11_CODEBOOK_ORDERED_SYMBOLS_WORD_OFFSET.saturating_add(sym_pos >> 2))
                    .copied()
                    .unwrap_or(0);
                let byte_shift =
                    u32::from(u8::try_from(sym_pos & 3).unwrap_or(0)).saturating_mul(8);
                let symbol = u8::try_from((packed >> byte_shift) & 0xFF).unwrap_or(0);
                return Some(DecodedDfloat11Symbol { symbol, bit_length });
            }
        }
        None
    }

    /// Returns canonical code word and bit length for BF16 exponent `symbol`.
    #[must_use]
    pub fn encode_symbol(&self, symbol: u8) -> Dfloat11Code {
        let index = usize::from(symbol);
        let code = self.encode_codes.get(index).copied().unwrap_or(0);
        let bit_length = self.encode_lengths.get(index).copied().unwrap_or(0);
        Dfloat11Code { code, bit_length }
    }

    /// Returns the packed 216-word (`864`-byte) GPU codebook layout.
    #[must_use]
    pub const fn gpu_words(&self) -> &[u32; DFLOAT11_CODEBOOK_WORD_COUNT] {
        &self.gpu_words
    }

    fn active_symbol_counts(counts: &[u64; DFLOAT11_EXPONENT_SYMBOL_COUNT]) -> Vec<SymbolCount> {
        let mut active: Vec<SymbolCount> = Vec::new();
        for (symbol, count) in (0_u8..=u8::MAX).zip(counts.iter().copied()) {
            if count > 0 {
                active.push(SymbolCount { symbol, count });
            }
        }
        active
    }

    fn compute_bounded_code_lengths(
        active: &[SymbolCount],
    ) -> [u8; DFLOAT11_EXPONENT_SYMBOL_COUNT] {
        let mut lengths = [0_u8; DFLOAT11_EXPONENT_SYMBOL_COUNT];
        if let &[
            SymbolCount {
                symbol: only_symbol,
                ..
            },
        ] = active
        {
            lengths
                .get_mut(usize::from(only_symbol))
                .into_iter()
                .for_each(|slot| *slot = 1);
            return lengths;
        }

        let mut children: Vec<Option<(usize, usize)>> =
            Vec::with_capacity(active.len().saturating_mul(2));
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::with_capacity(active.len());
        for (leaf_idx, &SymbolCount { count, .. }) in active.iter().enumerate() {
            children.push(None);
            heap.push(Reverse((count, leaf_idx)));
        }

        while let (Some(Reverse((left_weight, left_id))), Some(Reverse((right_weight, right_id)))) =
            (heap.pop(), heap.pop())
        {
            let parent_id = children.len();
            children.push(Some((left_id, right_id)));
            heap.push(Reverse((
                left_weight.saturating_add(right_weight),
                parent_id,
            )));
        }

        let root_id = children.len().saturating_sub(1);
        let mut leaf_depths: Vec<SymbolDepth> = Vec::with_capacity(active.len());
        let mut stack: Vec<(usize, u8)> = vec![(root_id, 0)];
        while let Some((node_id, depth)) = stack.pop() {
            match children.get(node_id).copied().flatten() {
                Some((left_id, right_id)) => {
                    let next_depth = depth.saturating_add(1);
                    stack.push((left_id, next_depth));
                    stack.push((right_id, next_depth));
                }
                None => {
                    active
                        .get(node_id)
                        .into_iter()
                        .for_each(|&SymbolCount { symbol, .. }| {
                            leaf_depths.push(SymbolDepth {
                                symbol,
                                depth: depth.clamp(1, DFLOAT11_MAX_CODE_LENGTH_BITS),
                            });
                        });
                }
            }
        }

        Self::enforce_kraft_budget(&mut leaf_depths);
        for SymbolDepth { symbol, depth } in leaf_depths {
            lengths
                .get_mut(usize::from(symbol))
                .into_iter()
                .for_each(|slot| *slot = depth);
        }
        lengths
    }

    fn enforce_kraft_budget(leaf_depths: &mut [SymbolDepth]) {
        let mut kraft_sum: u64 = leaf_depths
            .iter()
            .map(|&SymbolDepth { depth, .. }| {
                1_u64 << DFLOAT11_MAX_CODE_LENGTH_BITS.saturating_sub(depth)
            })
            .fold(0_u64, u64::saturating_add);

        while let Some(SymbolDepth { depth, .. }) = (kraft_sum > KRAFT_UNIT_MAX)
            .then(|| {
                leaf_depths
                    .iter_mut()
                    .filter(|SymbolDepth { depth, .. }| *depth < DFLOAT11_MAX_CODE_LENGTH_BITS)
                    .max_by_key(|SymbolDepth { depth, .. }| *depth)
            })
            .flatten()
        {
            let before = 1_u64 << DFLOAT11_MAX_CODE_LENGTH_BITS.saturating_sub(*depth);
            *depth = depth.saturating_add(1);
            let after = 1_u64 << DFLOAT11_MAX_CODE_LENGTH_BITS.saturating_sub(*depth);
            kraft_sum = kraft_sum.saturating_sub(before.saturating_sub(after));
        }
    }

    fn pack_gpu_words(
        primary_lut: &[u16; DFLOAT11_PRIMARY_LUT_ENTRIES],
        first_code: &[u32; DFLOAT11_SECONDARY_LENGTH_COUNT],
        end_code: &[u32; DFLOAT11_SECONDARY_LENGTH_COUNT],
        symbol_offset: &[u32; DFLOAT11_SECONDARY_LENGTH_COUNT],
        ordered_symbols: &[u8; DFLOAT11_EXPONENT_SYMBOL_COUNT],
    ) -> [u32; DFLOAT11_CODEBOOK_WORD_COUNT] {
        let mut gpu_words = [0_u32; DFLOAT11_CODEBOOK_WORD_COUNT];
        let (primary_pairs, _) = primary_lut.as_chunks::<2>();
        for (dst, &[lo, hi]) in gpu_words.iter_mut().zip(primary_pairs) {
            *dst = u32::from(lo) | (u32::from(hi) << 16);
        }
        for (dst, &val) in gpu_words
            .iter_mut()
            .skip(DFLOAT11_CODEBOOK_FIRST_CODE_WORD_OFFSET)
            .zip(first_code)
        {
            *dst = val;
        }
        for (dst, &val) in gpu_words
            .iter_mut()
            .skip(DFLOAT11_CODEBOOK_END_CODE_WORD_OFFSET)
            .zip(end_code)
        {
            *dst = val;
        }
        for (dst, &val) in gpu_words
            .iter_mut()
            .skip(DFLOAT11_CODEBOOK_SYMBOL_OFFSETS_WORD_OFFSET)
            .zip(symbol_offset)
        {
            *dst = val;
        }
        let (symbol_quads, _) = ordered_symbols.as_chunks::<4>();
        for (dst, &quad) in gpu_words
            .iter_mut()
            .skip(DFLOAT11_CODEBOOK_ORDERED_SYMBOLS_WORD_OFFSET)
            .zip(symbol_quads)
        {
            *dst = u32::from_le_bytes(quad);
        }
        gpu_words
    }
}
