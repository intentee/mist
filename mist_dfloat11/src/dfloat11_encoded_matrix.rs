use std::num::NonZeroU32;

use crate::constants::DFLOAT11_BLOCK_THREADS;
use crate::constants::DFLOAT11_CODEBOOK_BYTE_COUNT;
use crate::constants::DFLOAT11_ELEMENTS_PER_BLOCK;
use crate::constants::DFLOAT11_EXPONENT_SYMBOL_COUNT;
use crate::constants::DFLOAT11_MAX_CODE_LENGTH_BITS;
use crate::constants::DFLOAT11_VECTOR_ELEMENTS;
use crate::constants::DFLOAT11_VECTORS_PER_THREAD;
use crate::decoded_dfloat11_symbol::DecodedDfloat11Symbol;
use crate::dfloat11_code::Dfloat11Code;
use crate::dfloat11_codebook::Dfloat11Codebook;
use crate::dfloat11_error::Dfloat11Error;

const BF16_EXPONENT_SHIFT: u32 = 7;
const BF16_EXPONENT_MASK: u16 = 0xFF;
const BF16_SIGN_MASK: u16 = 0x8000;
const BF16_MANTISSA_MASK: u16 = 0x007F;
const SIGN_MANTISSA_SIGN_BIT: u8 = 0x80;
const SIGN_MANTISSA_LOW_MASK: u8 = 0x7F;
const BITS_PER_WORD: u32 = 32;

const MAX_DFLOAT11_ELEMENTS: u32 = u32::MAX / 16;

fn validate_element_count(len: usize) -> Result<NonZeroU32, Dfloat11Error> {
    if len == 0 {
        return Err(Dfloat11Error::EmptyInput);
    }
    u32::try_from(len)
        .ok()
        .filter(|&count| count <= MAX_DFLOAT11_ELEMENTS)
        .and_then(NonZeroU32::new)
        .ok_or(Dfloat11Error::ElementCountExceedsLimit {
            element_count: len,
            max_elements: MAX_DFLOAT11_ELEMENTS,
        })
}

struct BitstreamWriter {
    words: Vec<u32>,
    current_word: u32,
    bits_in_current_word: u32,
}

impl BitstreamWriter {
    const fn new() -> Self {
        Self {
            words: Vec::new(),
            current_word: 0,
            bits_in_current_word: 0,
        }
    }

    fn finish(mut self) -> Vec<u32> {
        if self.bits_in_current_word > 0 {
            self.words.push(self.current_word);
        }
        self.words.push(0);
        self.words.push(0);
        self.words
    }

    fn push_bits(&mut self, code: u16, bit_length: u8) {
        let len = u32::from(bit_length);
        let remaining_in_word = BITS_PER_WORD.saturating_sub(self.bits_in_current_word);
        if len <= remaining_in_word {
            let shift = remaining_in_word.saturating_sub(len);
            self.current_word |= u32::from(code).wrapping_shl(shift);
            self.bits_in_current_word = self.bits_in_current_word.saturating_add(len);
            if self.bits_in_current_word == BITS_PER_WORD {
                self.words.push(self.current_word);
                self.current_word = 0;
                self.bits_in_current_word = 0;
            }
        } else {
            let spill = len.saturating_sub(remaining_in_word);
            self.current_word |= u32::from(code).wrapping_shr(spill);
            self.words.push(self.current_word);
            let mask = (1_u32.wrapping_shl(spill)).saturating_sub(1);
            self.current_word =
                (u32::from(code) & mask).wrapping_shl(BITS_PER_WORD.saturating_sub(spill));
            self.bits_in_current_word = spill;
        }
    }

    fn total_bits(&self) -> u32 {
        u32::try_from(self.words.len())
            .unwrap_or(0)
            .saturating_mul(BITS_PER_WORD)
            .saturating_add(self.bits_in_current_word)
    }
}

/// Bit-exact `DFloat11` representation of a BF16 weight matrix ready for GPU upload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dfloat11EncodedMatrix {
    element_count: NonZeroU32,
    codebook: Dfloat11Codebook,
    sign_mantissa: Vec<u8>,
    exponent_bitstream: Vec<u32>,
    block_bit_offsets: Vec<u32>,
    thread_bit_offsets: Vec<u32>,
}

impl Dfloat11EncodedMatrix {
    /// Encodes a little-endian raw BF16 byte slice losslessly into `DFloat11`.
    ///
    /// # Errors
    ///
    /// Returns [`Dfloat11Error`] when `bf16_bytes` is empty, odd-length, or exceeds `u32` limits.
    pub fn encode_bf16_bytes(bf16_bytes: &[u8]) -> Result<Self, Dfloat11Error> {
        if !bf16_bytes.len().is_multiple_of(size_of::<u16>()) {
            return Err(Dfloat11Error::OddBf16ByteCount {
                byte_count: bf16_bytes.len(),
            });
        }
        let bf16_words: Vec<u16> = bf16_bytes
            .as_chunks::<{ size_of::<u16>() }>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        Self::encode_bf16_words(&bf16_words)
    }

    /// Encodes a BF16 `u16` slice losslessly into `DFloat11` with coalesced GPU block layout.
    ///
    /// # Errors
    ///
    /// Returns [`Dfloat11Error`] when `bf16_words` is empty or exceeds `u32` limits.
    pub fn encode_bf16_words(bf16_words: &[u16]) -> Result<Self, Dfloat11Error> {
        let element_count = validate_element_count(bf16_words.len())?;
        let element_count_u32 = element_count.get();

        let mut exponent_counts = [0_u64; DFLOAT11_EXPONENT_SYMBOL_COUNT];
        let mut sign_mantissa = Vec::with_capacity(bf16_words.len());
        for &bits in bf16_words {
            let exp = Self::bf16_exponent(bits);
            exponent_counts
                .get_mut(usize::from(exp))
                .into_iter()
                .for_each(|count_slot| *count_slot = count_slot.saturating_add(1));
            sign_mantissa.push(Self::bf16_sign_mantissa(bits));
        }

        let codebook = Dfloat11Codebook::from_non_empty_exponent_counts(&exponent_counts);
        let block_count = element_count_u32.div_ceil(DFLOAT11_ELEMENTS_PER_BLOCK);
        let total_threads = (block_count as usize).saturating_mul(DFLOAT11_BLOCK_THREADS as usize);

        let mut block_bit_offsets = Vec::with_capacity(block_count as usize);
        let mut thread_bit_offsets = Vec::with_capacity(total_threads);
        let mut writer = BitstreamWriter::new();

        for block_index in 0..block_count {
            let block_start_bit = writer.total_bits();
            block_bit_offsets.push(block_start_bit);
            let block_element_base = block_index.saturating_mul(DFLOAT11_ELEMENTS_PER_BLOCK);

            for thread_index in 0..DFLOAT11_BLOCK_THREADS {
                let thread_start_bit = writer.total_bits();
                thread_bit_offsets.push(thread_start_bit.saturating_sub(block_start_bit));

                for vector_index in 0..DFLOAT11_VECTORS_PER_THREAD {
                    let vector_base = block_element_base.saturating_add(
                        vector_index
                            .saturating_mul(DFLOAT11_BLOCK_THREADS)
                            .saturating_add(thread_index)
                            .saturating_mul(DFLOAT11_VECTOR_ELEMENTS),
                    );
                    for lane_offset in 0..DFLOAT11_VECTOR_ELEMENTS {
                        let element_index = vector_base.saturating_add(lane_offset);
                        if element_index >= element_count_u32 {
                            break;
                        }
                        bf16_words
                            .get(element_index as usize)
                            .copied()
                            .into_iter()
                            .for_each(|bits| {
                                let Dfloat11Code { code, bit_length } =
                                    codebook.encode_symbol(Self::bf16_exponent(bits));
                                writer.push_bits(code, bit_length);
                            });
                    }
                }
            }
        }

        let exponent_bitstream = writer.finish();
        Ok(Self {
            element_count,
            codebook,
            sign_mantissa,
            exponent_bitstream,
            block_bit_offsets,
            thread_bit_offsets,
        })
    }

    /// Returns per-block base bit offsets into `exponent_bitstream`.
    #[must_use]
    pub fn block_bit_offsets(&self) -> &[u32] {
        &self.block_bit_offsets
    }

    /// Returns the canonical GPU codebook.
    #[must_use]
    pub const fn codebook(&self) -> &Dfloat11Codebook {
        &self.codebook
    }

    /// Decodes this matrix back to exact raw BF16 `u16` bit patterns on CPU.
    ///
    /// # Errors
    ///
    /// Returns [`Dfloat11Error::CorruptBitstream`] or [`Dfloat11Error::MalformedEncodedMatrix`]
    /// if the encoded buffers are inconsistent or truncated.
    pub fn decode_bf16_words(&self) -> Result<Vec<u16>, Dfloat11Error> {
        let element_count = self.element_count.get() as usize;
        let block_count = self
            .element_count
            .get()
            .div_ceil(DFLOAT11_ELEMENTS_PER_BLOCK);
        let expected_blocks = block_count as usize;
        let expected_threads = expected_blocks.saturating_mul(DFLOAT11_BLOCK_THREADS as usize);
        if self.sign_mantissa.len() != element_count
            || self.block_bit_offsets.len() != expected_blocks
            || self.thread_bit_offsets.len() != expected_threads
        {
            return Err(Dfloat11Error::MalformedEncodedMatrix { element_count });
        }

        let mut output = vec![0_u16; element_count];
        for (block_idx_usize, &block_start_bit) in self.block_bit_offsets.iter().enumerate() {
            let block_element_base = u32::try_from(block_idx_usize)
                .unwrap_or(0)
                .saturating_mul(DFLOAT11_ELEMENTS_PER_BLOCK);
            let thread_base = block_idx_usize.saturating_mul(DFLOAT11_BLOCK_THREADS as usize);

            for (thread_idx_usize, &rel_offset) in self
                .thread_bit_offsets
                .iter()
                .skip(thread_base)
                .take(DFLOAT11_BLOCK_THREADS as usize)
                .enumerate()
            {
                let thread_index = u32::try_from(thread_idx_usize).unwrap_or(0);
                let mut bit_cursor =
                    u64::from(block_start_bit).saturating_add(u64::from(rel_offset));

                for vector_index in 0..DFLOAT11_VECTORS_PER_THREAD {
                    let vector_base = block_element_base.saturating_add(
                        vector_index
                            .saturating_mul(DFLOAT11_BLOCK_THREADS)
                            .saturating_add(thread_index)
                            .saturating_mul(DFLOAT11_VECTOR_ELEMENTS),
                    );
                    for lane_offset in 0..DFLOAT11_VECTOR_ELEMENTS {
                        let element_index = vector_base.saturating_add(lane_offset);
                        if element_index >= self.element_count.get() {
                            break;
                        }
                        let elem_usize = element_index as usize;
                        let prefix_bits = self.peek_16_bits(bit_cursor).ok_or(
                            Dfloat11Error::CorruptBitstream {
                                element_index: elem_usize,
                            },
                        )?;
                        let DecodedDfloat11Symbol { symbol, bit_length } = self
                            .codebook
                            .decode_msb_prefix(prefix_bits)
                            .ok_or(Dfloat11Error::CorruptBitstream {
                                element_index: elem_usize,
                            })?;
                        bit_cursor = bit_cursor.saturating_add(u64::from(bit_length));
                        let sm = self.sign_mantissa.get(elem_usize).copied().unwrap_or(0);
                        output
                            .get_mut(elem_usize)
                            .into_iter()
                            .for_each(|dst| *dst = Self::combine_bf16(sm, symbol));
                    }
                }
            }
        }
        Ok(output)
    }

    /// Returns the number of BF16 elements encoded in this matrix.
    #[must_use]
    pub const fn element_count(&self) -> NonZeroU32 {
        self.element_count
    }

    /// Returns the total encoded GPU byte footprint across all 5 buffers.
    #[must_use]
    pub const fn encoded_byte_count(&self) -> usize {
        DFLOAT11_CODEBOOK_BYTE_COUNT
            .saturating_add(self.sign_mantissa.len())
            .saturating_add(
                self.exponent_bitstream
                    .len()
                    .saturating_mul(size_of::<u32>()),
            )
            .saturating_add(
                self.block_bit_offsets
                    .len()
                    .saturating_mul(size_of::<u32>()),
            )
            .saturating_add(
                self.thread_bit_offsets
                    .len()
                    .saturating_mul(size_of::<u32>()),
            )
    }

    /// Returns the packed MSB-first exponent bitstream words (with trailing sentinel words).
    #[must_use]
    pub fn exponent_bitstream(&self) -> &[u32] {
        &self.exponent_bitstream
    }

    /// Returns raw `[sign | mantissa]` bytes (1 byte per BF16 weight).
    #[must_use]
    pub fn sign_mantissa(&self) -> &[u8] {
        &self.sign_mantissa
    }

    /// Returns per-thread relative bit offsets (`u32`) within each block.
    #[must_use]
    pub fn thread_bit_offsets(&self) -> &[u32] {
        &self.thread_bit_offsets
    }

    const fn bf16_exponent(bits: u16) -> u8 {
        ((bits >> BF16_EXPONENT_SHIFT) & BF16_EXPONENT_MASK) as u8
    }

    const fn bf16_sign_mantissa(bits: u16) -> u8 {
        let sign = if (bits & BF16_SIGN_MASK) != 0 {
            SIGN_MANTISSA_SIGN_BIT
        } else {
            0
        };
        sign | ((bits & BF16_MANTISSA_MASK) as u8)
    }

    const fn combine_bf16(sign_mantissa: u8, exponent: u8) -> u16 {
        let sign = if (sign_mantissa & SIGN_MANTISSA_SIGN_BIT) != 0 {
            BF16_SIGN_MASK
        } else {
            0
        };
        let mantissa = (sign_mantissa & SIGN_MANTISSA_LOW_MASK) as u16;
        sign | ((exponent as u16) << BF16_EXPONENT_SHIFT) | mantissa
    }

    fn peek_16_bits(&self, bit_cursor: u64) -> Option<u16> {
        let word_index = usize::try_from(bit_cursor >> 5).unwrap_or(usize::MAX);
        let bit_in_word = (bit_cursor & 31) as u32;
        let hi_word = u64::from(self.exponent_bitstream.get(word_index).copied()?);
        let lo_word = u64::from(
            self.exponent_bitstream
                .get(word_index.saturating_add(1))
                .copied()
                .unwrap_or(0),
        );
        let window = (hi_word << BITS_PER_WORD) | lo_word;
        let shifted = window << bit_in_word;
        let top16 = shifted >> (64_u32.saturating_sub(u32::from(DFLOAT11_MAX_CODE_LENGTH_BITS)));
        u16::try_from(top16 & 0xFFFF).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::MAX_DFLOAT11_ELEMENTS;
    use super::validate_element_count;
    use crate::constants::DFLOAT11_CODEBOOK_WORD_COUNT;
    use crate::constants::DFLOAT11_ELEMENTS_PER_BLOCK;
    use crate::constants::DFLOAT11_EXPONENT_SYMBOL_COUNT;
    use crate::decoded_dfloat11_symbol::DecodedDfloat11Symbol;
    use crate::dfloat11_code::Dfloat11Code;
    use crate::dfloat11_codebook::Dfloat11Codebook;
    use crate::dfloat11_encoded_matrix::Dfloat11EncodedMatrix;
    use crate::dfloat11_error::Dfloat11Error;

    #[test]
    fn rejects_empty_and_misaligned_inputs() {
        assert_eq!(
            Dfloat11EncodedMatrix::encode_bf16_words(&[]),
            Err(Dfloat11Error::EmptyInput)
        );
        assert_eq!(
            Dfloat11EncodedMatrix::encode_bf16_bytes(&[0x01, 0x02, 0x03]),
            Err(Dfloat11Error::OddBf16ByteCount { byte_count: 3 })
        );
        assert_eq!(
            validate_element_count(usize::MAX),
            Err(Dfloat11Error::ElementCountExceedsLimit {
                element_count: usize::MAX,
                max_elements: MAX_DFLOAT11_ELEMENTS,
            })
        );
        assert_eq!(
            Dfloat11Codebook::from_exponent_counts(&[0_u64; DFLOAT11_EXPONENT_SYMBOL_COUNT]),
            Err(Dfloat11Error::EmptyInput)
        );
    }

    #[test]
    fn round_trips_single_exponent_and_edge_bf16_bit_patterns() {
        let single_exp = vec![0x3F80_u16, 0xBF81, 0x3FFF, 0xBF80];
        let encoded = Dfloat11EncodedMatrix::encode_bf16_words(&single_exp).unwrap();
        assert_eq!(encoded.decode_bf16_words().unwrap(), single_exp);
        assert_eq!(encoded.element_count().get(), 4);
        assert_ne!(encoded.sign_mantissa(), []);
        assert_ne!(encoded.exponent_bitstream(), []);
        assert_eq!(encoded.block_bit_offsets().len(), 1);
        assert_eq!(encoded.thread_bit_offsets().len(), 256);
        assert_eq!(
            encoded.codebook().gpu_words().len(),
            DFLOAT11_CODEBOOK_WORD_COUNT
        );

        let mut edge_words: Vec<u16> = Vec::new();
        for exp in 0_u16..256 {
            for mant in [0_u16, 1, 63, 127] {
                let sign = if (exp.saturating_add(mant)) & 1 == 1 {
                    0x8000
                } else {
                    0
                };
                edge_words.push(sign | (exp << 7) | mant);
            }
        }
        let target_len = usize::try_from(DFLOAT11_ELEMENTS_PER_BLOCK)
            .unwrap()
            .saturating_add(137);
        while edge_words.len() < target_len {
            let idx = u16::try_from(edge_words.len()).unwrap();
            edge_words.push(((idx % 7).saturating_add(120)) << 7 | (idx & 0x7F));
        }
        let raw_bytes: Vec<u8> = edge_words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let encoded_edge = Dfloat11EncodedMatrix::encode_bf16_bytes(&raw_bytes).unwrap();
        assert_eq!(encoded_edge.decode_bf16_words().unwrap(), edge_words);
        assert!(encoded_edge.encoded_byte_count() < raw_bytes.len());

        let high_entropy_words: Vec<u16> = (0_u32..DFLOAT11_ELEMENTS_PER_BLOCK)
            .map(|index| {
                let exp = u16::try_from(index & 0xFF).unwrap();
                let mant = u16::try_from((index >> 8) & 0x7F).unwrap();
                (exp << 7) | mant
            })
            .collect();
        let encoded_high_entropy =
            Dfloat11EncodedMatrix::encode_bf16_words(&high_entropy_words).unwrap();
        assert!(
            encoded_high_entropy
                .thread_bit_offsets()
                .iter()
                .any(|&offset| offset > u32::from(u16::MAX))
        );
        assert_eq!(
            encoded_high_entropy.decode_bf16_words().unwrap(),
            high_entropy_words
        );
    }

    #[test]
    fn enforces_16_bit_kraft_bound_on_fibonacci_skewed_frequencies() {
        let mut counts = [0_u64; DFLOAT11_EXPONENT_SYMBOL_COUNT];
        let mut prev_count = 1_u64;
        let mut curr_count = 1_u64;
        for slot in counts.iter_mut().take(24) {
            *slot = prev_count;
            let next = prev_count.saturating_add(curr_count);
            prev_count = curr_count;
            curr_count = next;
        }
        let codebook = Dfloat11Codebook::from_exponent_counts(&counts).unwrap();
        for sym in 0_u8..24 {
            let Dfloat11Code { code, bit_length } = codebook.encode_symbol(sym);
            assert!((1..=16).contains(&bit_length));
            let peek16 = code << 16_u8.saturating_sub(bit_length);
            assert_eq!(
                codebook.decode_msb_prefix(peek16),
                Some(DecodedDfloat11Symbol {
                    symbol: sym,
                    bit_length,
                })
            );
        }
        assert_eq!(codebook.decode_msb_prefix(u16::MAX), None);

        let mut words: Vec<u16> = Vec::new();
        for (sym, &count) in counts.iter().take(18).enumerate() {
            let repeat = usize::try_from(count.min(2048)).unwrap();
            let exp = u16::try_from(sym).unwrap() << 7;
            for repeat_index in 0..repeat {
                words.push(exp | (u16::try_from(repeat_index).unwrap() & 0x7F));
            }
        }
        let encoded = Dfloat11EncodedMatrix::encode_bf16_words(&words).unwrap();
        assert_eq!(encoded.decode_bf16_words().unwrap(), words);
    }

    #[test]
    fn detects_malformed_and_corrupt_bitstream_errors() {
        let words = vec![0x3F80_u16; 32];
        let mut encoded = Dfloat11EncodedMatrix::encode_bf16_words(&words).unwrap();
        encoded.sign_mantissa.pop();
        assert_eq!(
            encoded.decode_bf16_words(),
            Err(Dfloat11Error::MalformedEncodedMatrix { element_count: 32 })
        );

        let mut encoded_trunc = Dfloat11EncodedMatrix::encode_bf16_words(&words).unwrap();
        encoded_trunc.exponent_bitstream.clear();
        assert_eq!(
            encoded_trunc.decode_bf16_words(),
            Err(Dfloat11Error::CorruptBitstream { element_index: 0 })
        );

        let mut encoded_bad_code = Dfloat11EncodedMatrix::encode_bf16_words(&words).unwrap();
        encoded_bad_code.exponent_bitstream.fill(u32::MAX);
        assert_eq!(
            encoded_bad_code.decode_bf16_words(),
            Err(Dfloat11Error::CorruptBitstream { element_index: 0 })
        );
    }
}
