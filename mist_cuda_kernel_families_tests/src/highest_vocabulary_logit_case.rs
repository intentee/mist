use std::num::NonZeroU32;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_logit_argmax_kernels::highest_vocabulary_logit_rows::HighestVocabularyLogitRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::token_logit::TokenLogit;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug)]
pub struct HighestVocabularyLogitCase {
    pub logit_rows: Vec<Vec<f32>>,
    pub logit_row_width: NonZeroU32,
    pub vocabulary_token_ids: AllowedTokenIdSet,
}

impl HighestVocabularyLogitCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a row count that does not fit u32, of device memory that cannot be allocated, written or read, of a kernel that does not run, or of output that is not whole rows.
    pub fn kernel_highest_logit_bit_patterns(
        &self,
        kernels: &KernelFamilies,
    ) -> Result<Vec<[u64; 3]>, KernelFamiliesTestsError> {
        let case_device_memory = KernelCaseDeviceMemory {
            device: kernels.device(),
        };
        let row_count = u32::try_from(self.logit_rows.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::ElementCountNotNonZeroU32)?;
        let logit_rows =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.logit_rows.concat()))?;
        let vocabulary_token_bits = case_device_memory.uploaded(
            &self
                .vocabulary_token_ids
                .bit_words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let highest_logits = case_device_memory.allocated(
            self.logit_rows
                .len()
                .saturating_mul(HighestVocabularyLogitRow::row_byte_count()),
        )?;

        kernels
            .logit_argmax()
            .highest_vocabulary_logit_rows(
                kernels.device(),
                HighestVocabularyLogitRows {
                    logit_rows: *logit_rows,
                    vocabulary_token_bits: *vocabulary_token_bits,
                    row_count,
                    logit_row_width: self.logit_row_width,
                    highest_logits: *highest_logits,
                },
            )
            .map_err(KernelFamiliesTestsError::LogitArgmaxKernelNotRun)?;

        HighestVocabularyLogitRow::decoded_rows(
            &case_device_memory.downloaded_bytes(&highest_logits)?,
        )
        .map_err(KernelFamiliesTestsError::HighestLogitsNotDecodable)
        .map(|rows| {
            rows.into_iter()
                .map(|row| match row {
                    HighestVocabularyLogitRow::Finite { token_id, logit } => {
                        [0, u64::from(token_id), f64::from(logit).to_bits()]
                    }
                    HighestVocabularyLogitRow::NonFinite {
                        lowest_non_finite_token_id,
                    } => [1, u64::from(lowest_non_finite_token_id), 0],
                    HighestVocabularyLogitRow::NoVocabularyLogit => [2, 0, 0],
                })
                .collect()
        })
    }

    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::SamplerHighestLogitNotFound`] of rows without an allowed token or that 32-bit token ids cannot number.
    pub fn sampler_highest_logit_bit_patterns(
        &self,
    ) -> Result<Vec<[u64; 3]>, KernelFamiliesTestsError> {
        self.logit_rows
            .iter()
            .map(|row| {
                HighestLogit::of_logits(
                    row.iter().map(|&logit| f64::from(logit)).collect(),
                    |token_id| self.vocabulary_token_ids.contains(token_id),
                )
                .map(|highest_logit| match highest_logit {
                    HighestLogit::Finite(TokenLogit { token_id, logit }) => {
                        [0, u64::from(token_id), logit.to_bits()]
                    }
                    HighestLogit::NonFinite {
                        lowest_non_finite_token_id,
                    } => [1, u64::from(lowest_non_finite_token_id), 0],
                })
                .map_err(KernelFamiliesTestsError::SamplerHighestLogitNotFound)
            })
            .collect()
    }
}
