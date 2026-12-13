use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;

use crate::constants::SAMPLED_LOGIT_RECORD_BYTE_COUNT;
use crate::logit_sampling_kernels_error::LogitSamplingKernelsError;

const STATUS_SAMPLED: u32 = 0;
const STATUS_NON_FINITE: u32 = 1;
const STATUS_NO_ALLOWED_TOKEN: u32 = 2;
const STATUS_SPECULATIVE_DRAFT_ACCEPTED: u32 = 3;

/// Decoder for the 16-byte device records written by `sample_logit_rows`.
pub struct SampledLogitRecordDecoder;

impl SampledLogitRecordDecoder {
    /// Decodes `bytes` into one [`SampledTokenLogit`] per 16-byte device record.
    ///
    /// # Errors
    ///
    /// Returns [`LogitSamplingKernelsError::InvalidSampledRecord`] when `bytes` is not a multiple of
    /// 16 bytes or contains an unknown status word.
    pub fn decoded_rows(bytes: &[u8]) -> Result<Vec<SampledTokenLogit>, LogitSamplingKernelsError> {
        let (chunks, remainder) = bytes.as_chunks::<SAMPLED_LOGIT_RECORD_BYTE_COUNT>();
        if !remainder.is_empty() {
            return Err(LogitSamplingKernelsError::InvalidSampledRecord { status: u32::MAX });
        }

        chunks
            .iter()
            .map(|record| {
                let status = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                let token_id = u32::from_le_bytes([record[4], record[5], record[6], record[7]]);
                let logit_bits = u32::from_le_bytes([record[8], record[9], record[10], record[11]]);

                match status {
                    STATUS_SAMPLED => Ok(SampledTokenLogit::Sampled(TokenLogit {
                        token_id,
                        logit: f64::from(f32::from_bits(logit_bits)),
                    })),
                    STATUS_SPECULATIVE_DRAFT_ACCEPTED => {
                        Ok(SampledTokenLogit::AcceptedDraft(TokenLogit {
                            token_id,
                            logit: f64::from(f32::from_bits(logit_bits)),
                        }))
                    }
                    STATUS_NON_FINITE => Ok(SampledTokenLogit::NonFinite {
                        lowest_non_finite_token_id: token_id,
                    }),
                    STATUS_NO_ALLOWED_TOKEN => Ok(SampledTokenLogit::NoAllowedTokenId),
                    unknown => {
                        Err(LogitSamplingKernelsError::InvalidSampledRecord { status: unknown })
                    }
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
    use mist_token_sampler::token_logit::TokenLogit;

    use super::SampledLogitRecordDecoder;
    use crate::logit_sampling_kernels_error::LogitSamplingKernelsError;

    fn record_bytes(status: u32, token_id: u32, logit_bits: u32) -> Vec<u8> {
        [status, token_id, logit_bits, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    #[test]
    fn decodes_all_valid_record_statuses_and_rejects_malformed_input() {
        let mut raw = Vec::new();
        raw.extend(record_bytes(0, 7, 2.5_f32.to_bits()));
        raw.extend(record_bytes(3, 11, 1.25_f32.to_bits()));
        raw.extend(record_bytes(1, 3, 0));
        raw.extend(record_bytes(2, 0, 0));

        let decoded = SampledLogitRecordDecoder::decoded_rows(&raw).unwrap();
        assert_eq!(
            decoded,
            vec![
                SampledTokenLogit::Sampled(TokenLogit {
                    token_id: 7,
                    logit: 2.5,
                }),
                SampledTokenLogit::AcceptedDraft(TokenLogit {
                    token_id: 11,
                    logit: 1.25,
                }),
                SampledTokenLogit::NonFinite {
                    lowest_non_finite_token_id: 3,
                },
                SampledTokenLogit::NoAllowedTokenId,
            ]
        );

        assert!(matches!(
            SampledLogitRecordDecoder::decoded_rows(&[0_u8; 5]),
            Err(LogitSamplingKernelsError::InvalidSampledRecord { status: u32::MAX })
        ));
        assert!(matches!(
            SampledLogitRecordDecoder::decoded_rows(&record_bytes(9, 0, 0)),
            Err(LogitSamplingKernelsError::InvalidSampledRecord { status: 9 })
        ));
    }
}
