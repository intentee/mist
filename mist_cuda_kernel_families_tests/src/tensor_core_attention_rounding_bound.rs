use mist_cuda_paged_attention_kernels::constants::ATTENTION_TILING;

use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::rounding_error_bound::RoundingErrorBound;

/// The roundings one MMA instruction counts: each of its `ATTENTION_TILING.mma_k` products and its incoming accumulator is truncated below 2^(E − 25) for the largest term exponent E (`FUSED_SUM_FRACTION_BITS` of `mist_mma_reference`, from MMA-Sim), half the F32 unit roundoff 2^-24 relative to that term, so they count (K + 1) / 2 roundings rounded up, and the final rounding toward zero to F32, within one ulp, counts 2: 11 for its K of 16, as `TODO.md` records for `TensorCoreAttentionRoundingBound`.
const MMA_FUSED_SUM_ROUNDED_OPERATION_COUNT: u32 = (ATTENTION_TILING.mma_k + 1).div_ceil(2) + 2;
/// The roundings an `expf` counts: CUDA documents `expf` within 2 ulp (CUDA Programming Guide 5.6.7), and a k-ulp function counts 2k + 1 roundings (`TODO.md`, "Error model").
const EXPONENTIAL_ROUNDED_OPERATION_COUNT: u32 = 5;
/// The roundings of an `attend_heads` output: the `__fdiv_rn` of its weighted values by its weight sum, then the `__fmul_rn` by an FP8 cache's value scale in `scaled_by_value_scale`.
const DIVISION_AND_VALUE_SCALE_ROUNDED_OPERATION_COUNT: u32 = 2;
/// The roundings `fold_key_split` of `attend_heads` gives a split's partial: the `__fmul_rn` by the split's factor, then the `__fmaf_rn` adding it to the merged partial times its factor.
const KEY_SPLIT_FOLD_PRODUCT_ROUNDED_OPERATION_COUNT: u32 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorCoreAttentionRoundingBound {
    pub head_dimension: u32,
    pub max_absolute_scaled_score: u32,
    pub max_key_count: u32,
}

impl TensorCoreAttentionRoundingBound {
    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::CaseArithmeticOverflow`] when its rounded operation counts overflow.
    pub fn rounding_error_bound(self) -> Result<RoundingErrorBound, KernelFamiliesTestsError> {
        let Self {
            head_dimension,
            max_absolute_scaled_score,
            max_key_count,
        } = self;
        let tile_count = max_key_count.div_ceil(ATTENTION_TILING.key_tile_keys);
        let key_split_fold_count = max_key_count
            .div_ceil(ATTENTION_TILING.key_split_keys.get())
            .saturating_sub(1);
        let rounded_operation_count = || -> Option<u32> {
            let score_range_bound = max_absolute_scaled_score.checked_mul(2)?.checked_add(1)?;
            let score = MMA_FUSED_SUM_ROUNDED_OPERATION_COUNT
                .checked_mul(head_dimension.checked_div(ATTENTION_TILING.mma_k)?)?
                .checked_add(1)?;
            let weight_exponent = score
                .checked_mul(max_absolute_scaled_score)?
                .checked_add(1)?
                .checked_add(tile_count.checked_mul(score_range_bound)?)?;
            let weight = weight_exponent
                .checked_add(tile_count.checked_mul(EXPONENTIAL_ROUNDED_OPERATION_COUNT)?)?;
            let weighted_sum = weight
                .checked_add(
                    MMA_FUSED_SUM_ROUNDED_OPERATION_COUNT
                        .checked_mul(tile_count)?
                        .checked_mul(
                            ATTENTION_TILING
                                .key_tile_keys
                                .checked_div(ATTENTION_TILING.mma_k)?,
                        )?,
                )?
                .checked_add(tile_count)?;

            let key_split_folds = key_split_fold_count.checked_mul(
                score_range_bound
                    .checked_add(EXPONENTIAL_ROUNDED_OPERATION_COUNT.checked_mul(2)?)?
                    .checked_add(KEY_SPLIT_FOLD_PRODUCT_ROUNDED_OPERATION_COUNT)?,
            )?;

            weighted_sum
                .checked_add(key_split_folds)?
                .checked_add(DIVISION_AND_VALUE_SCALE_ROUNDED_OPERATION_COUNT)
        };

        rounded_operation_count()
            .map(|rounded_operation_count| RoundingErrorBound {
                rounded_operation_count,
            })
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
    }
}
