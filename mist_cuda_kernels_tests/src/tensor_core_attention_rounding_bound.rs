use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::rounding_error_bound::RoundingErrorBound;

/// The K of `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, the instruction of the `SM80_16x8x16_F32BF16BF16F32_TN` atom `attend_heads` runs (`attention_mma_k` in `mist_cuda_kernels/kernels/attend_heads.cuh`).
const MMA_K: u32 = 16;
/// The keys of one `attend_heads` key tile, mirroring `ATTENTION_KEY_TILE_KEYS` of `mist_cuda_kernels/build/kernel_cubins.rs`.
const KEY_TILE_KEYS: u32 = 64;
/// The keys of one `attend_heads` key split, mirroring `ATTENTION_KEY_SPLIT_KEYS` of `mist_cuda_kernels/build/kernel_cubins.rs`.
const KEY_SPLIT_KEYS: u32 = 512;
/// The roundings one MMA instruction counts: each of its [`MMA_K`] products and its incoming accumulator is truncated below 2^(E − 25) for the largest term exponent E (`FUSED_SUM_FRACTION_BITS` of `mist_mma_reference`, from MMA-Sim), half the F32 unit roundoff 2^-24 relative to that term, so they count (`MMA_K` + 1) / 2 roundings rounded up, and the final rounding toward zero to F32, within one ulp, counts 2: 11 for `MMA_K` 16, as `TODO.md` records for `TensorCoreAttentionRoundingBound`.
const MMA_FUSED_SUM_ROUNDED_OPERATION_COUNT: u32 = (MMA_K + 1).div_ceil(2) + 2;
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
    /// Returns [`CudaKernelsTestsError::CaseArithmeticOverflow`] when its rounded operation counts overflow.
    pub fn rounding_error_bound(self) -> Result<RoundingErrorBound, CudaKernelsTestsError> {
        let Self {
            head_dimension,
            max_absolute_scaled_score,
            max_key_count,
        } = self;
        let tile_count = max_key_count.div_ceil(KEY_TILE_KEYS);
        let key_split_fold_count = max_key_count.div_ceil(KEY_SPLIT_KEYS).saturating_sub(1);
        let rounded_operation_count = || -> Option<u32> {
            let score_range_bound = max_absolute_scaled_score.checked_mul(2)?.checked_add(1)?;
            let score = MMA_FUSED_SUM_ROUNDED_OPERATION_COUNT
                .checked_mul(head_dimension.checked_div(MMA_K)?)?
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
                        .checked_mul(KEY_TILE_KEYS.checked_div(MMA_K)?)?,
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
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)
    }
}
