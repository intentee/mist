use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::rounding_error_bound::RoundingErrorBound;

const MMA_K: u32 = 16;
const KEY_TILE_KEYS: u32 = 64;
const KEY_SPLIT_KEYS: u32 = 512;
const MMA_FUSED_SUM_ROUNDED_OPERATION_COUNT: u32 = (MMA_K + 1).div_ceil(2) + 2;
const EXPONENTIAL_ROUNDED_OPERATION_COUNT: u32 = 5;
const DIVISION_AND_VALUE_SCALE_ROUNDED_OPERATION_COUNT: u32 = 2;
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
