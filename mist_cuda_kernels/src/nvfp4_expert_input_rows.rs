use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::count_expression::CountExpression;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Nvfp4ExpertInputRows<TCount> {
    GroupedRows(Nvfp4QuantizedRows),
    TokenRows {
        token_rows: Nvfp4QuantizedRows,
        token_count: TCount,
        grouped_row_token_indices: CudaDeviceRegion,
    },
}

impl<TCount: CountExpression> Nvfp4ExpertInputRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> Nvfp4ExpertInputRows<NonZeroU32> {
        match self {
            Self::GroupedRows(grouped_rows) => Nvfp4ExpertInputRows::GroupedRows(grouped_rows),
            Self::TokenRows {
                token_rows,
                token_count,
                grouped_row_token_indices,
            } => Nvfp4ExpertInputRows::TokenRows {
                token_rows,
                token_count: token_count.resolve(counts),
                grouped_row_token_indices,
            },
        }
    }
}
