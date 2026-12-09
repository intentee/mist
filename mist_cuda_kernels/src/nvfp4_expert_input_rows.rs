use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Nvfp4ExpertInputRows<TCount> {
    GroupedRows(Nvfp4ActivationRowsAndBlockScales),
    TokenRows {
        token_rows: Nvfp4ActivationRowsAndBlockScales,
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

impl<TCount> WithoutBuffers for Nvfp4ExpertInputRows<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::GroupedRows(grouped_rows) => Self::GroupedRows(grouped_rows.without_buffers()),
            Self::TokenRows {
                token_rows,
                token_count,
                grouped_row_token_indices,
            } => Self::TokenRows {
                token_rows: token_rows.without_buffers(),
                token_count,
                grouped_row_token_indices: grouped_row_token_indices.without_buffers(),
            },
        }
    }
}
