use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::count_expression::CountExpression;

#[derive(Clone, Copy, Debug)]
pub struct TokenKeyRanges<TCount = NonZeroU32> {
    pub page_table: CudaDeviceRegion,
    pub page_table_entry_count: TCount,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
}

impl<TCount: CountExpression> TokenKeyRanges<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Values) -> TokenKeyRanges {
        let Self {
            page_table,
            page_table_entry_count,
            token_page_table_offsets,
            token_positions,
        } = self;

        TokenKeyRanges {
            page_table,
            page_table_entry_count: page_table_entry_count.resolve(counts),
            token_page_table_offsets,
            token_positions,
        }
    }
}
