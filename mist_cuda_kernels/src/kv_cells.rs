use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::kv_cache_element::KvCacheElement;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvCells {
    pub key_cells: CudaDeviceRegion,
    pub value_cells: CudaDeviceRegion,
    pub kv_page_count: NonZeroU32,
    pub elements_per_kv_page: NonZeroU32,
    pub tokens_per_page: NonZeroU32,
    pub key_value_head_count: NonZeroU32,
    pub head_dimension: NonZeroU32,
    pub element: KvCacheElement,
}

impl KvCells {
    pub(crate) fn required_cell_byte_count(&self) -> Option<usize> {
        u64::from(self.tokens_per_page.get())
            .checked_mul(u64::from(self.key_value_head_count.get()))
            .and_then(|elements| elements.checked_mul(u64::from(self.head_dimension.get())))
            .and_then(|page_element_count| {
                u64::from(self.kv_page_count.get().saturating_sub(1))
                    .checked_mul(u64::from(self.elements_per_kv_page.get()))
                    .and_then(|elements| elements.checked_add(page_element_count))
            })
            .and_then(|element_count| {
                u64::try_from(self.element.element_byte_count())
                    .ok()
                    .and_then(|element_byte_count| element_count.checked_mul(element_byte_count))
            })
            .and_then(|byte_count| usize::try_from(byte_count).ok())
    }
}

impl WithoutBuffers for KvCells {
    fn without_buffers(self) -> Self {
        Self {
            key_cells: self.key_cells.without_buffers(),
            value_cells: self.value_cells.without_buffers(),
            element: self.element.without_buffers(),
            ..self
        }
    }
}
