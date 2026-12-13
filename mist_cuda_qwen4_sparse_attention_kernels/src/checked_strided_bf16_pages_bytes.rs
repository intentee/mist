use std::num::NonZeroU32;

pub fn checked_strided_bf16_pages_bytes(
    page_count: NonZeroU32,
    page_stride_elements: NonZeroU32,
    page_elements: u32,
) -> Option<usize> {
    (page_stride_elements.get() >= page_elements)
        .then(|| {
            usize::try_from(page_count.get().saturating_sub(1))
                .ok()
                .and_then(|prior_pages| {
                    usize::try_from(page_stride_elements.get())
                        .ok()
                        .and_then(|stride| prior_pages.checked_mul(stride))
                })
                .and_then(|prior_elements| {
                    usize::try_from(page_elements)
                        .ok()
                        .and_then(|elements| prior_elements.checked_add(elements))
                })
                .and_then(|total_elements| total_elements.checked_mul(size_of::<u16>()))
        })
        .flatten()
}
