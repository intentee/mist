#[must_use]
pub fn checked_region_byte_count(dimensions: &[u32], element_byte_count: usize) -> Option<usize> {
    dimensions
        .iter()
        .try_fold(element_byte_count, |byte_count, &dimension| {
            usize::try_from(dimension)
                .ok()
                .and_then(|dimension| byte_count.checked_mul(dimension))
        })
}

#[cfg(test)]
mod tests {
    use super::checked_region_byte_count;

    #[test]
    fn byte_count_is_the_element_size_times_every_dimension() {
        assert_eq!(checked_region_byte_count(&[3, 5], 2), Some(30));
    }

    #[test]
    fn byte_count_past_usize_is_rejected() {
        assert_eq!(
            checked_region_byte_count(&[u32::MAX, u32::MAX, u32::MAX], 8),
            None
        );
    }
}
