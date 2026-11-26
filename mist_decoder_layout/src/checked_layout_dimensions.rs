use std::num::NonZeroU32;

#[must_use]
pub fn checked_layout_dimensions<const DIMENSION_COUNT: usize>(
    dimensions: [Option<u64>; DIMENSION_COUNT],
) -> Option<[NonZeroU32; DIMENSION_COUNT]> {
    dimensions
        .into_iter()
        .map(|dimension| {
            dimension
                .and_then(|value| u32::try_from(value).ok())
                .and_then(NonZeroU32::new)
        })
        .collect::<Option<Vec<NonZeroU32>>>()
        .and_then(|converted| <[NonZeroU32; DIMENSION_COUNT]>::try_from(converted).ok())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::checked_layout_dimensions;

    #[test]
    fn dimensions_within_u32_are_kept() {
        assert_eq!(
            checked_layout_dimensions([Some(1024), Some(1)]),
            NonZeroU32::new(1024)
                .zip(NonZeroU32::new(1))
                .map(<[NonZeroU32; 2]>::from)
        );
    }

    #[test]
    fn absent_dimension_is_rejected() {
        assert_eq!(checked_layout_dimensions([Some(1024), None]), None);
    }

    #[test]
    fn zero_dimension_is_rejected() {
        assert_eq!(checked_layout_dimensions([Some(0)]), None);
    }

    #[test]
    fn dimension_past_u32_is_rejected() {
        assert_eq!(checked_layout_dimensions([Some(1 << 32)]), None);
    }
}
