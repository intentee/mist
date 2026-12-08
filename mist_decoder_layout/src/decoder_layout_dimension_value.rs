use std::num::NonZeroU32;

use crate::decoder_layout_dimension::DecoderLayoutDimension;
use crate::decoder_layout_error::DecoderLayoutError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderLayoutDimensionValue {
    pub dimension: DecoderLayoutDimension,
    pub value: u64,
}

impl DecoderLayoutDimensionValue {
    /// # Errors
    ///
    /// Returns [`DecoderLayoutError::DimensionPastU32`] or [`DecoderLayoutError::DimensionZero`] for a value a layout cannot hold.
    pub fn non_zero_u32(self) -> Result<NonZeroU32, DecoderLayoutError> {
        let Self { dimension, value } = self;

        u32::try_from(value)
            .ok()
            .ok_or(DecoderLayoutError::DimensionPastU32 { dimension, value })
            .and_then(|value| {
                NonZeroU32::new(value).ok_or(DecoderLayoutError::DimensionZero { dimension })
            })
    }

    /// # Errors
    ///
    /// Returns the [`DecoderLayoutError`] of the first value a layout cannot hold.
    pub fn non_zero_u32s<const DIMENSION_COUNT: usize>(
        values: [Self; DIMENSION_COUNT],
    ) -> Result<[NonZeroU32; DIMENSION_COUNT], DecoderLayoutError> {
        let mut non_zero_u32s = [NonZeroU32::MIN; DIMENSION_COUNT];

        values
            .into_iter()
            .zip(non_zero_u32s.iter_mut())
            .try_for_each(|(value, non_zero_u32)| {
                value.non_zero_u32().map(|converted| {
                    *non_zero_u32 = converted;
                })
            })
            .map(|()| non_zero_u32s)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::DecoderLayoutDimensionValue;
    use crate::decoder_layout_dimension::DecoderLayoutDimension;
    use crate::decoder_layout_error::DecoderLayoutError;

    #[test]
    fn values_within_u32_become_non_zero_u32s_in_order() {
        assert_eq!(
            DecoderLayoutDimensionValue::non_zero_u32s([
                DecoderLayoutDimensionValue {
                    dimension: DecoderLayoutDimension::HiddenWidth,
                    value: 1_024,
                },
                DecoderLayoutDimensionValue {
                    dimension: DecoderLayoutDimension::HeadDimension,
                    value: 1,
                },
            ])
            .ok(),
            NonZeroU32::new(1_024)
                .zip(NonZeroU32::new(1))
                .map(<[NonZeroU32; 2]>::from)
        );
    }

    #[test]
    fn zero_value_names_its_dimension() {
        assert!(matches!(
            DecoderLayoutDimensionValue::non_zero_u32s([
                DecoderLayoutDimensionValue {
                    dimension: DecoderLayoutDimension::HiddenWidth,
                    value: 1_024,
                },
                DecoderLayoutDimensionValue {
                    dimension: DecoderLayoutDimension::QueryHeads,
                    value: 0,
                },
            ]),
            Err(DecoderLayoutError::DimensionZero {
                dimension: DecoderLayoutDimension::QueryHeads
            })
        ));
    }

    #[test]
    fn value_past_u32_names_its_dimension_and_value() {
        assert!(matches!(
            DecoderLayoutDimensionValue {
                dimension: DecoderLayoutDimension::EmbeddingRows,
                value: 1 << 32,
            }
            .non_zero_u32(),
            Err(DecoderLayoutError::DimensionPastU32 {
                dimension: DecoderLayoutDimension::EmbeddingRows,
                value: 4_294_967_296
            })
        ));
    }
}
