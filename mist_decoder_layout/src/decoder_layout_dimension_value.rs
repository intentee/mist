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
    pub fn layout_width(self) -> Result<NonZeroU32, DecoderLayoutError> {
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
    pub fn layout_widths<const DIMENSION_COUNT: usize>(
        values: [Self; DIMENSION_COUNT],
    ) -> Result<[NonZeroU32; DIMENSION_COUNT], DecoderLayoutError> {
        let mut widths = [NonZeroU32::MIN; DIMENSION_COUNT];

        values
            .into_iter()
            .zip(widths.iter_mut())
            .try_for_each(|(value, width)| {
                value.layout_width().map(|layout_width| {
                    *width = layout_width;
                })
            })
            .map(|()| widths)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::DecoderLayoutDimensionValue;
    use crate::decoder_layout_dimension::DecoderLayoutDimension;
    use crate::decoder_layout_error::DecoderLayoutError;

    #[test]
    fn values_within_u32_become_their_widths_in_order() {
        assert_eq!(
            DecoderLayoutDimensionValue::layout_widths([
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
            DecoderLayoutDimensionValue::layout_widths([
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
            .layout_width(),
            Err(DecoderLayoutError::DimensionPastU32 {
                dimension: DecoderLayoutDimension::EmbeddingRows,
                value: 4_294_967_296
            })
        ));
    }
}
