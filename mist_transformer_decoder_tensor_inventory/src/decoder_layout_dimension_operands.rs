use crate::decoder_layout_dimension::DecoderLayoutDimension;
use crate::decoder_layout_error::DecoderLayoutError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderLayoutDimensionOperands {
    pub dimension: DecoderLayoutDimension,
    pub left: u64,
    pub right: u64,
}

impl DecoderLayoutDimensionOperands {
    /// # Errors
    ///
    /// Returns [`DecoderLayoutError::DimensionPastU64`] naming the dimension when the product overflows.
    pub const fn checked_product(self) -> Result<u64, DecoderLayoutError> {
        match self.left.checked_mul(self.right) {
            Some(product) => Ok(product),
            None => Err(DecoderLayoutError::DimensionPastU64 {
                dimension: self.dimension,
            }),
        }
    }

    /// # Errors
    ///
    /// Returns [`DecoderLayoutError::DimensionPastU64`] naming the dimension when the sum overflows.
    pub const fn checked_sum(self) -> Result<u64, DecoderLayoutError> {
        match self.left.checked_add(self.right) {
            Some(sum) => Ok(sum),
            None => Err(DecoderLayoutError::DimensionPastU64 {
                dimension: self.dimension,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DecoderLayoutDimensionOperands;
    use crate::decoder_layout_dimension::DecoderLayoutDimension;
    use crate::decoder_layout_error::DecoderLayoutError;

    #[test]
    fn product_and_sum_within_u64_return_their_values() {
        let operands = DecoderLayoutDimensionOperands {
            dimension: DecoderLayoutDimension::QueryWidth,
            left: 3,
            right: 4,
        };

        assert_eq!(operands.checked_product().unwrap(), 12);
        assert_eq!(operands.checked_sum().unwrap(), 7);
    }

    #[test]
    fn product_past_u64_names_its_dimension() {
        assert!(matches!(
            DecoderLayoutDimensionOperands {
                dimension: DecoderLayoutDimension::QueryWidth,
                left: u64::MAX,
                right: 2,
            }
            .checked_product(),
            Err(DecoderLayoutError::DimensionPastU64 {
                dimension: DecoderLayoutDimension::QueryWidth
            })
        ));
    }

    #[test]
    fn sum_past_u64_names_its_dimension() {
        assert!(matches!(
            DecoderLayoutDimensionOperands {
                dimension: DecoderLayoutDimension::ConvolutionChannels,
                left: u64::MAX,
                right: 1,
            }
            .checked_sum(),
            Err(DecoderLayoutError::DimensionPastU64 {
                dimension: DecoderLayoutDimension::ConvolutionChannels
            })
        ));
    }
}
