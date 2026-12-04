use std::num::NonZeroUsize;

use crate::quantized_weight::QuantizedWeight;
use crate::weight_element_format::WeightElementFormat;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightQuantizationGrid<'scales> {
    pub group_scales: &'scales [f32],
    pub scales_per_row: NonZeroUsize,
    pub columns_per_scale: NonZeroUsize,
    pub element_format: WeightElementFormat,
}

impl WeightQuantizationGrid<'_> {
    #[must_use]
    pub fn quantized(&self, row: usize, column: usize, value: f32) -> Option<QuantizedWeight> {
        let scale_in_row = column / self.columns_per_scale;

        (scale_in_row < self.scales_per_row.get())
            .then(|| row.checked_mul(self.scales_per_row.get()))
            .flatten()
            .and_then(|first_scale_of_row| first_scale_of_row.checked_add(scale_in_row))
            .and_then(|scale_index| self.group_scales.get(scale_index))
            .and_then(|&element_scale| {
                self.element_format
                    .nearest_element(value / element_scale)
                    .map(
                        |QuantizedWeight {
                             code,
                             dequantized_value,
                         }| QuantizedWeight {
                            code,
                            dequantized_value: dequantized_value * element_scale,
                        },
                    )
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::WeightQuantizationGrid;
    use crate::quantized_weight::QuantizedWeight;
    use crate::weight_element_format::WeightElementFormat;

    fn two_rows_of_two_scales(
        element_format: WeightElementFormat,
    ) -> WeightQuantizationGrid<'static> {
        WeightQuantizationGrid {
            group_scales: &[0.5, 2.0, 4.0, 8.0],
            scales_per_row: NonZeroUsize::new(2).unwrap(),
            columns_per_scale: NonZeroUsize::new(16).unwrap(),
            element_format,
        }
    }

    #[test]
    fn e2m1_weight_takes_the_scale_of_its_row_and_column_block() {
        assert_eq!(
            two_rows_of_two_scales(WeightElementFormat::E2m1).quantized(1, 17, -10.0),
            Some(QuantizedWeight {
                code: 0xA,
                dequantized_value: -8.0
            })
        );
    }

    #[test]
    fn fp8_e4m3_weight_is_its_nearest_code_times_the_scale() {
        assert_eq!(
            two_rows_of_two_scales(WeightElementFormat::Fp8E4m3).quantized(0, 15, 0.3),
            Some(QuantizedWeight {
                code: 0x32,
                dequantized_value: 0.3125
            })
        );
    }

    #[test]
    fn column_beyond_the_row_has_no_weight() {
        assert_eq!(
            two_rows_of_two_scales(WeightElementFormat::E2m1).quantized(0, 32, 1.0),
            None
        );
    }

    #[test]
    fn row_beyond_the_scales_has_no_weight() {
        assert_eq!(
            two_rows_of_two_scales(WeightElementFormat::E2m1).quantized(2, 0, 1.0),
            None
        );
    }
}
