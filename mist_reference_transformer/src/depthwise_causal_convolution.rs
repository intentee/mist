use crate::convolution_history::ConvolutionHistory;

#[derive(Clone, Debug, PartialEq)]
pub struct DepthwiseCausalConvolution {
    taps: Vec<Vec<f64>>,
}

impl DepthwiseCausalConvolution {
    #[must_use]
    pub fn from_channel_kernels(kernel_values: &[f64], kernel_size: usize) -> Self {
        let mut taps = vec![Vec::new(); kernel_size];

        kernel_values.chunks_exact(kernel_size).for_each(|kernel| {
            taps.iter_mut()
                .zip(kernel)
                .for_each(|(tap, weight)| tap.push(*weight));
        });

        Self { taps }
    }

    #[must_use]
    pub fn convolve_next_input(&self, history: &mut ConvolutionHistory, input: &[f64]) -> Vec<f64> {
        history.push(input.to_vec());

        self.taps.iter().zip(history.inputs()).fold(
            vec![0.0; input.len()],
            |sums, (tap, inputs)| {
                sums.iter()
                    .zip(tap)
                    .zip(inputs)
                    .map(|((sum, weight), value)| weight.mul_add(*value, *sum))
                    .collect()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::DepthwiseCausalConvolution;
    use crate::convolution_history::ConvolutionHistory;

    #[test]
    fn output_is_the_tap_weighted_sum_of_the_newest_inputs() {
        let convolution = DepthwiseCausalConvolution::from_channel_kernels(&[1.0, 2.0, 3.0], 3);
        let mut history = ConvolutionHistory::zeroed(3, 1);

        assert_eq!(
            [
                convolution.convolve_next_input(&mut history, &[1.0]),
                convolution.convolve_next_input(&mut history, &[10.0]),
            ],
            [vec![3.0], vec![32.0]]
        );
    }
}
