use std::collections::VecDeque;
use std::iter;

#[derive(Clone, Debug, PartialEq)]
pub struct ConvolutionHistory {
    inputs: VecDeque<Vec<f64>>,
}

impl ConvolutionHistory {
    #[must_use]
    pub fn zeroed(kernel_size: usize, channel_count: usize) -> Self {
        Self {
            inputs: iter::repeat_with(|| vec![0.0; channel_count])
                .take(kernel_size)
                .collect(),
        }
    }

    #[must_use]
    pub const fn inputs(&self) -> &VecDeque<Vec<f64>> {
        &self.inputs
    }

    pub fn push(&mut self, input: Vec<f64>) {
        self.inputs.pop_front();
        self.inputs.push_back(input);
    }
}
