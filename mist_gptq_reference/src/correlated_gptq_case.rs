use std::num::NonZeroUsize;

use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

use crate::constants::SAMPLE_NOISE_TO_SHARED_COMPONENT_RATIO;

#[derive(Clone, Debug)]
pub struct CorrelatedGptqCase {
    pub weights: Vec<f32>,
    pub samples: Vec<f32>,
    pub hessian: Vec<f32>,
    pub column_count: NonZeroUsize,
}

impl CorrelatedGptqCase {
    #[must_use]
    pub fn generated(
        seed: u64,
        row_count: usize,
        column_count: NonZeroUsize,
        sample_count: usize,
    ) -> Self {
        let mut generator = SplitMix64::new(seed);
        let samples: Vec<f32> = (0..sample_count)
            .flat_map(|_| {
                let shared = generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive();

                (0..column_count.get())
                    .map(|_| {
                        SAMPLE_NOISE_TO_SHARED_COMPONENT_RATIO.mul_add(
                            generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive(),
                            shared,
                        )
                    })
                    .collect::<Vec<f32>>()
            })
            .collect();
        let hessian = samples.chunks_exact(column_count.get()).fold(
            vec![0.0_f32; column_count.get().saturating_mul(column_count.get())],
            |hessian, sample| {
                hessian
                    .into_iter()
                    .zip(sample.iter().flat_map(|&row_value| {
                        sample
                            .iter()
                            .map(move |&column_value| row_value * column_value)
                    }))
                    .map(|(sum, product)| sum + product)
                    .collect()
            },
        );

        Self {
            weights: (0..row_count.saturating_mul(column_count.get()))
                .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
                .collect(),
            samples,
            hessian,
            column_count,
        }
    }
}
