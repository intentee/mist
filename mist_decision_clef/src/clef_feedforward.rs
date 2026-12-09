use mist_f64_affine_layer::affine_map::AffineMap;
use mist_f64_vector_math::exact_gelu::exact_gelu;

pub struct ClefFeedforward {
    pub input: AffineMap,
    pub output: AffineMap,
}

impl ClefFeedforward {
    pub fn apply(&self, vector: &[f64]) -> Vec<f64> {
        let activated: Vec<f64> = self
            .input
            .apply(vector)
            .into_iter()
            .map(exact_gelu)
            .collect();

        self.output.apply(&activated)
    }
}
