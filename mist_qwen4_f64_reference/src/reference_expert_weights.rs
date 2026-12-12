use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_matrix::ReferenceMatrix;

/// Single `SwiGLU` expert's `gate_proj`, `up_proj`, and `down_proj` matrices in `f64`.
pub struct ReferenceExpertWeights {
    pub gate: ReferenceMatrix,
    pub up: ReferenceMatrix,
    pub down: ReferenceMatrix,
}

impl ReferenceExpertWeights {
    pub fn forward(&self, input: &[f64]) -> Vec<f64> {
        let gate = self.gate.matvec(input);
        let up = self.up.matvec(input);
        let hidden: Vec<f64> = gate
            .into_iter()
            .zip(up)
            .map(|(gate_val, up_val)| Qwen4ReferenceMath::silu(gate_val) * up_val)
            .collect();

        self.down.matvec(&hidden)
    }
}
