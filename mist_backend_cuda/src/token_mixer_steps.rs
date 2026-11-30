use mist_cuda_memory_layout::projection_input_quantization::ProjectionInputQuantization;

use crate::cuda_backend_error::CudaBackendError;
use crate::projection_input::ProjectionInput;

pub struct TokenMixerSteps<'steps, TTokenMixer> {
    pub input_quantization: &'steps dyn Fn(&TTokenMixer) -> ProjectionInputQuantization,
    pub mix_tokens:
        &'steps dyn Fn(&TTokenMixer, ProjectionInput<'_>) -> Result<(), CudaBackendError>,
}
