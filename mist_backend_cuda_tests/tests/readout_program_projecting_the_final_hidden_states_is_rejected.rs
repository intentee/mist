use std::num::NonZeroU32;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::cuda_backend_tests_error::CudaBackendTestsError;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_decision_head_launch_plan::cuda_hidden_state_readout_launches_error::CudaHiddenStateReadoutLaunchesError;
use mist_decision_head_program_ir::readout_affine::ReadoutAffine;
use mist_decision_head_program_ir::readout_bias::ReadoutBias;
use mist_decision_head_program_ir::readout_instruction::ReadoutInstruction;
use mist_decision_head_program_ir::readout_operation::ReadoutOperation;
use mist_decision_head_program_ir::readout_plane::ReadoutPlane;
use mist_decision_head_program_ir::readout_plane_disposition::ReadoutPlaneDisposition;
use mist_decision_head_program_ir::readout_program::ReadoutProgram;
use mist_decision_head_program_ir::readout_tensor_rows::ReadoutTensorRows;
use mist_model_architecture_qwen3_5::qwen3_5_layer_stack::Qwen3_5LayerStack;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;

#[test]
fn readout_program_projecting_the_final_hidden_states_is_rejected() {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let hidden_width = NonZeroU32::new(8).unwrap();
    let readout_program = ReadoutProgram::new(
        hidden_width,
        vec![ReadoutInstruction {
            operation: ReadoutOperation::Affine(ReadoutAffine {
                input: ReadoutPlane::FinalHiddenStates,
                input_width: hidden_width,
                weight: ReadoutTensorRows {
                    tensor_name: Qwen3_5TensorName::Layer {
                        stack: Qwen3_5LayerStack::LanguageModel,
                        layer_index: 0,
                        tensor: Qwen3_5LayerTensor::MlpGateProj,
                    }
                    .checkpoint_name(&architecture.checkpoint_layout),
                    first_row: 0,
                    row_count: NonZeroU32::new(16).unwrap(),
                },
                bias: ReadoutBias::Zero,
            }),
            disposition: ReadoutPlaneDisposition::Returned,
        }],
    )
    .unwrap();

    assert!(matches!(
        tiny_cuda_backend(
            &architecture,
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::Program(readout_program),
        ),
        Err(CudaBackendTestsError::BackendNotLoaded(
            CudaBackendError::HiddenStateReadoutLaunchesNotBuilt(
                CudaHiddenStateReadoutLaunchesError::AffineOfFinalHiddenStateUnsupported {
                    instruction_index: 0
                }
            )
        ))
    ));
}
