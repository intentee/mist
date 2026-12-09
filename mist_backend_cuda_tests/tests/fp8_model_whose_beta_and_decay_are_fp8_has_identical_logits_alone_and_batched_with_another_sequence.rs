use mist_backend::backend::Backend;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[test]
fn fp8_model_whose_beta_and_decay_are_fp8_has_identical_logits_alone_and_batched_with_another_sequence()
 {
    let tiny_fp8 = tiny_fp8_qwen3_5_architecture();
    let architecture = Qwen3_5Architecture {
        checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
            projection_formats: Qwen3_5ProjectionFormats {
                linear_attention_decay_and_beta: ProjectionFormat::Fp8E4m3PerOutputChannel,
                ..tiny_fp8.checkpoint_weight_dtypes.projection_formats
            },
            ..tiny_fp8.checkpoint_weight_dtypes
        },
        ..tiny_fp8
    };
    let mut alone_backend = tiny_cuda_backend(
        &architecture,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let profile = alone_backend.profile();
    let alone = step_vectors(
        &mut alone_backend,
        vec![prefill_sequence(
            0,
            vec![0],
            tiny_recurrent_state_pages(&profile, 0).unwrap(),
            vec![3, 7, 11, 2, 5],
        )],
    )
    .unwrap();
    alone_backend.close().unwrap();
    let batched = step_vectors(
        &mut tiny_cuda_backend(
            &architecture,
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
        )
        .unwrap(),
        vec![
            prefill_sequence(
                2,
                vec![5],
                tiny_recurrent_state_pages(&profile, 2).unwrap(),
                vec![9, 1, 4],
            ),
            prefill_sequence(
                0,
                vec![0],
                tiny_recurrent_state_pages(&profile, 0).unwrap(),
                vec![3, 7, 11, 2, 5],
            ),
        ],
    )
    .unwrap();

    assert_eq!(batched.get(1), alone.first());
}
