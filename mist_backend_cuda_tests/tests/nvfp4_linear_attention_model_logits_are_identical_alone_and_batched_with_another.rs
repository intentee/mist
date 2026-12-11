use mist_backend::backend::Backend;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
use mist_decoder_layout_fixtures::tiny_nvfp4_decoder::tiny_nvfp4_decoder;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[test]
fn nvfp4_linear_attention_model_logits_are_identical_alone_and_batched_with_another() {
    let spec = SyntheticDecoderSpec {
        linear_projection_format: ProjectionFormat::Nvfp4(
            Nvfp4WeightGlobalScaleForm::F32OneElement,
        ),
        ..tiny_nvfp4_decoder()
    };
    let mut alone_backend = tiny_cuda_backend(spec, CudaLogitReadout::Enabled).unwrap();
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
        &mut tiny_cuda_backend(spec, CudaLogitReadout::Enabled).unwrap(),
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
