use mist_backend::backend::Backend;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_contents;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

#[test]
fn mixture_of_experts_logits_are_identical_alone_and_batched_with_another() {
    let architecture = tiny_qwen3_5_moe_architecture();
    let contents = SyntheticSafetensorsShard { seed: 1 }
        .generate_contents(&architecture)
        .unwrap();
    let mut alone_backend = tiny_cuda_backend_of_contents(&architecture, &contents).unwrap();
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

    let mut batched_backend = tiny_cuda_backend_of_contents(&architecture, &contents).unwrap();
    let batched = step_vectors(
        &mut batched_backend,
        vec![
            prefill_sequence(
                2,
                vec![5],
                tiny_recurrent_state_pages(&profile, 2).unwrap(),
                vec![9, 1, 4, 30, 17, 8, 6],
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

    batched_backend.close().unwrap();

    assert!(
        alone
            .iter()
            .flatten()
            .flatten()
            .all(|logit| logit.is_finite())
    );
    assert_eq!(batched.get(1), alone.first());
}
