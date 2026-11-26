use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;

#[test]
fn sequence_logits_are_identical_alone_and_batched_with_another() {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let mut alone_backend = tiny_cuda_backend(&architecture, 8, 3).unwrap();
    let alone = step_vectors(
        &mut alone_backend,
        vec![prefill_sequence(0, vec![0], vec![3, 7, 11, 2, 5])],
    )
    .unwrap();
    alone_backend.close().unwrap();
    let batched = step_vectors(
        &mut tiny_cuda_backend(&architecture, 8, 3).unwrap(),
        vec![
            prefill_sequence(2, vec![5], vec![9, 1, 4]),
            prefill_sequence(0, vec![0], vec![3, 7, 11, 2, 5]),
        ],
    )
    .unwrap();

    assert_eq!(batched.get(1), alone.first());
}
