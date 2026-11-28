use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_contents;
use mist_backend_cuda_tests::tiny_nvfp4_twin::TinyNvfp4Twin;
use mist_backend_cuda_tests::two_sequence_prefill_logits::two_sequence_prefill_logits;

#[test]
fn nvfp4_projections_give_the_logits_of_their_decompressed_bf16_weights() {
    let twin = TinyNvfp4Twin::generate().unwrap();
    let nvfp4_logits = two_sequence_prefill_logits(
        tiny_cuda_backend_of_contents(&twin.nvfp4_architecture, &twin.nvfp4_contents).unwrap(),
    )
    .unwrap();
    let bf16_logits = two_sequence_prefill_logits(
        tiny_cuda_backend_of_contents(&twin.bf16_architecture, &twin.bf16_contents).unwrap(),
    )
    .unwrap();

    assert!(nvfp4_logits.iter().all(|logit| logit.is_finite()));
    assert_eq!(
        nvfp4_logits
            .iter()
            .map(|logit| logit.to_bits())
            .collect::<Vec<u64>>(),
        bf16_logits
            .iter()
            .map(|logit| logit.to_bits())
            .collect::<Vec<u64>>()
    );
}
