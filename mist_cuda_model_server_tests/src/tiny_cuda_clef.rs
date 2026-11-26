use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_decision_clef_tests::tiny_clef::TinyClef;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;

#[must_use]
pub fn tiny_cuda_clef() -> TinyClef {
    let tiny_clef = TinyClef::default();

    TinyClef {
        architecture: Qwen3_5Architecture {
            embedding_rows: tiny_clef.architecture.embedding_rows,
            tied_embeddings: tiny_clef.architecture.tied_embeddings,
            ..tiny_cuda_qwen3_5_architecture()
        },
        ..tiny_clef
    }
}
