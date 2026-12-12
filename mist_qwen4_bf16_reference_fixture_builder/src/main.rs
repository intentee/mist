use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_qwen4_bf16_reference_fixture_builder::benchmark_prompt_spec::BenchmarkPromptSpec;
use mist_qwen4_bf16_reference_fixture_builder::bf16_layer_streaming_evaluator::Bf16LayerStreamingEvaluator;
use mist_qwen4_bf16_reference_fixture_builder::bf16_prompt_reference::Bf16PromptReference;
use mist_qwen4_bf16_reference_fixture_builder::bf16_reference_fixture::Bf16ReferenceFixture;
use mist_qwen4_bf16_reference_fixture_builder::choice_log_probability::ChoiceLogProbability;
use mist_qwen4_checkpoint_schema::constants::BF16_REFERENCE_COMMIT_SHA;
use mist_qwen4_checkpoint_schema::qwen4_bf16_reference_repository_pin::qwen4_bf16_reference_repository_pin;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_fidelity_metrics::top_k_reference_entry::TopKReferenceEntry;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

const TOP_K_COUNT: usize = 64;
const CHOICE_LABELS: [&str; 4] = ["A", "B", "C", "D"];

fn build_prompt_references(
    specs: &[BenchmarkPromptSpec],
    prompt_token_sequences: Vec<Vec<u32>>,
    all_logits: &[Vec<f32>],
    choice_tokens: &[ChoiceToken],
) -> Result<Vec<Bf16PromptReference>, Box<dyn Error>> {
    let mut prompts = Vec::with_capacity(specs.len());
    for ((spec, prompt_token_ids), logits) in
        specs.iter().zip(prompt_token_sequences).zip(all_logits)
    {
        let log_probs = Bf16ReferenceFixture::log_softmax_f64(logits)?;
        let top_k = Bf16ReferenceFixture::extract_top_k_log_probabilities(logits, TOP_K_COUNT)?;
        let top_one_token_id = top_k
            .first()
            .map_or(0, |TopKReferenceEntry { token_id, .. }| *token_id);
        let choice_log_probabilities = if spec.expected_choice.is_some() {
            choice_tokens
                .iter()
                .map(|ChoiceToken { label, token_id }| ChoiceLogProbability {
                    label: label.clone(),
                    token_id: *token_id,
                    log_probability: log_probs
                        .get(*token_id as usize)
                        .copied()
                        .unwrap_or(f64::NEG_INFINITY),
                })
                .collect()
        } else {
            Vec::new()
        };

        prompts.push(Bf16PromptReference {
            prompt_id: spec.prompt_id.to_owned(),
            category: spec.category.to_owned(),
            prompt_token_ids,
            top_one_token_id,
            top_k_log_probabilities: top_k,
            expected_choice: spec.expected_choice.map(str::to_owned),
            choice_log_probabilities,
        });
    }
    Ok(prompts)
}

fn encode_prompt_with_chat_markers(
    OpenedTokenizer {
        model_tokenizer, ..
    }: &OpenedTokenizer,
    prompt_text: &str,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let mut token_ids = Vec::new();
    let markers = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];
    let mut remaining = prompt_text;

    while !remaining.is_empty() {
        let next_marker = markers
            .iter()
            .filter_map(|&marker| remaining.find(marker).map(|pos| (pos, marker)))
            .min_by_key(|&(pos, _)| pos);

        match next_marker {
            Some((0, marker)) => {
                token_ids.push(model_tokenizer.token_id(marker)?);
                remaining = remaining.get(marker.len()..).unwrap_or("");
            }
            Some((pos, _)) => {
                let prefix = remaining.get(..pos).unwrap_or("");
                token_ids.extend(model_tokenizer.encode(prefix)?);
                remaining = remaining.get(pos..).unwrap_or("");
            }
            None => {
                token_ids.extend(model_tokenizer.encode(remaining)?);
                break;
            }
        }
    }

    Ok(token_ids)
}

struct ChoiceToken {
    label: String,
    token_id: u32,
}

fn main() -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let snapshot_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: mist_qwen4_bf16_reference_fixture_builder <bf16-snapshot-dir>")?;
    let pin = qwen4_bf16_reference_repository_pin();
    let tokenizer_path = pin
        .files
        .iter()
        .find_map(
            |CheckpointFile {
                 path_in_checkpoint,
                 role,
             }| {
                matches!(role, CheckpointFileRole::Tokenizer)
                    .then(|| snapshot_dir.join(path_in_checkpoint))
            },
        )
        .ok_or("missing tokenizer file in BF16 repository pin")?;
    let weight_shards: Vec<PathBuf> = pin
        .files
        .iter()
        .filter(|CheckpointFile { role, .. }| matches!(role, CheckpointFileRole::WeightsShard))
        .map(
            |CheckpointFile {
                 path_in_checkpoint, ..
             }| snapshot_dir.join(path_in_checkpoint),
        )
        .collect();
    let tokenizer = OpenedTokenizer::open(&tokenizer_path)?;
    let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &Qwen4CheckpointPrecision::Bf16Reference.tensor_schemas(),
        &weight_shards,
    )?;

    let specs = BenchmarkPromptSpec::canonical_suite();
    let prompt_token_sequences: Vec<Vec<u32>> = specs
        .iter()
        .map(
            |BenchmarkPromptSpec {
                 prompt_text,
                 expected_choice,
                 ..
             }| {
                if expected_choice.is_some() {
                    let question = prompt_text.trim_end_matches("Answer: ").trim_end();
                    let formatted = format!(
                        "<|im_start|>user\nAnswer with only a single letter (A, B, C, or D).\n\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    );
                    encode_prompt_with_chat_markers(&tokenizer, &formatted)
                } else {
                    encode_prompt_with_chat_markers(&tokenizer, prompt_text)
                }
            },
        )
        .collect::<Result<Vec<Vec<u32>>, Box<dyn Error>>>()?;
    let choice_tokens: Vec<ChoiceToken> = CHOICE_LABELS
        .iter()
        .map(|&label| {
            let ids = tokenizer.model_tokenizer.encode(label)?;
            let token_id = ids
                .first()
                .copied()
                .ok_or_else(|| format!("choice label {label} encoded to empty token sequence"))?;
            Ok(ChoiceToken {
                label: label.to_owned(),
                token_id,
            })
        })
        .collect::<Result<Vec<ChoiceToken>, Box<dyn Error>>>()?;

    let device = CudaDevice::open_only_visible()?;
    let kernels = KernelFamilies::load(device)?;
    let evaluator = Bf16LayerStreamingEvaluator::new(
        &kernels,
        &checkpoint,
        Qwen4ModelDimensions::qwen4_35b_a3b(),
    );
    let all_logits = evaluator.evaluate_last_token_logits(&prompt_token_sequences)?;
    let device = kernels.unload()?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;

    let prompts =
        build_prompt_references(specs, prompt_token_sequences, &all_logits, &choice_tokens)?;

    let output_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("qwen4_35b_a3b_bf16_reference.json");
    Bf16ReferenceFixture {
        checkpoint_commit_sha: BF16_REFERENCE_COMMIT_SHA.to_owned(),
        prompts,
    }
    .write_to_path(&output_path)?;

    println!(
        "Built BF16 reference fixture ({} prompts) at {} in {:.2?}",
        specs.len(),
        output_path.display(),
        started.elapsed()
    );
    Ok(())
}
