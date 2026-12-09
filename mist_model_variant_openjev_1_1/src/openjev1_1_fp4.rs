use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_decision_openjev::openjev_calibration::OpenJevCalibration;
use mist_decision_openjev::openjev_model_variant::OpenJevModelVariant;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_8_27b::constants::QWEN3_8_27B_MLP_INTERMEDIATE_SIZE;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[derive(Clone, Copy, Debug)]
pub struct OpenJev1_1Fp4 {
    pub architecture: Qwen3_5Architecture,
}

impl Default for OpenJev1_1Fp4 {
    /// The `text_config` and `vision_config` of the published `config.json` of `openjev/OpenJev-1.1-FP4` at `ad43ef86` equal those of `RedHatAI/Qwen3.8-27B-NVFP4`, and its `quantization_config` keeps the MLPs of layers 56–63 in FP8. Its shards store each NVFP4 weight global scale as one F32 element and hold no `k_scale` or `v_scale`, and its `kv_cache_scheme` is null, so the KV cache is BF16.
    fn default() -> Self {
        let qwen3_8_27b = Qwen3_8_27b::default().architecture;

        Self {
            architecture: Qwen3_5Architecture {
                mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                    intermediate_size: QWEN3_8_27B_MLP_INTERMEDIATE_SIZE,
                    formats: Qwen3_5MlpProjectionFormats::ChangingAtLayer {
                        first_format: ProjectionFormat::Nvfp4(
                            Nvfp4WeightGlobalScaleForm::F32OneElement,
                        ),
                        first_layer_of_second_format: 56,
                        second_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
                    },
                }),
                runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
                    kv_cache: Qwen3_5KvCacheFormat::Bf16,
                    ..qwen3_8_27b.runtime_cache_dtypes
                },
                ..qwen3_8_27b
            },
        }
    }
}

impl OpenJev1_1Fp4 {
    #[must_use]
    pub fn checkpoint_pin() -> HuggingFaceRepositoryPin {
        HuggingFaceRepositoryPin {
            repository_kind: HuggingFaceRepositoryKind::Model,
            owner: "openjev",
            repository_name: "OpenJev-1.1-FP4",
            commit_sha: "ad43ef86087025b438db718c90b99bc342f6dcf5",
            files: [
                "model-00001-of-00005.safetensors",
                "model-00002-of-00005.safetensors",
                "model-00003-of-00005.safetensors",
                "model-00004-of-00005.safetensors",
                "model-00005-of-00005.safetensors",
            ]
            .map(|path_in_checkpoint| CheckpointFile {
                path_in_checkpoint,
                role: CheckpointFileRole::WeightsShard,
            })
            .into_iter()
            .chain([CheckpointFile {
                path_in_checkpoint: "tokenizer.json",
                role: CheckpointFileRole::Tokenizer,
            }])
            .collect(),
        }
    }
}

impl OpenJevModelVariant for OpenJev1_1Fp4 {
    /// The served values of `READOUT_T`, `READOUT_NOUL_T` and `READOUT_NOUL_BIAS` in `helper/SERVE.md:60-62` of `openjev/OpenJev-1.1-FP4` at `ad43ef86`, and the yes probability clamp of `helper/shim.py:273`.
    fn calibration(&self) -> OpenJevCalibration {
        OpenJevCalibration {
            readout_temperature: 0.85,
            yes_or_no_slope: 1.829_074,
            yes_or_no_bias: 0.0,
            min_yes_or_no_probability: 1e-4,
        }
    }
}

impl ModelVariant for OpenJev1_1Fp4 {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Published(vec![Self::checkpoint_pin()])
    }

    /// The prompt limit of the model card, `--max-model-len 16384` in `helper/SERVE.md:29,47` of `openjev/OpenJev-1.1-FP4` at `ad43ef86`.
    fn max_context_tokens(&self) -> u64 {
        16_384
    }

    fn served_model_id(&self) -> &'static str {
        "openjev-1.1-fp4"
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
