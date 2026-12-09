use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_checkpoint_provenance_declaration::quantized_model_checkpoint::QuantizedModelCheckpoint;
use mist_decision_decision2::decision2_head_layout::Decision2HeadLayout;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_decision_decision2::decision2_prompt_format::Decision2PromptFormat;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_kev_suites_pinned_dataset::kev_suites_pin::kev_suites_pin;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_decision2_eos_0_8b_bf16::decision2_eos0_8b::Decision2Eos0_8b;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[derive(Clone, Debug)]
pub struct Decision2Eos0_8bNvfp4 {
    pub served_model_id: &'static str,
    pub source: Decision2Eos0_8b,
    pub architecture: Qwen3_5Architecture,
}

impl Default for Decision2Eos0_8bNvfp4 {
    fn default() -> Self {
        let source = Decision2Eos0_8b::default();
        let source_architecture = source.architecture;

        Self {
            served_model_id: "decision-2.0-eos-0.8b-nvfp4",
            architecture: Qwen3_5Architecture {
                mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                    intermediate_size: 3_584,
                    formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Nvfp4(
                        Nvfp4WeightGlobalScaleForm::F32OneElement,
                    )),
                }),
                checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                    projection_formats: Qwen3_5ProjectionFormats {
                        full_attention: ProjectionFormat::Fp8E4m3PerOutputChannel,
                        linear_attention: ProjectionFormat::Fp8E4m3PerOutputChannel,
                        linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
                    },
                    ..source_architecture.checkpoint_weight_dtypes
                },
                runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
                    kv_cache: Qwen3_5KvCacheFormat::Fp8E4m3WithStaticScales {
                        scale_dtype: &Bf16Dtype,
                    },
                    ..source_architecture.runtime_cache_dtypes
                },
                ..source_architecture
            },
            source,
        }
    }
}

impl Decision2ModelVariant for Decision2Eos0_8bNvfp4 {
    fn head_layout(&self) -> &Decision2HeadLayout {
        self.source.head_layout()
    }

    fn prompt_format(&self) -> &Decision2PromptFormat {
        self.source.prompt_format()
    }

    fn readout_temperature(&self) -> f64 {
        self.source.readout_temperature()
    }
}

impl ModelVariant for Decision2Eos0_8bNvfp4 {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Quantized(QuantizedModelCheckpoint {
            source_pins: vec![self.source.checkpoint_pin.clone()],
            source_architecture: &self.source.architecture,
            records_pin: kev_suites_pin(),
            files: vec![
                CheckpointFile {
                    path_in_checkpoint: "model.safetensors",
                    role: CheckpointFileRole::WeightsShard,
                },
                CheckpointFile {
                    path_in_checkpoint: "decision_head.safetensors",
                    role: CheckpointFileRole::DecisionHead,
                },
                CheckpointFile {
                    path_in_checkpoint: "tokenizer.json",
                    role: CheckpointFileRole::Tokenizer,
                },
            ],
        })
    }

    fn max_context_tokens(&self) -> u64 {
        self.source.max_context_tokens()
    }

    fn served_model_id(&self) -> &'static str {
        self.served_model_id
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
