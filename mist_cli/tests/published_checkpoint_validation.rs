use mist_decision_clef::clef_model_variant::ClefModelVariant;
use mist_decision_kev::kev_backbone::KevBackbone;
use mist_decision_kev::kev_backbone_layout_and_schemas::KevBackboneLayoutAndSchemas;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_lora_adapter_declaration::lora_adapted_decoder::LoraAdaptedDecoder;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture::model_architecture_error::ModelArchitectureError;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_model_variant_decision2_eos_0_8b_bf16::decision2_eos0_8b::Decision2Eos0_8b;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_model_variant_kev_27b::kev27b_nvfp4::Kev27bNvfp4;
use mist_model_variant_openjev_1_1::openjev1_1_fp4::OpenJev1_1Fp4;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

fn tensor_schemas_of(
    architecture: &dyn ModelArchitecture,
) -> Result<ConsumedAndIgnoredTensorSchemas, ModelArchitectureError> {
    architecture
        .decoder_layout_and_tensor_schemas()
        .map(|DecoderLayoutAndTensorSchemas { tensor_schemas, .. }| tensor_schemas)
}

fn assert_validated_tensor_count(
    tensor_schemas: Result<ConsumedAndIgnoredTensorSchemas, ModelArchitectureError>,
    ProvisionedCheckpoint { file_paths, .. }: &ProvisionedCheckpoint,
    role: CheckpointFileRole,
    expected_tensor_count: usize,
) {
    let tensor_count = tensor_schemas.map(|tensor_schemas| {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &tensor_schemas,
            &file_paths.paths_for_role(role),
        )
        .map(|ValidatedSafetensorsCheckpoint { tensors, .. }| tensors.len())
    });

    assert!(
        matches!(&tensor_count, Ok(Ok(count)) if *count == expected_tensor_count),
        "{tensor_count:?}"
    );
}

#[model_trial(models = [ClefFlash], fixture = Checkpoint)]
fn published_clef_flash_backbone_validates_against_the_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        tensor_schemas_of(ClefFlash::default().backbone_architecture()),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        427,
    );
}

#[model_trial(models = [ClefFlash], fixture = Checkpoint)]
fn published_clef_flash_head_validates_against_its_layout(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        Ok(ClefFlash::default().head_layout().tensor_schemas()),
        provisioned_checkpoint,
        CheckpointFileRole::DecisionHead,
        122,
    );
}

#[model_trial(models = [Decision2Eos0_8b], fixture = Checkpoint)]
fn published_eos_backbone_validates_against_the_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        tensor_schemas_of(&Decision2Eos0_8b::default().architecture),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        320,
    );
}

#[model_trial(models = [Decision2Eos0_8b], fixture = Checkpoint)]
fn published_eos_head_validates_against_its_layout(provisioned_checkpoint: &ProvisionedCheckpoint) {
    assert_validated_tensor_count(
        Ok(Decision2Eos0_8b::default().head_layout.tensor_schemas()),
        provisioned_checkpoint,
        CheckpointFileRole::DecisionHead,
        10,
    );
}

#[model_trial(models = [Decision2Kai0_6b], fixture = Checkpoint)]
fn published_kai_backbone_validates_against_the_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        tensor_schemas_of(&Decision2Kai0_6b::default().architecture),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        310,
    );
}

#[model_trial(models = [Decision2Kai0_6b], fixture = Checkpoint)]
fn published_kai_head_validates_against_its_layout(provisioned_checkpoint: &ProvisionedCheckpoint) {
    assert_validated_tensor_count(
        Ok(Decision2Kai0_6b::default().head_layout.tensor_schemas()),
        provisioned_checkpoint,
        CheckpointFileRole::DecisionHead,
        10,
    );
}

#[model_trial(models = [Kev0_8b], fixture = Checkpoint)]
fn published_kev_adapter_validates_against_its_layout(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    let kev = Kev0_8b::default();
    let backbone = kev.backbone();

    assert!(
        matches!(backbone, KevBackbone::LoraAdapted { .. }),
        "{backbone:?}"
    );

    if let KevBackbone::LoraAdapted {
        base_architecture,
        lora_layout,
    } = backbone
    {
        let kev_backbone_layout_and_schemas =
            KevBackboneLayoutAndSchemas::new(base_architecture, lora_layout);

        assert!(
            kev_backbone_layout_and_schemas.is_ok(),
            "{kev_backbone_layout_and_schemas:?}"
        );

        if let Ok(KevBackboneLayoutAndSchemas {
            adapted_decoder_layout,
            ..
        }) = kev_backbone_layout_and_schemas
        {
            assert_validated_tensor_count(
                Ok(LoraAdaptedDecoder {
                    lora_adapter_layout: lora_layout,
                    adapted_decoder_layout: &adapted_decoder_layout,
                }
                .adapter_tensor_schemas()),
                provisioned_checkpoint,
                CheckpointFileRole::LoraAdapterShard,
                372,
            );
        }
    }
}

#[model_trial(models = [Kev0_8b], fixture = Checkpoint)]
fn published_kev_base_checkpoint_validates_against_the_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        tensor_schemas_of(&Kev0_8b::default().architecture),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        320,
    );
}

#[model_trial(models = [Kev27bNvfp4], fixture = Checkpoint)]
fn published_kev_27b_full_weight_backbone_validates_against_the_source_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    let kev = Kev27bNvfp4::default();
    let backbone = kev.backbone();

    assert!(matches!(backbone, KevBackbone::FullWeights), "{backbone:?}");
    assert_validated_tensor_count(
        tensor_schemas_of(&kev.source_architecture),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        850,
    );
}

#[model_trial(models = [OpenJev1_1Fp4], fixture = Checkpoint)]
fn published_openjev_1_1_fp4_shards_validate_against_the_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        tensor_schemas_of(OpenJev1_1Fp4::default().architecture()),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        1_587,
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn published_qwen3_5_0_8b_shards_validate_against_the_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        tensor_schemas_of(Qwen3_5_0_8b::default().architecture()),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        320,
    );
}

#[model_trial(models = [Qwen3_6_35bA3b], fixture = Checkpoint)]
fn published_qwen3_6_35b_a3b_shard_validates_against_the_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        tensor_schemas_of(Qwen3_6_35bA3b::default().architecture()),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        123_973,
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn published_qwen3_8_27b_shards_validate_against_the_architecture(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_validated_tensor_count(
        tensor_schemas_of(Qwen3_8_27b::default().architecture()),
        provisioned_checkpoint,
        CheckpointFileRole::WeightsShard,
        1_619,
    );
}
