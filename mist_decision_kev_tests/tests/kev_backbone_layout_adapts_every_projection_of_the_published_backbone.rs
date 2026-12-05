use mist_decision_kev::kev_backbone_layout_and_schemas::KevBackboneLayoutAndSchemas;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_weights::ProjectionWeights;
use mist_decoder_layout::unquantized_projection_weights::UnquantizedProjectionWeights;
use mist_lora_adapter::lora_adapted_decoder::LoraAdaptedDecoder;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;

#[test]
fn kev_backbone_layout_adapts_every_projection_of_the_published_backbone() {
    let kev = Kev0_8b::default();
    let KevBackboneLayoutAndSchemas {
        adapted_decoder_layout,
        ..
    } = KevBackboneLayoutAndSchemas::new(&kev.architecture, &kev.lora_layout).unwrap();
    let projections = adapted_decoder_layout.projections();

    assert_eq!(
        [
            projections.len(),
            projections
                .iter()
                .filter(|projection| {
                    matches!(
                        projection.weights,
                        ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                            adaptation: ProjectionAdaptation::LowRank(_),
                            ..
                        })
                    )
                })
                .count(),
            LoraAdaptedDecoder {
                lora_adapter_layout: &kev.lora_layout,
                adapted_decoder_layout: &adapted_decoder_layout,
            }
            .adapter_tensor_schemas()
            .consumed
            .entries
            .len()
        ],
        [186, 186, 372]
    );
}
