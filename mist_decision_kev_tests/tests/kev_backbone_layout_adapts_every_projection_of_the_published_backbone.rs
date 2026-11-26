use mist_decision_kev::kev_backbone_layout::KevBackboneLayout;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;

#[test]
fn kev_backbone_layout_adapts_every_projection_of_the_published_backbone() {
    let KevBackboneLayout {
        lora_adapter_layout,
        decoder_layout,
    } = KevBackboneLayout::of_variant(&Kev0_8b::default()).unwrap();
    let mut projection_count = 0_usize;
    let mut adapted_projection_count = 0_usize;

    drop(decoder_layout.map_projections(&mut |projection| {
        projection_count += 1;

        if matches!(projection.adaptation, ProjectionAdaptation::LowRank(_)) {
            adapted_projection_count += 1;
        }

        projection
    }));

    assert_eq!(
        [
            projection_count,
            adapted_projection_count,
            lora_adapter_layout.targets.len()
        ],
        [186, 186, 186]
    );
}
