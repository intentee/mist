use mist_model_variant::model_variant::ModelVariant;

use crate::kev_backbone::KevBackbone;
use crate::kev_pointer_head_layout::KevPointerHeadLayout;

pub trait KevModelVariant: ModelVariant {
    fn backbone(&self) -> KevBackbone<'_>;

    fn max_option_count(&self) -> usize;

    fn pointer_head_layout(&self) -> &KevPointerHeadLayout;
}
