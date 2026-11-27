use crate::kev_pointer_head_entry::KevPointerHeadEntry;
use crate::kev_pointer_head_tensor::KevPointerHeadTensor;

#[must_use]
pub fn tiny_kev_pointer_head_entries(
    hidden_dimension: u16,
    pointer_dimension: u16,
) -> Vec<KevPointerHeadEntry> {
    let matrix = |name, offset: u16| KevPointerHeadTensor::Float {
        name,
        shape: vec![pointer_dimension, hidden_dimension],
        values: (0..pointer_dimension.saturating_mul(hidden_dimension))
            .map(|index| f32::from(index.saturating_add(offset) % 5).mul_add(0.25, -0.5))
            .collect(),
    };
    let vector = |name, offset: u16| KevPointerHeadTensor::Float {
        name,
        shape: vec![pointer_dimension],
        values: (0..pointer_dimension)
            .map(|index| f32::from(index.saturating_add(offset) % 3) * 0.125)
            .collect(),
    };

    vec![
        KevPointerHeadEntry::Head {
            tensors: vec![
                matrix("q.weight", 0),
                vector("q.bias", 1),
                matrix("k.weight", 2),
                vector("k.bias", 2),
            ],
        },
        KevPointerHeadEntry::Temperature(2.0),
        KevPointerHeadEntry::IntValued { key: "lora" },
    ]
}
