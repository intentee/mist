pub fn decode_fixed_width_elements<const WIDTH: usize>(
    bytes: &[u8],
    decode_element: impl Fn([u8; WIDTH]) -> f32,
) -> Option<Vec<f32>> {
    let (elements, remainder) = bytes.as_chunks::<WIDTH>();

    remainder.is_empty().then(|| {
        elements
            .iter()
            .map(|element| decode_element(*element))
            .collect()
    })
}
