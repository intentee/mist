use crate::constants::E2M1_MAGNITUDES;

#[must_use]
pub fn reciprocal_of_largest_e2m1_magnitude() -> f32 {
    let [.., largest_magnitude] = E2M1_MAGNITUDES;

    1.0 / largest_magnitude
}
