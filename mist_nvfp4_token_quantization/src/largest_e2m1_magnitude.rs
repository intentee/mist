use crate::constants::E2M1_MAGNITUDES;

#[must_use]
pub const fn largest_e2m1_magnitude() -> f32 {
    let [.., largest_magnitude] = E2M1_MAGNITUDES;

    largest_magnitude
}
