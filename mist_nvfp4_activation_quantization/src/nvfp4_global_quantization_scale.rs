use mist_dtype_f4_e2m1::largest_e2m1_magnitude::largest_e2m1_magnitude;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;

#[must_use]
pub fn nvfp4_global_quantization_scale(absolute_maximum: f32) -> f32 {
    F8E4m3Dtype::max_finite_magnitude() * largest_e2m1_magnitude() / absolute_maximum
}

#[cfg(test)]
mod tests {
    use super::nvfp4_global_quantization_scale;

    #[test]
    fn global_scale_maps_the_absolute_maximum_to_the_largest_scaled_element() {
        assert_eq!(nvfp4_global_quantization_scale(6.0), 448.0);
    }
}
