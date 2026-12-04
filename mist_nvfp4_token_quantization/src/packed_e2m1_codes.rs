use crate::constants::E2M1_CODE_BITS;

#[must_use]
pub fn packed_e2m1_codes(codes: &[u8]) -> Vec<u8> {
    codes
        .chunks(2)
        .map(|pair| {
            pair.iter()
                .rev()
                .fold(0_u8, |packed, &code| (packed << E2M1_CODE_BITS) | code)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::packed_e2m1_codes;

    #[test]
    fn even_code_takes_the_low_nibble_of_its_byte() {
        assert_eq!(packed_e2m1_codes(&[0x1, 0xA, 0x7, 0x3]), [0xA1, 0x37]);
    }
}
