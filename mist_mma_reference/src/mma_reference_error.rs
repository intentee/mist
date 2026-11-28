use thiserror::Error;

#[derive(Clone, Debug, Error, PartialEq)]
pub enum MmaReferenceError {
    #[error("the operand bytes are not whole BF16 values")]
    OperandBytesNotWholeBf16 { byte_count: usize },
    #[error(
        "the inputs hold {input_element_count} elements but the weights hold {weight_element_count}"
    )]
    OperandLengthsDiffer {
        input_element_count: usize,
        weight_element_count: usize,
    },
    #[error(
        "{element_count} NVFP4 elements need one block scale per block, but {block_scale_count} are given"
    )]
    BlockScaleCountNotOnePerBlock {
        element_count: usize,
        block_scale_count: usize,
    },
    #[error("the value {value} is not finite")]
    ValueNotFinite { value: f64 },
    #[error("an FP8 E4M3 code cannot be decoded")]
    Fp8E4m3CodeNotDecodable,
    #[error("the NVFP4 element or block scale codes cannot be decoded")]
    Nvfp4CodesNotDecodable,
    #[error("the NVFP4 block element count does not fit usize")]
    BlockElementCountExceedsUsize(#[source] std::num::TryFromIntError),
    #[error(
        "a term of {significand} units of 2^{unit_exponent} cannot be aligned to {fraction_bits} fraction bits below 2^{maximum_exponent}"
    )]
    TermNotAlignable {
        significand: i128,
        unit_exponent: i32,
        fraction_bits: i32,
        maximum_exponent: i32,
    },
    #[error("the fused sum overflows")]
    FusedSumOverflow,
}
