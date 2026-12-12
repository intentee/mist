use std::num::TryFromIntError;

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
    #[error("the accumulator {accumulator} is not finite")]
    IncomingAccumulatorNotFinite { accumulator: f32 },
    #[error("the input element {value} is not finite")]
    InputElementNotFinite { value: f32 },
    #[error("the weight element {value} is not finite")]
    WeightElementNotFinite { value: f32 },
    #[error(
        "the product of the input element {input} and the weight element {weight} is not finite"
    )]
    ElementProductNotFinite { input: f32, weight: f32 },
    #[error("the input block scale {scale} is not finite")]
    InputBlockScaleNotFinite { scale: f32 },
    #[error("the weight block scale {scale} is not finite")]
    WeightBlockScaleNotFinite { scale: f32 },
    #[error(
        "the block product scaled by the input block scale {input_block_scale} and the weight block scale {weight_block_scale} is not finite"
    )]
    ScaledBlockProductNotFinite {
        input_block_scale: f32,
        weight_block_scale: f32,
    },
    #[error("an FP8 E4M3 code cannot be decoded")]
    Fp8E4m3CodeNotDecodable,
    #[error("the packed E2M1 element codes cannot be decoded")]
    E2m1CodesNotDecodable,
    #[error("the UE4M3 block scale codes cannot be decoded")]
    Ue4m3BlockScaleCodesNotDecodable,
    #[error("the NVFP4 block element count does not fit usize")]
    BlockElementCountExceedsUsize(#[source] TryFromIntError),
    #[error(
        "a term of {significand} units of 2^{ulp_exponent} cannot be aligned to {fraction_bits} fraction bits below 2^{maximum_exponent}"
    )]
    TermUlpAboveKeptFraction {
        significand: i128,
        ulp_exponent: i32,
        fraction_bits: i32,
        maximum_exponent: i32,
    },
    #[error("the fused sum exceeds 128 bits")]
    FusedSumExceedsI128,
}
