#![cfg(feature = "cuda")]

use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_dfloat11_kernels::decompress_dfloat11_bf16::DecompressDfloat11Bf16;
use mist_cuda_dfloat11_kernels::dfloat11_buffer_argument::Dfloat11BufferArgument;
use mist_cuda_dfloat11_kernels::dfloat11_kernels::Dfloat11Kernels;
use mist_cuda_dfloat11_kernels::dfloat11_kernels_error::Dfloat11KernelsError;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_dfloat11::constants::DFLOAT11_ELEMENTS_PER_BLOCK;
use mist_dfloat11::dfloat11_encoded_matrix::Dfloat11EncodedMatrix;

fn round_trip_on_gpu(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &Dfloat11Kernels,
    bf16_words: &[u16],
    misalign_sm_and_out: bool,
) -> Result<RoundTripOutputs, Box<dyn Error>> {
    let encoded = Dfloat11EncodedMatrix::encode_bf16_words(bf16_words)?;
    let host_decoded = encoded.decode_bf16_words()?;

    let codebook_bytes: Vec<u8> = encoded
        .codebook()
        .gpu_words()
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let bitstream_bytes: Vec<u8> = encoded
        .exponent_bitstream()
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let block_offset_bytes: Vec<u8> = encoded
        .block_bit_offsets()
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let thread_offset_bytes: Vec<u8> = encoded
        .thread_bit_offsets()
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();

    let extra_sm = usize::from(misalign_sm_and_out);
    let extra_out = if misalign_sm_and_out { 2 } else { 0 };
    let mut sm_host = vec![0_u8; extra_sm];
    sm_host.extend_from_slice(encoded.sign_mantissa());

    let d_codebook = device.allocate_memory(codebook_bytes.len())?;
    let d_sm = device.allocate_memory(sm_host.len())?;
    let d_bitstream = device.allocate_memory(bitstream_bytes.len())?;
    let d_block_offsets = device.allocate_memory(block_offset_bytes.len())?;
    let d_thread_offsets = device.allocate_memory(thread_offset_bytes.len())?;
    let out_bytes_len = bf16_words.len().saturating_mul(size_of::<u16>());
    let d_out = device.allocate_memory(out_bytes_len.saturating_add(extra_out))?;

    device.copy_to_device(&d_codebook, 0, &codebook_bytes)?;
    device.copy_to_device(&d_sm, 0, &sm_host)?;
    device.copy_to_device(&d_bitstream, 0, &bitstream_bytes)?;
    device.copy_to_device(&d_block_offsets, 0, &block_offset_bytes)?;
    device.copy_to_device(&d_thread_offsets, 0, &thread_offset_bytes)?;

    let sm_region = d_sm.sub_region(extra_sm, encoded.sign_mantissa().len())?;
    let out_region = d_out.sub_region(extra_out, out_bytes_len)?;

    kernels.enqueue_on_stream(
        device,
        stream,
        DecompressDfloat11Bf16 {
            codebook_words: d_codebook.region,
            sign_mantissa: sm_region,
            exponent_bitstream: d_bitstream.region,
            block_bit_offsets: d_block_offsets.region,
            thread_bit_offsets: d_thread_offsets.region,
            element_count: encoded.element_count(),
            output_bf16: out_region,
        },
        DependentLaunch::AtCompletion,
    )?;
    stream.synchronize(device)?;

    let mut out_host = vec![0_u8; out_bytes_len];
    device.copy_from_device(&out_region, 0, &mut out_host)?;
    let device_decoded: Vec<u16> = out_host
        .as_chunks::<{ size_of::<u16>() }>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();

    device.free_memory(d_out)?;
    device.free_memory(d_thread_offsets)?;
    device.free_memory(d_block_offsets)?;
    device.free_memory(d_bitstream)?;
    device.free_memory(d_sm)?;
    device.free_memory(d_codebook)?;
    Ok(RoundTripOutputs {
        host_decoded,
        device_decoded,
    })
}

struct RoundTripOutputs {
    host_decoded: Vec<u16>,
    device_decoded: Vec<u16>,
}

#[test]
fn gpu_dfloat11_decompress_matches_bf16_bits_across_qwen4_shapes_and_edge_cases() {
    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Dfloat11Kernels::load(&device).unwrap();

    let block_elements = usize::try_from(DFLOAT11_ELEMENTS_PER_BLOCK).unwrap();
    let total = block_elements.saturating_mul(2).saturating_add(137);
    let mut skewed = Vec::with_capacity(total);
    for idx in 0..total {
        let exp: u16 = match idx % 64 {
            0..=30 => 122,
            31..=48 => 123,
            49..=57 => 121,
            58..=61 => 124,
            62 => 120,
            _ => u16::try_from(idx % 256).unwrap_or(0),
        };
        let sign = if idx.is_multiple_of(4) { 0x8000 } else { 0 };
        let mant = u16::try_from(idx & 0x7F).unwrap_or(0);
        skewed.push(sign | (exp << 7) | mant);
    }
    let skewed_out = round_trip_on_gpu(&device, &stream, &kernels, &skewed, false).unwrap();
    assert_eq!(skewed_out.host_decoded, skewed);
    assert_eq!(skewed_out.device_decoded, skewed);

    let mut fib_words = Vec::new();
    let mut prev_count = 1_usize;
    let mut curr_count = 1_usize;
    for sym in 0_u16..18 {
        for repeat_index in 0..prev_count.min(1024) {
            fib_words.push((sym << 7) | u16::try_from(repeat_index & 0x7F).unwrap_or(0));
        }
        let next = prev_count.saturating_add(curr_count);
        prev_count = curr_count;
        curr_count = next;
    }
    let fib_out = round_trip_on_gpu(&device, &stream, &kernels, &fib_words, true).unwrap();
    assert_eq!(fib_out.host_decoded, fib_words);
    assert_eq!(fib_out.device_decoded, fib_words);

    let high_entropy_words: Vec<u16> = (0_u32..DFLOAT11_ELEMENTS_PER_BLOCK)
        .map(|index| {
            let exp = u16::try_from(index & 0xFF).unwrap_or(0);
            let mant = u16::try_from((index >> 8) & 0x7F).unwrap_or(0);
            (exp << 7) | mant
        })
        .collect();
    let high_entropy_out =
        round_trip_on_gpu(&device, &stream, &kernels, &high_entropy_words, false).unwrap();
    assert_eq!(high_entropy_out.host_decoded, high_entropy_words);
    assert_eq!(high_entropy_out.device_decoded, high_entropy_words);

    kernels.unload(&device).unwrap();
    stream.destroy(&device).unwrap();
    device.close().unwrap();
    CudaDevice::verify_only_visible_released().unwrap();
}

#[test]
fn gpu_dfloat11_rejects_undersized_buffer_arguments() {
    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Dfloat11Kernels::load(&device).unwrap();

    let big = device.allocate_memory(4096).unwrap();
    let tiny = device.allocate_memory(4).unwrap();
    let valid = DecompressDfloat11Bf16 {
        codebook_words: big.region,
        sign_mantissa: big.region,
        exponent_bitstream: big.region,
        block_bit_offsets: big.region,
        thread_bit_offsets: big.region,
        element_count: NonZeroU32::new(64).unwrap(),
        output_bf16: big.region,
    };
    let invalid_cases = [
        DecompressDfloat11Bf16 {
            codebook_words: tiny.region,
            ..valid
        },
        DecompressDfloat11Bf16 {
            sign_mantissa: tiny.region,
            ..valid
        },
        DecompressDfloat11Bf16 {
            exponent_bitstream: tiny.sub_region(0, 0).unwrap(),
            ..valid
        },
        DecompressDfloat11Bf16 {
            block_bit_offsets: tiny.sub_region(0, 0).unwrap(),
            ..valid
        },
        DecompressDfloat11Bf16 {
            thread_bit_offsets: tiny.region,
            ..valid
        },
        DecompressDfloat11Bf16 {
            output_bf16: tiny.region,
            ..valid
        },
    ];
    for invalid in invalid_cases {
        let err =
            kernels.enqueue_on_stream(&device, &stream, invalid, DependentLaunch::AtCompletion);
        assert!(matches!(
            err,
            Err(Dfloat11KernelsError::BufferArgumentRejected(_))
        ));
    }
    assert_eq!(
        Dfloat11BufferArgument::CodebookWords.to_string(),
        "codebook_words"
    );
    assert_eq!(
        Dfloat11BufferArgument::SignMantissa.to_string(),
        "sign_mantissa"
    );
    assert_eq!(
        Dfloat11BufferArgument::ExponentBitstream.to_string(),
        "exponent_bitstream"
    );
    assert_eq!(
        Dfloat11BufferArgument::BlockBitOffsets.to_string(),
        "block_bit_offsets"
    );
    assert_eq!(
        Dfloat11BufferArgument::ThreadBitOffsets.to_string(),
        "thread_bit_offsets"
    );
    assert_eq!(
        Dfloat11BufferArgument::OutputBf16.to_string(),
        "output_bf16"
    );

    device.free_memory(tiny).unwrap();
    device.free_memory(big).unwrap();
    kernels.unload(&device).unwrap();
    stream.destroy(&device).unwrap();
    device.close().unwrap();
    CudaDevice::verify_only_visible_released().unwrap();
}
