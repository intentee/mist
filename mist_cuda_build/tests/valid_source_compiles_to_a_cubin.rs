use mist_cuda_build::cuda_gpu_architecture::CudaGpuArchitecture;
use mist_cuda_build::nvcc_cubin_compilation::NvccCubinCompilation;
use mist_written_temporary_file::written_temporary_file::WrittenTemporaryFile;

#[test]
fn valid_source_compiles_to_a_cubin() {
    let source =
        WrittenTemporaryFile::write("valid.cu", b"extern \"C\" __global__ void noop() {}\n")
            .unwrap();
    let cubin_path = source.directory.path().join("valid.cubin");

    assert!(matches!(
        NvccCubinCompilation {
            source_path: source.path,
            cubin_path: cubin_path.clone(),
            gpu_architecture: CudaGpuArchitecture::Sm120,
        }
        .compile()
        .map(|()| cubin_path.is_file()),
        Ok(true)
    ));
}
