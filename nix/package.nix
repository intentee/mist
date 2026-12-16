{
  lib,
  rustPlatform,
  rustToolchain,
  cudaPackages_13_2,
  aws-lc,
  pkg-config,
  autoAddDriverRunpath,
  cutlass,
  src,
}:
let
  cargoManifest = lib.importTOML ../Cargo.toml;
  cuda = cudaPackages_13_2;
in
rustPlatform.buildRustPackage {
  pname = "mist";
  version = cargoManifest.workspace.package.version;

  inherit src;

  cargoLock.lockFile = ../Cargo.lock;

  postUnpack = ''
    mkdir -p "$sourceRoot/vendor"
    rm -rf "$sourceRoot/vendor/cutlass"
    ln -s "${cutlass}" "$sourceRoot/vendor/cutlass"
  '';

  nativeBuildInputs = [
    cuda.cuda_nvcc
    pkg-config
    autoAddDriverRunpath
  ];

  buildInputs = [
    aws-lc
    cuda.cuda_cudart
  ];

  dontCompressFatbin = true;

  CUDA_PATH = "${cuda.cuda_cudart}";
  NVCC_PREPEND_FLAGS = "-I${cuda.cuda_cudart}/include -I${lib.getOutput "include" cuda.cuda_crt}/include";
  RUSTFLAGS = "--remap-path-prefix=${rustToolchain}=/rustc";

  cargoBuildFlags = [
    "--package"
    "mist_cli"
    "--bin"
    "mist"
    "--features"
    "cuda"
  ];

  # CUDA runtime tests require live RTX 5090 hardware unavailable in the Nix sandbox.
  doCheck = false;

  # Guarantee zero Rust toolchain, CUDA toolkit, or stub library leakage into the runtime closure.
  disallowedRequisites = [
    rustToolchain
    cuda.cuda_nvcc
    cuda.cuda_cudart
  ];

  meta = {
    description = "Deterministic Rust + CUDA (sm_120a) inference engine for Qwen4-35B-A3B";
    homepage = "https://github.com/intentee/mist";
    license = lib.licenses.asl20;
    mainProgram = "mist";
    platforms = [ "x86_64-linux" ];
  };
}
