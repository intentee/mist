{
  description = "Mist — deterministic Rust + CUDA (sm_120a) inference engine for Qwen4-35B-A3B";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    cutlass = {
      url = "github:NVIDIA/cutlass/2c85f497547eb441f0fe80bfb0fb2e6f9add1719";
      flake = false;
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
      cutlass,
    }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        overlays = [ (import rust-overlay) ];
        config.allowUnfreePredicate =
          pkg:
          builtins.elem (nixpkgs.lib.getName pkg) [
            "cccl"
            "cuda_cccl"
            "cuda_compat"
            "cuda_crt"
            "cuda_cudart"
            "cuda_nvcc"
            "libnvptxcompiler"
            "libnvvm"
          ];
      };
      inherit (pkgs) lib;

      mistSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.difference ./. (
          lib.fileset.unions (
            map lib.fileset.maybeMissing [
              ./.git
              ./.github
              ./.gitignore
              ./.gitmodules
              ./CONTRIBUTING.md
              ./LICENSE
              ./Makefile
              ./README.md
              ./flake.lock
              ./flake.nix
              ./nix
              ./result
              ./target
              ./vendor
            ]
          )
        );
      };

      rustToolchainChannel = (lib.importTOML ./rust-toolchain.toml).toolchain.channel;

      mkMist =
        targetPkgs:
        let
          rustToolchain = targetPkgs.rust-bin.stable.${rustToolchainChannel}.minimal;
          rustPlatform = targetPkgs.makeRustPlatform {
            cargo = rustToolchain;
            rustc = rustToolchain;
          };
        in
        targetPkgs.callPackage ./nix/package.nix {
          inherit cutlass rustPlatform rustToolchain;
          src = mistSrc;
        };

      mkCheckpoint =
        targetPkgs: targetPkgs.callPackage ./nix/checkpoint-qwen4-35b-a3b-nvfp4.nix { };

      mistPkg = mkMist pkgs;
      checkpointPkg = mkCheckpoint pkgs;

      mistModule =
        { pkgs, ... }@args:
        {
          imports = [ ./nix/module.nix ];
          _module.args.mistDefaultPackage =
            self.packages.${pkgs.stdenv.hostPlatform.system}.mist or (mkMist pkgs);
        };
    in
    {
      packages.${system} = {
        default = mistPkg;
        mist = mistPkg;
        qwen4-35b-a3b-nvfp4 = checkpointPkg;
      };

      overlays.default = final: prev: {
        mist = mkMist (final.extend (import rust-overlay));
        mist-qwen4-35b-a3b-nvfp4 = mkCheckpoint final;
      };

      nixosModules = {
        default = mistModule;
        mist = mistModule;
      };

      checks.${system} = {
        nixos-module-eval = import ./nix/tests/module-eval.nix {
          inherit lib pkgs;
          nixosModule = mistModule;
          mistPackage = mistPkg;
        };
        nixos-service-vm = import ./nix/tests/nixos-service-vm.nix {
          inherit pkgs;
          nixosModule = mistModule;
          mistPackage = mistPkg;
        };
      };

      devShells.${system}.default =
        let
          rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
          cuda = pkgs.cudaPackages_13_2;
        in
        pkgs.mkShell {
          packages = [
            rustToolchain
            cuda.cuda_nvcc
            cuda.cuda_cudart
            pkgs.cmake
            pkgs.clang-tools
          ];
          CUDA_PATH = "${cuda.cuda_cudart}";
          NVCC_PREPEND_FLAGS = "-I${cuda.cuda_cudart}/include -I${lib.getOutput "include" cuda.cuda_crt}/include";
        };
    };
}
