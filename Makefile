CARGO_HOME ?= $(HOME)/.cargo
CARGO_TARGET_DIR ?= $(CURDIR)/target
HEISENBERG ?= heisenberg
RUST_SYSROOT := $(shell rustc --print sysroot)
HEISENBERG_WORKSPACE_ARGUMENTS := --cargo-home "$(CARGO_HOME)" --sysroot "$(RUST_SYSROOT)" --workspace "$(CURDIR)"

.DELETE_ON_ERROR:

.PHONY: clippy
clippy:
	cargo clippy --workspace --all-targets -- --deny warnings

.PHONY: clippy.cuda
clippy.cuda:
	cargo clippy --workspace --all-targets --features cuda -- --deny warnings

.PHONY: coverage
coverage:
	cargo llvm-cov clean --workspace
	cargo llvm-cov nextest --no-report --workspace --lib --bins --tests --examples
	cargo llvm-cov run --no-report --package mist_model_trials --bin model_trials
	cargo llvm-cov report --json --include-build-script --output-path target/llvm-cov.json
	cargo llvm-cov report --include-build-script
	$(HEISENBERG) coverage-check --configuration default $(HEISENBERG_WORKSPACE_ARGUMENTS) --coverage-export "$(CURDIR)/target/llvm-cov.json"

.PHONY: coverage.cuda
coverage.cuda:
	cargo llvm-cov clean --workspace
	cargo llvm-cov nextest --no-report --workspace --features cuda --lib --bins --tests --examples
	cargo llvm-cov run --no-report --package mist_model_trials --bin model_trials --features cuda -- --mist-binary "$(CARGO_TARGET_DIR)/llvm-cov-target/debug/mist"
	cargo llvm-cov report --json --include-build-script --output-path target/llvm-cov-cuda.json
	cargo llvm-cov report --include-build-script
	$(HEISENBERG) coverage-check --configuration cuda $(HEISENBERG_WORKSPACE_ARGUMENTS) --coverage-export "$(CURDIR)/target/llvm-cov-cuda.json"

target/cuda_lint/compile_commands.json: $(wildcard mist_cuda_kernels/kernels/*) $(wildcard mist_cuda_kernels/build/*.rs) $(wildcard mist_cuda_build/src/*.rs)
	mkdir -p target/cuda_lint
	cargo run --quiet --package mist_cuda_kernels_tests --bin cuda_kernel_compilation_database --features cuda > $@

.PHONY: lint.cuda
lint.cuda: target/cuda_lint/compile_commands.json
	clang-tidy -p target/cuda_lint --extra-arg=--cuda-path=$(CUDA_PATH) $(wildcard mist_cuda_kernels/kernels/*.cu)

.PHONY: fetch
fetch:
	cargo fetch

.PHONY: fmt
fmt:
	cargo fmt --all

.PHONY: fmt.check
fmt.check:
	cargo fmt --all --check

.PHONY: heisenberg.check
heisenberg.check: fetch
	$(HEISENBERG) check --configuration default --configuration cuda $(HEISENBERG_WORKSPACE_ARGUMENTS)

.PHONY: test
test:
	cargo nextest run --workspace

.PHONY: test.cuda
test.cuda:
	cargo nextest run --workspace --features cuda

.PHONY: test.models
test.models:
	cargo run --package mist_model_trials --bin model_trials

.PHONY: test.models.cuda
test.models.cuda:
	cargo build --package mist --bin mist --features cuda
	cargo run --package mist_model_trials --bin model_trials --features cuda -- --mist-binary "$(CARGO_TARGET_DIR)/debug/mist"
