/// The parameter of an unquantized projection, as `Qwen/Qwen3.5-0.8B@2fc06364` names it in `model.safetensors.index.json` (`model.language_model.layers.0.mlp.gate_proj.weight`).
pub const UNQUANTIZED_PROJECTION_PARAMETER_NAME: &str = "weight";

/// The router of a mixture-of-experts layer, as `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` names it in `model.safetensors.index.json` (`model.language_model.layers.0.mlp.gate.weight`).
pub const ROUTER_MODULE_PATH: &str = "mlp.gate";

/// The gate of a layer's shared expert, as `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` names it in `model.safetensors.index.json` (`model.language_model.layers.0.mlp.shared_expert_gate.weight`).
pub const SHARED_EXPERT_GATE_MODULE_PATH: &str = "mlp.shared_expert_gate";

/// The shared expert of a layer, as `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` names it in `model.safetensors.index.json` (`model.language_model.layers.0.mlp.shared_expert.gate_proj.weight_packed`).
pub const SHARED_EXPERT_MODULE_PATH: &str = "mlp.shared_expert";

/// The routed experts of a layer, each under its index, as `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` names them in `model.safetensors.index.json` (`model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed`).
pub const EXPERTS_MODULE_PATH: &str = "mlp.experts";

/// The gate projection of a routed or shared expert, as `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` names it in `model.safetensors.index.json` (`model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed`).
pub const GATE_PROJECTION_NAME: &str = "gate_proj";

/// The up projection of a routed or shared expert, as `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` names it in `model.safetensors.index.json` (`model.language_model.layers.0.mlp.experts.0.up_proj.weight_packed`).
pub const UP_PROJECTION_NAME: &str = "up_proj";

/// The down projection of a routed or shared expert, as `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` names it in `model.safetensors.index.json` (`model.language_model.layers.0.mlp.experts.0.down_proj.weight_packed`).
pub const DOWN_PROJECTION_NAME: &str = "down_proj";
