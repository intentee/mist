{
  config,
  lib,
  pkgs,
  mistDefaultPackage ? pkgs.mist,
  ...
}:
let
  cfg = config.services.mist;

  parseListenAddress =
    addr:
    let
      ipv6Match = builtins.match "\\[([0-9a-fA-F:]+)]:([0-9]+)" addr;
      ipv4Match = builtins.match "([0-9]+\\.[0-9]+\\.[0-9]+\\.[0-9]+):([0-9]+)" addr;
      matched = if ipv6Match != null then ipv6Match else ipv4Match;
    in
    if matched == null then
      null
    else
      let
        host = builtins.elemAt matched 0;
        port = lib.toIntBase10 (builtins.elemAt matched 1);
      in
      if port >= 1 && port <= 65535 then
        {
          inherit host port;
          isLoopback = host == "::1" || lib.hasPrefix "127." host;
        }
      else
        null;

  enabledInstances = lib.filterAttrs (_: instance: instance.enable) cfg.instances;

  effectiveIpAddressAllow =
    instance:
    let
      parsed = parseListenAddress instance.listenAddress;
    in
    if instance.ipAddressAllow != null then
      instance.ipAddressAllow
    else if parsed != null && parsed.isLoopback then
      [ "localhost" ]
    else
      [ ];

  instanceModule =
    { name, ... }:
    {
      options = {
        enable = lib.mkEnableOption "Mist Qwen4-35B-A3B inference service instance `${name}`";

        package = lib.mkOption {
          type = lib.types.package;
          default = mistDefaultPackage;
          defaultText = lib.literalExpression "pkgs.mist";
          description = "The Mist package providing the `mist` binary.";
        };

        checkpointDir = lib.mkOption {
          type = lib.types.path;
          description = ''
            Explicit path to the read-only `Qwen4-35B-A3B-NVFP4` checkpoint directory containing
            the 11 safetensors shards and `tokenizer-compat/tokenizer.json`.
            Accepts either the pure Nix FOD package (`packages.x86_64-linux.qwen4-35b-a3b-nvfp4`)
            or an operator-provisioned read-only host directory.
          '';
        };

        listenAddress = lib.mkOption {
          type = lib.types.str;
          example = "127.0.0.1:8080";
          description = ''
            Explicit `IP:port` (or `[IPv6]:port`) socket address for the HTTP server.
          '';
        };

        cudaDeviceIndex = lib.mkOption {
          type = lib.types.ints.unsigned;
          example = 0;
          description = ''
            Explicit zero-based NVIDIA GPU index exclusively assigned to this instance.
            Drives both `CUDA_VISIBLE_DEVICES` and systemd `DeviceAllow=/dev/nvidia<N>`.
          '';
        };

        activeSlots = lib.mkOption {
          type = lib.types.nullOr lib.types.ints.positive;
          default = null;
          example = 32;
          description = ''
            Optional per-GPU active concurrency demand (`--active-slots`).
            Mist solves the optimal lossless placement (`Device` vs `MappedPinnedHost` embeddings,
            `None` vs `DFloat11` BF16 compression). Requests outside the `>= 100 tok/s/slot`
            interactive SLA emit a startup warning when physically feasible, and fail fast only
            when they cannot physically fit in device/host memory. Omit to select the maximum
            SLA-compliant count.
          '';
        };

        decisionDecodeWindow = lib.mkOption {
          type = lib.types.ints.unsigned;
          default = 3;
          example = 3;
          description = ''
            Consecutive pure-decode steps reserved before coalescing waiting decision prefills
            (`--decision-decode-window`). Set to `0` for immediate mixed packing.
          '';
        };

        maxDecisionSlots = lib.mkOption {
          type = lib.types.nullOr lib.types.ints.positive;
          default = null;
          example = 4;
          description = ''
            Optional work-conserving cap on concurrent decision slots while completions are active
            (`--max-decision-slots`). Ignored when no completions are running or queued.
          '';
        };

        ipAddressAllow = lib.mkOption {
          type = lib.types.nullOr (lib.types.listOf lib.types.str);
          default = null;
          example = [
            "localhost"
            "10.0.0.0/24"
          ];
          description = ''
            CIDRs or systemd IP tokens permitted by `IPAddressAllow` (paired with `IPAddressDeny=any`).
            Defaults to `[ "localhost" ]` only for loopback `listenAddress` values; must be set
            explicitly for non-loopback binds.
          '';
        };

        openFirewall = lib.mkOption {
          type = lib.types.bool;
          default = false;
          description = "Whether to open the instance's TCP port in the NixOS firewall.";
        };

        timeoutStartSec = lib.mkOption {
          type = lib.types.str;
          default = "5min";
          description = "Systemd startup timeout covering cold 44 GiB checkpoint verification and CUDA warmup.";
        };

        timeoutStopSec = lib.mkOption {
          type = lib.types.str;
          default = "30s";
          description = "Systemd stop timeout covering graceful request drain and CUDA primary context release.";
        };
      };
    };

  mkUnitName = name: "mist-${name}";

  mkService =
    name: instance:
    let
      gpuIndex = toString instance.cudaDeviceIndex;
      checkpointPath = toString instance.checkpointDir;
      isStorePath = lib.hasPrefix builtins.storeDir checkpointPath;
      execArgs = [
        (lib.getExe instance.package)
        "serve"
        "qwen4-35b-a3b"
        "--listen"
        instance.listenAddress
        "--checkpoint-dir"
        checkpointPath
        "--decision-decode-window"
        (toString instance.decisionDecodeWindow)
      ]
      ++ lib.optionals (instance.activeSlots != null) [
        "--active-slots"
        (toString instance.activeSlots)
      ]
      ++ lib.optionals (instance.maxDecisionSlots != null) [
        "--max-decision-slots"
        (toString instance.maxDecisionSlots)
      ];
    in
    {
      description = "Mist Qwen4-35B-A3B CUDA inference service (${name})";
      after = [ "network-online.target" ];
      wants = [ "network-online.target" ];
      wantedBy = [ "multi-user.target" ];

      serviceConfig = {
        Type = "notify";
        NotifyAccess = "main";
        ExecStart = lib.escapeShellArgs execArgs;
        Restart = "on-failure";
        RestartSec = "5s";
        TimeoutStartSec = instance.timeoutStartSec;
        TimeoutStopSec = instance.timeoutStopSec;

        # Stateless ephemeral identity — zero persistent state/cache/log directories.
        DynamicUser = true;

        # Strict read-only filesystem isolation.
        ProtectSystem = "strict";
        ProtectHome = true;
        PrivateTmp = true;
        UMask = "0077";
        BindReadOnlyPaths = lib.optional (!isStorePath) checkpointPath;

        # Privilege and kernel surface lockdown.
        NoNewPrivileges = true;
        CapabilityBoundingSet = "";
        AmbientCapabilities = "";
        LockPersonality = true;
        RestrictRealtime = true;
        RestrictSUIDSGID = true;
        RestrictNamespaces = true;
        ProtectKernelTunables = true;
        ProtectKernelModules = true;
        ProtectKernelLogs = true;
        ProtectControlGroups = true;
        ProtectClock = true;
        ProtectHostname = true;
        SystemCallArchitectures = "native";

        # CUDA-safe per-GPU device isolation and host-memory requirements.
        PrivateDevices = false;
        DevicePolicy = "closed";
        DeviceAllow = [
          "/dev/nvidia${gpuIndex} rw"
          "/dev/nvidiactl rw"
          "/dev/nvidia-uvm rw"
          "/dev/nvidia-uvm-tools rw"
          "/dev/nvidia-modeset rw"
          "/dev/nvidia-caps/nvidia-cap1 r"
          "/dev/nvidia-caps/nvidia-cap2 r"
        ];
        MemoryDenyWriteExecute = false;
        ProtectProc = "invisible";
        ProcSubset = "all";
        LimitMEMLOCK = "infinity";

        # Network encapsulation (zero outbound internet needed when serving from checkpointDir).
        IPAddressDeny = "any";
        IPAddressAllow = effectiveIpAddressAllow instance;
        RestrictAddressFamilies = [
          "AF_INET"
          "AF_INET6"
          "AF_UNIX"
          "AF_NETLINK"
        ];

        Environment = [
          "CUDA_VISIBLE_DEVICES=${gpuIndex}"
          "CUDA_CACHE_DISABLE=1"
        ];
      };
    };

  enabledList = lib.mapAttrsToList (name: instance: { inherit name instance; }) enabledInstances;
  allListenAddresses = map (entry: entry.instance.listenAddress) enabledList;
  allGpuIndices = map (entry: entry.instance.cudaDeviceIndex) enabledList;
in
{
  options.services.mist.instances = lib.mkOption {
    type = lib.types.attrsOf (lib.types.submodule instanceModule);
    default = { };
    description = ''
      Declarative Mist inference service instances. Each enabled instance runs as an isolated,
      stateless `systemd` service pinned to a single NVIDIA RTX 5090 GPU.
    '';
  };

  config = lib.mkIf (enabledInstances != { }) {
    assertions =
      (map (entry: {
        assertion = builtins.match "[a-zA-Z0-9_-]+" entry.name != null;
        message = "services.mist.instances.${entry.name}: instance name must match `[a-zA-Z0-9_-]+`.";
      }) enabledList)
      ++ (map (entry: {
        assertion = parseListenAddress entry.instance.listenAddress != null;
        message = "services.mist.instances.${entry.name}.listenAddress (`${entry.instance.listenAddress}`) must be a valid `IPv4:port` or `[IPv6]:port` with port 1..65535.";
      }) enabledList)
      ++ (map (
        entry:
        let
          parsed = parseListenAddress entry.instance.listenAddress;
        in
        {
          assertion =
            parsed == null
            || parsed.isLoopback
            || (entry.instance.ipAddressAllow != null && entry.instance.ipAddressAllow != [ ]);
          message = "services.mist.instances.${entry.name}: non-loopback `listenAddress` (`${entry.instance.listenAddress}`) requires an explicit non-empty `ipAddressAllow`.";
        }
      ) enabledList)
      ++ [
        {
          assertion = builtins.length (lib.unique allListenAddresses) == builtins.length allListenAddresses;
          message = "services.mist.instances: enabled instances must not share the same `listenAddress`.";
        }
        {
          assertion = builtins.length (lib.unique allGpuIndices) == builtins.length allGpuIndices;
          message = "services.mist.instances: enabled instances must not share the same `cudaDeviceIndex`.";
        }
      ];

    systemd.services = lib.mapAttrs' (
      name: instance: lib.nameValuePair (mkUnitName name) (mkService name instance)
    ) enabledInstances;

    networking.firewall.allowedTCPPorts = lib.concatMap (
      entry:
      let
        parsed = parseListenAddress entry.instance.listenAddress;
      in
      lib.optional (entry.instance.openFirewall && parsed != null) parsed.port
    ) enabledList;
  };
}
