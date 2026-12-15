{
  lib,
  pkgs,
  nixosModule,
  mistPackage,
}:
let
  evalConfig =
    extraModule:
    (import "${pkgs.path}/nixos/lib/eval-config.nix" {
      system = pkgs.stdenv.hostPlatform.system;
      modules = [
        nixosModule
        extraModule
        {
          nixpkgs.hostPlatform = pkgs.stdenv.hostPlatform.system;
          system.stateVersion = "25.05";
          boot.loader.grub.device = "nodev";
          fileSystems."/" = {
            device = "nodev";
            fsType = "ext4";
          };
        }
      ];
    }).config;

  fakeStoreCheckpoint = pkgs.runCommand "fake-store-checkpoint" { } ''
    mkdir -p "$out/tokenizer-compat"
    touch "$out/tokenizer-compat/tokenizer.json"
  '';

  validMultiInstance = evalConfig {
    services.mist.instances = {
      gpu0 = {
        enable = true;
        package = mistPackage;
        checkpointDir = fakeStoreCheckpoint;
        listenAddress = "127.0.0.1:8080";
        cudaDeviceIndex = 0;
        maxActiveSlots = 16;
        decisionDecodeWindow = 5;
        maxDecisionSlots = 4;
      };
      gpu1 = {
        enable = true;
        package = mistPackage;
        checkpointDir = "/srv/models/qwen4-35b-a3b-nvfp4";
        listenAddress = "0.0.0.0:8081";
        cudaDeviceIndex = 1;
        ipAddressAllow = [
          "localhost"
          "10.0.0.0/24"
        ];
        openFirewall = true;
      };
      disabled = {
        enable = false;
        package = mistPackage;
        checkpointDir = "/srv/models/unused";
        listenAddress = "127.0.0.1:8080";
        cudaDeviceIndex = 0;
      };
    };
  };

  failedAssertionsOf =
    extraModule:
    lib.filter (lib.hasPrefix "services.mist") (
      map (a: a.message) (lib.filter (a: !a.assertion) (evalConfig extraModule).assertions)
    );

  duplicateListenErrors = failedAssertionsOf {
    services.mist.instances = {
      a = {
        enable = true;
        package = mistPackage;
        checkpointDir = fakeStoreCheckpoint;
        listenAddress = "127.0.0.1:8080";
        cudaDeviceIndex = 0;
      };
      b = {
        enable = true;
        package = mistPackage;
        checkpointDir = fakeStoreCheckpoint;
        listenAddress = "127.0.0.1:8080";
        cudaDeviceIndex = 1;
      };
    };
  };

  duplicateGpuErrors = failedAssertionsOf {
    services.mist.instances = {
      a = {
        enable = true;
        package = mistPackage;
        checkpointDir = fakeStoreCheckpoint;
        listenAddress = "127.0.0.1:8080";
        cudaDeviceIndex = 0;
      };
      b = {
        enable = true;
        package = mistPackage;
        checkpointDir = fakeStoreCheckpoint;
        listenAddress = "127.0.0.1:8081";
        cudaDeviceIndex = 0;
      };
    };
  };

  nonLoopbackWithoutAllowErrors = failedAssertionsOf {
    services.mist.instances.public = {
      enable = true;
      package = mistPackage;
      checkpointDir = fakeStoreCheckpoint;
      listenAddress = "0.0.0.0:8080";
      cudaDeviceIndex = 0;
    };
  };

  invalidListenErrors = failedAssertionsOf {
    services.mist.instances.bad = {
      enable = true;
      package = mistPackage;
      checkpointDir = fakeStoreCheckpoint;
      listenAddress = "not-an-address";
      cudaDeviceIndex = 0;
    };
  };

  ipv6LoopbackConfig = evalConfig {
    services.mist.instances.v6 = {
      enable = true;
      package = mistPackage;
      checkpointDir = fakeStoreCheckpoint;
      listenAddress = "[::1]:9090";
      cudaDeviceIndex = 2;
    };
  };

  gpu0Svc = validMultiInstance.systemd.services.mist-gpu0.serviceConfig;
  gpu1Svc = validMultiInstance.systemd.services.mist-gpu1.serviceConfig;

  checks = [
    (lib.assertMsg (
      (lib.filter (a: !a.assertion) validMultiInstance.assertions) == [ ]
    ) "validMultiInstance should have no failed assertions")
    (lib.assertMsg (!(validMultiInstance.systemd.services ? mist-disabled))
      "disabled instance must not generate a systemd service"
    )
    (lib.assertMsg (gpu0Svc.Type == "notify") "gpu0 must use Type=notify")
    (lib.assertMsg (gpu0Svc.DynamicUser == true) "gpu0 must use DynamicUser=true")
    (lib.assertMsg (gpu0Svc.ProtectSystem == "strict") "gpu0 must use ProtectSystem=strict")
    (lib.assertMsg (gpu0Svc.ProtectHome == true) "gpu0 must use ProtectHome=true")
    (lib.assertMsg (gpu0Svc.DevicePolicy == "closed") "gpu0 must use DevicePolicy=closed")
    (lib.assertMsg (lib.elem "/dev/nvidia0 rw" gpu0Svc.DeviceAllow)
      "gpu0 must allow /dev/nvidia0 rw"
    )
    (lib.assertMsg (!(lib.elem "/dev/nvidia1 rw" gpu0Svc.DeviceAllow))
      "gpu0 must not allow /dev/nvidia1"
    )
    (lib.assertMsg (gpu0Svc.BindReadOnlyPaths == [ ])
      "store checkpointDir must not add BindReadOnlyPaths"
    )
    (lib.assertMsg (gpu1Svc.BindReadOnlyPaths == [ "/srv/models/qwen4-35b-a3b-nvfp4" ])
      "external checkpointDir must be bind-mounted read-only"
    )
    (lib.assertMsg (gpu0Svc.IPAddressDeny == "any" && gpu0Svc.IPAddressAllow == [ "localhost" ])
      "loopback instance must default IPAddressAllow to localhost"
    )
    (lib.assertMsg (lib.hasInfix "--max-active-slots 16" gpu0Svc.ExecStart)
      "gpu0 ExecStart must pass --max-active-slots 16"
    )
    (lib.assertMsg (lib.hasInfix "--decision-decode-window 5" gpu0Svc.ExecStart)
      "gpu0 ExecStart must pass --decision-decode-window 5"
    )
    (lib.assertMsg (lib.hasInfix "--max-decision-slots 4" gpu0Svc.ExecStart)
      "gpu0 ExecStart must pass --max-decision-slots 4"
    )
    (lib.assertMsg (!(lib.hasInfix "--max-active-slots" gpu1Svc.ExecStart))
      "gpu1 ExecStart must omit --max-active-slots when null"
    )
    (lib.assertMsg (lib.hasInfix "--decision-decode-window 3" gpu1Svc.ExecStart)
      "gpu1 ExecStart must default --decision-decode-window to 3"
    )
    (lib.assertMsg (!(lib.hasInfix "--max-decision-slots" gpu1Svc.ExecStart))
      "gpu1 ExecStart must omit --max-decision-slots when null"
    )
    (lib.assertMsg (validMultiInstance.networking.firewall.allowedTCPPorts == [ 8081 ])
      "only openFirewall=true instances may open TCP ports"
    )
    (lib.assertMsg (lib.elem "CUDA_VISIBLE_DEVICES=0" gpu0Svc.Environment)
      "gpu0 must set CUDA_VISIBLE_DEVICES=0"
    )
    (lib.assertMsg (lib.elem "CUDA_CACHE_DISABLE=1" gpu0Svc.Environment)
      "gpu0 must set CUDA_CACHE_DISABLE=1"
    )
    (lib.assertMsg (ipv6LoopbackConfig.systemd.services.mist-v6.serviceConfig.IPAddressAllow == [
      "localhost"
    ]) "IPv6 loopback must default IPAddressAllow to localhost")
    (lib.assertMsg (duplicateListenErrors != [ ]) "duplicate listenAddress must fail assertions")
    (lib.assertMsg (duplicateGpuErrors != [ ]) "duplicate cudaDeviceIndex must fail assertions")
    (lib.assertMsg (nonLoopbackWithoutAllowErrors != [ ])
      "non-loopback listenAddress without ipAddressAllow must fail assertions"
    )
    (lib.assertMsg (invalidListenErrors != [ ]) "invalid listenAddress must fail assertions")
  ];
in
assert lib.all lib.id checks;
pkgs.runCommand "mist-nixos-module-eval" { } ''
  echo "All ${toString (builtins.length checks)} NixOS module evaluation assertions passed." > "$out"
''
