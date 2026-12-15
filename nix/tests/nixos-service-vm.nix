{
  pkgs,
  nixosModule,
  mistPackage,
}:
let
  # Minimal synthetic checkpoint directory with the exact 12 pinned filenames.
  syntheticCheckpoint = pkgs.runCommand "synthetic-qwen4-checkpoint" { } ''
    mkdir -p "$out/tokenizer-compat"
    for idx in $(seq -w 1 11); do
      printf 'placeholder' > "$out/model-000''${idx}-of-00011.safetensors"
    done
    cat > "$out/tokenizer-compat/tokenizer.json" <<'EOF'
    {
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [],
      "normalizer": null,
      "pre_tokenizer": null,
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {"<|im_start|>": 0, "<|im_end|>": 1, "<|endoftext|>": 2},
        "unk_token": "<|endoftext|>"
      }
    }
    EOF
  '';

  # Hermetic stand-in binary that runs under the exact NixOS module systemd unit to test
  # Type=notify, DynamicUser, ProtectSystem=strict, ProtectHome, BindReadOnlyPaths,
  # /proc/meminfo visibility, IPAddressDeny=any + IPAddressAllow=localhost, and clean SIGTERM.
  sandboxProbePackage = pkgs.writeShellApplication {
    name = "mist";
    runtimeInputs = [ pkgs.python3 ];
    text = ''
      exec python3 - "$@" <<'PY'
      import http.server
      import json
      import os
      import signal
      import socket
      import sys
      import threading

      args = sys.argv[1:]
      assert args[0] == "serve" and args[1] == "qwen4-35b-a3b", f"unexpected args: {args}"
      listen = args[args.index("--listen") + 1]
      checkpoint_dir = args[args.index("--checkpoint-dir") + 1]
      host, port_s = listen.rsplit(":", 1)
      port = int(port_s)

      # 1. Verify /proc/meminfo is readable (ProcSubset=all).
      with open("/proc/meminfo", "r", encoding="utf-8") as f:
          meminfo = f.read()
      assert "MemAvailable:" in meminfo, "/proc/meminfo missing MemAvailable"

      # 2. Verify checkpointDir is readable and strictly read-only.
      with open(os.path.join(checkpoint_dir, "tokenizer-compat", "tokenizer.json"), "r", encoding="utf-8") as f:
          json.load(f)
      try:
          with open(os.path.join(checkpoint_dir, "should-fail"), "w", encoding="utf-8") as f:
              f.write("x")
          raise AssertionError("checkpointDir was unexpectedly writable")
      except OSError:
          pass

      # 3. Verify root filesystem is strictly read-only (ProtectSystem=strict).
      try:
          with open("/var/lib/mist-should-not-write", "w", encoding="utf-8") as f:
              f.write("x")
          raise AssertionError("/var/lib was unexpectedly writable")
      except OSError:
          pass

      # 4. Verify non-loopback egress is blocked (IPAddressDeny=any, IPAddressAllow=localhost).
      egress_blocked = False
      try:
          s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
          s.connect(("192.0.2.1", 53))
          s.send(b"probe")
          s.close()
      except OSError:
          egress_blocked = True
      assert egress_blocked, "outbound non-loopback traffic was not blocked"

      # 5. Verify CUDA_VISIBLE_DEVICES and CUDA_CACHE_DISABLE environment.
      assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
      assert os.environ.get("CUDA_CACHE_DISABLE") == "1"

      def sd_notify(msg: bytes) -> None:
          notify_addr = os.environ.get("NOTIFY_SOCKET")
          assert notify_addr, "NOTIFY_SOCKET must be set for Type=notify"
          sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
          try:
              target = "\0" + notify_addr[1:] if notify_addr.startswith("@") else notify_addr
              sock.sendto(msg, target)
          finally:
              sock.close()

      class Handler(http.server.BaseHTTPRequestHandler):
          def do_GET(self):
              if self.path == "/v1/health":
                  body = json.dumps({"readiness": "ready", "uid": os.getuid()}).encode()
                  self.send_response(200)
                  self.send_header("Content-Type", "application/json")
                  self.send_header("Content-Length", str(len(body)))
                  self.end_headers()
                  self.wfile.write(body)
              else:
                  self.send_response(404)
                  self.end_headers()
          def log_message(self, fmt, *a):
              pass

      server = http.server.ThreadingHTTPServer((host, port), Handler)

      def handle_sigterm(_signum, _frame):
          sd_notify(b"STOPPING=1\n")
          threading.Thread(target=server.shutdown, daemon=True).start()

      signal.signal(signal.SIGTERM, handle_sigterm)
      signal.signal(signal.SIGINT, handle_sigterm)

      sd_notify(b"READY=1\n")
      server.serve_forever()
      server.server_close()
      PY
    '';
  };
in
pkgs.testers.runNixOSTest {
  name = "mist-nixos-service-vm";

  nodes.machine =
    { ... }:
    {
      imports = [ nixosModule ];

      environment.systemPackages = [
        mistPackage
        pkgs.binutils
        pkgs.curl
      ];

      # Copy synthetic checkpoint to an external host directory to also test BindReadOnlyPaths.
      systemd.tmpfiles.rules = [
        "d /srv/models 0755 root root -"
        "C /srv/models/qwen4 - - - - ${syntheticCheckpoint}"
        "d /run/opengl-driver/lib 0755 root root -"
        "L+ /run/opengl-driver/lib/libcuda.so.1 - - - - ${pkgs.cudaPackages_13_2.cuda_cudart}/lib/stubs/libcuda.so.1"
      ];

      services.mist.instances = {
        probe = {
          enable = true;
          package = sandboxProbePackage;
          checkpointDir = "/srv/models/qwen4";
          listenAddress = "127.0.0.1:18080";
          cudaDeviceIndex = 0;
          maxActiveSlots = 16;
        };

        real = {
          enable = true;
          package = mistPackage;
          checkpointDir = syntheticCheckpoint;
          listenAddress = "127.0.0.1:18081";
          cudaDeviceIndex = 1;
        };
      };
    };

  testScript = ''
    machine.start()
    machine.wait_for_unit("multi-user.target")

    # 1. Verify the real mist binary ELF RUNPATH points at /run/opengl-driver/lib with zero stubs.
    elf_info = machine.succeed("readelf -d $(command -v mist)")
    assert "/run/opengl-driver/lib" in elf_info, f"missing driver runpath: {elf_info}"
    assert "lib/stubs" not in elf_info, f"stub path leaked into RUNPATH: {elf_info}"

    # 2. Verify CLI exposes --checkpoint-dir without touching network or GPU.
    help_out = machine.succeed("mist serve --help")
    assert "--checkpoint-dir" in help_out, f"missing --checkpoint-dir in help: {help_out}"

    # 3. Verify hardened Type=notify probe service reached active state, runs as non-root DynamicUser,
    #    serves /v1/health over loopback, and shuts down cleanly on SIGTERM.
    machine.wait_for_unit("mist-probe.service")
    health = machine.succeed("curl --fail --silent http://127.0.0.1:18080/v1/health")
    assert '"readiness": "ready"' in health, f"unexpected health payload: {health}"
    assert '"uid": 0' not in health, f"service must not run as root: {health}"

    # 4. Verify systemd hardening score & active properties on the generated unit.
    unit_props = machine.succeed("systemctl show -p DynamicUser -p ProtectSystem -p ProtectHome -p DevicePolicy -p IPAddressDeny -p Type mist-probe.service")
    assert "DynamicUser=yes" in unit_props, f"unexpected unit props: {unit_props}"
    assert "ProtectSystem=strict" in unit_props, f"unexpected unit props: {unit_props}"
    assert "ProtectHome=yes" in unit_props, f"unexpected unit props: {unit_props}"
    assert "DevicePolicy=closed" in unit_props, f"unexpected unit props: {unit_props}"
    assert ("IPAddressDeny=any" in unit_props or "0.0.0.0/0" in unit_props), f"unexpected unit props: {unit_props}"
    assert "Type=notify" in unit_props, f"unexpected unit props: {unit_props}"

    machine.succeed("systemctl stop mist-probe.service")
    machine.succeed("test $(systemctl is-active mist-probe.service || true) = inactive")

    # 5. Verify the real mist binary inside mist-real.service runs completely offline against
    #    --checkpoint-dir, opens the read-only tokenizer, and fails only at CUDA driver init
    #    (proving zero HF cache/network attempts and full sandbox compatibility up to GPU init).
    machine.wait_until_succeeds("journalctl -u mist-real.service --no-pager | grep -q 'CudaServingDevice'")
    real_logs = machine.succeed("journalctl -u mist-real.service --no-pager")
    assert "mist loads qwen4-35b-a3b" in real_logs, f"real mist did not reach load phase: {real_logs}"
    assert "Download(" not in real_logs, f"real mist attempted HF download: {real_logs}"
    assert "CheckpointLocation(" not in real_logs, f"real mist could not read checkpointDir: {real_logs}"
    assert "Tokenizer(" not in real_logs, f"real mist could not open tokenizer: {real_logs}"
  '';
}
