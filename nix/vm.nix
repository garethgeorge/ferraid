{ pkgs ? import <nixpkgs> {}
, repoDir ? toString ../.
}:

let
  evalConfig = import <nixpkgs/nixos/lib/eval-config.nix>;
  nixos = evalConfig {
    system = pkgs.stdenv.hostPlatform.system;
    modules = [
      ({ config, pkgs, lib, modulesPath, ... }: {
        imports = [
          "${modulesPath}/virtualisation/qemu-vm.nix"
        ];

        networking.hostName = "ferraid-vm";
        system.stateVersion = "25.05";

        # Headless serial console VM
        virtualisation = {
          memorySize = 6144;
          cores = 4;
          diskSize = 16384;
          graphics = false;
          sharedDirectories.repo = {
            source = repoDir;
            target = repoDir;
          };
        };

        # Kernel modules required by ferraid and ferraid-test
        boot.kernelModules = [
          "ublk_drv"
          "dm_mod"
          "dm_flakey"
          "dm_dust"
          "dm_delay"
        ];

        # Keep boot quiet so test output on ttyS0 is clean
        boot.kernelParams = [
          "console=ttyS0"
          "quiet"
          "loglevel=3"
        ];

        # Tools needed by ferraid-test conformance suites
        environment.systemPackages = with pkgs; [
          bash
          coreutils
          e2fsprogs
          xfsprogs
          lvm2
          util-linux
          procps
          iproute2
          strace
        ];

        # Groups used by PeerCred conformance tests
        users.groups.ferraid = {};
        users.groups."ferraid-mon" = {};

        # Passwordless root login on serial console for `just vm-shell`
        services.getty.autologinUser = "root";

        # Ephemeral command runner: if /run/vmrun (9p tag `vmrun`) has cmd.sh,
        # execute it on ttyS0, record exit code, and power off.
        systemd.services.ferraid-runner = {
          description = "Run ephemeral ferraid test command";
          wantedBy = [ "multi-user.target" ];
          after = [ "local-fs.target" "systemd-modules-load.service" "systemd-udevd.service" ];
          before = [ "getty.target" "serial-getty@ttyS0.service" ];
          serviceConfig = {
            Type = "oneshot";
            StandardInput = "null";
            StandardOutput = "tty";
            StandardError = "tty";
            TTYPath = "/dev/ttyS0";
            RemainAfterExit = true;
          };
          path = config.environment.systemPackages;
          script = ''
            mkdir -p /run/vmrun
            if mount -t 9p -o trans=virtio,version=9p2000.L,msize=104857600 vmrun /run/vmrun 2>/dev/null; then
              if [ -f /run/vmrun/cmd.sh ]; then
                set +e
                bash /run/vmrun/cmd.sh
                rc=$?
                echo "$rc" > /run/vmrun/exit_code
                sync
                umount /run/vmrun || true
                systemctl poweroff --no-block
                exit 0
              fi
            fi
          '';
        };
      })
    ];
  };
in
nixos.config.system.build.vm
