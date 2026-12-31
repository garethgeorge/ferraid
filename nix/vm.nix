{ pkgs ? import <nixpkgs> {}
, repoDir ? toString ../.
, memorySize ? 6144
, cores ? 4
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
          memorySize = memorySize;
          cores = cores;
          diskSize = 16384;
          graphics = false;
          msize = 512000;
          qemu.networkingOptions = lib.mkForce [ "-nic" "none" ];
          qemu.virtioKeyboard = false;
          sharedDirectories.repo = {
            source = repoDir;
            target = repoDir;
          };
        };

        # Trim boot & I/O overhead for ephemeral test runs
        nix.enable = false;
        networking.useDHCP = false;
        networking.firewall.enable = false;
        systemd.oomd.enable = false;
        services.logrotate.enable = false;
        documentation.enable = false;
        documentation.nixos.enable = false;
        documentation.man.enable = false;

        # Kernel modules required by ferraid and ferraid-test
        boot.kernelModules = [
          "ublk_drv"
          "dm_mod"
          "dm_flakey"
          "dm_dust"
          "dm_delay"
          "dm_log_writes"
          "virtio_scsi"
        ];
        boot.extraModprobeConfig = "options null_blk nr_devices=0";
        boot.kernel.sysctl = {
          "kernel.perf_event_paranoid" = -1;
          "kernel.kptr_restrict" = 0;
        };

        # Keep boot quiet so test output on ttyS0 is clean
        boot.kernelParams = [
          "console=ttyS0"
          "quiet"
          "loglevel=3"
          "audit=0"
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
          fio
          python3
          config.boot.kernelPackages.perf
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
            if mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000 vmrun /run/vmrun 2>/dev/null; then
              if [ -f /run/vmrun/cmd.sh ]; then
                set +e
                bash /run/vmrun/cmd.sh
                rc=$?
                echo "$rc" > /run/vmrun/exit_code
                sync
                umount /run/vmrun || true
                ${pkgs.systemd}/bin/systemctl --force --force poweroff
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
