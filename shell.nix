{ pkgs ? null }:

let
  # Pinned rust-overlay so stable matches the workspace toolchain and nightly
  # powers `cargo-fuzz` / libFuzzer without requiring rustup.
  rustOverlay = import (builtins.fetchTarball {
    url = "https://github.com/oxalica/rust-overlay/archive/7fa794cf6ea35b7d64455be9972fdd967d5748d5.tar.gz";
    sha256 = "085yh08zmfxh7dffhz2hji1mbp3l1vdkb6c6wgjq25kk8fsg6fy9";
  });

  resolvedPkgs =
    if pkgs != null then
      pkgs.extend rustOverlay
    else
      import <nixpkgs> { overlays = [ rustOverlay ]; };

  rustStable = resolvedPkgs.rust-bin.stable."1.100.1".default.override {
    extensions = [
      "rust-src"
      "rust-analyzer"
      "clippy"
      "rustfmt"
      "llvm-tools-preview"
    ];
  };

  rustNightly = resolvedPkgs.rust-bin.nightly."2026-12-18".minimal.override {
    extensions = [
      "rust-src"
      "llvm-tools-preview"
    ];
  };

  # Wrap `cargo-fuzz` (and helper `cargo-nightly` / `rustc-nightly`) so
  # `cargo fuzz ...` runs on the pinned Nix nightly toolchain while keeping
  # stable Rust as the shell default.
  cargoFuzzNightly = resolvedPkgs.writeShellScriptBin "cargo-fuzz" ''
    export PATH="${rustNightly}/bin:$PATH"
    export CARGO="${rustNightly}/bin/cargo"
    export RUSTC="${rustNightly}/bin/rustc"
    export RUSTUP_TOOLCHAIN="${rustNightly}"
    exec "${resolvedPkgs.cargo-fuzz}/bin/cargo-fuzz" "$@"
  '';

  cargoNightly = resolvedPkgs.writeShellScriptBin "cargo-nightly" ''
    export PATH="${rustNightly}/bin:$PATH"
    export CARGO="${rustNightly}/bin/cargo"
    export RUSTC="${rustNightly}/bin/rustc"
    export RUSTUP_TOOLCHAIN="${rustNightly}"
    exec "${rustNightly}/bin/cargo" "$@"
  '';

  rustcNightly = resolvedPkgs.writeShellScriptBin "rustc-nightly" ''
    export PATH="${rustNightly}/bin:$PATH"
    export RUSTUP_TOOLCHAIN="${rustNightly}"
    exec "${rustNightly}/bin/rustc" "$@"
  '';

  hostTriple = resolvedPkgs.stdenv.hostPlatform.config;
  clangMajor = resolvedPkgs.lib.versions.major resolvedPkgs.llvmPackages.clang.version;
in
resolvedPkgs.mkShell {
  name = "ferraid-dev";

  nativeBuildInputs = with resolvedPkgs; [
    # Nightly-wrapped libFuzzer runner (invoked as `cargo fuzz ...`)
    cargoFuzzNightly
    cargoNightly
    rustcNightly

    # Default stable Rust toolchain (pinned via rust-overlay)
    rustStable

    # Coverage (version-matched to rustStable via llvm-tools-preview)
    cargo-llvm-cov

    # Build, C oracle, bindgen, and task tooling
    just
    pkg-config
    clang
    python3
  ];

  # Do NOT list glibc.dev or linuxHeaders in buildInputs: doing so prepends
  # -isystem glibc/include ahead of libstdc++'s include/c++ directory, which
  # breaks `#include_next <stdlib.h>` when compiling C++ (e.g. libfuzzer-sys).
  # The Nix clang/gcc wrappers already supply them in the right order, and
  # BINDGEN_EXTRA_CLANG_ARGS passes them explicitly to bindgen.
  buildInputs = with resolvedPkgs; [
    liburing
  ];

  LIBCLANG_PATH = "${resolvedPkgs.llvmPackages.libclang.lib}/lib";
  BINDGEN_EXTRA_CLANG_ARGS = builtins.concatStringsSep " " [
    "-isystem ${resolvedPkgs.llvmPackages.libclang.lib}/lib/clang/${clangMajor}/include"
    "-isystem ${resolvedPkgs.glibc.dev}/include"
    "-isystem ${resolvedPkgs.linuxHeaders}/include"
  ];
  LLVM_COV = "${rustStable}/lib/rustlib/${hostTriple}/bin/llvm-cov";
  LLVM_PROFDATA = "${rustStable}/lib/rustlib/${hostTriple}/bin/llvm-profdata";
  RUST_SRC_PATH = "${rustStable}/lib/rustlib/src/rust/library";
}
