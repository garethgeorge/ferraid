{ pkgs ? null }:

let
  # Pinned rust-overlay so stable matches the workspace toolchain without
  # requiring rustup; `cargo-bolero` runs coverage-guided fuzzing on stable.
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

  hostTriple = resolvedPkgs.stdenv.hostPlatform.config;
  clangMajor = resolvedPkgs.lib.versions.major resolvedPkgs.llvmPackages.clang.version;
in
resolvedPkgs.mkShell {
  name = "ferraid-dev";

  nativeBuildInputs = with resolvedPkgs; [
    # Default stable Rust toolchain (pinned via rust-overlay)
    rustStable

    # Coverage-guided fuzzing runner (pure stable default; opt-in ASan via --rustc-bootstrap)
    cargo-bolero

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
  # breaks `#include_next <stdlib.h>` when compiling C++ (e.g. bolero-libfuzzer).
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
