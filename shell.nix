{ pkgs ? import <nixpkgs> {} }:

let
  clangMajor = pkgs.lib.versions.major pkgs.llvmPackages.clang.version;
in
pkgs.mkShell {
  name = "ferraid-dev";

  nativeBuildInputs = with pkgs; [
    # Rust toolchain
    rustc
    cargo
    clippy
    rustfmt
    rust-analyzer

    # Coverage (LLVM version matched to pkgs.rustc)
    cargo-llvm-cov
    rustc.llvmPackages.llvm

    # Build & task tooling
    just
    pkg-config
    clang
    python3
  ];

  buildInputs = with pkgs; [
    liburing
    linuxHeaders
    glibc.dev
  ];

  LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
  BINDGEN_EXTRA_CLANG_ARGS = builtins.concatStringsSep " " [
    "-isystem ${pkgs.llvmPackages.libclang.lib}/lib/clang/${clangMajor}/include"
    "-isystem ${pkgs.glibc.dev}/include"
    "-isystem ${pkgs.linuxHeaders}/include"
  ];
  LLVM_COV = "${pkgs.rustc.llvmPackages.llvm}/bin/llvm-cov";
  LLVM_PROFDATA = "${pkgs.rustc.llvmPackages.llvm}/bin/llvm-profdata";
  RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
}
