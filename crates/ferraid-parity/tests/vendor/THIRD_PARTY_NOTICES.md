# Third-Party Notices (`ferraid-parity` test oracle)

This directory vendors a minimal unmodified subset of **Intel ISA-L** solely as
an external compiled C oracle for differential tests in
`crates/ferraid-parity/tests/c_reference_compat.rs`. It is **not** linked into
the `ferraid-parity` library, is not required to build the workspace, and is
only compiled by the integration test binary when a C compiler (`CC` or `cc`) is
present.

## Intel Intelligent Storage Acceleration Library (ISA-L)

- **Upstream repository:** https://github.com/intel/isa-l
- **Pinned commit:** `5f6e81769311885a227c13ebebd9e3844663201e`
- **SPDX License:** `BSD-3-Clause` (see `isa-l/LICENSE`)
- **Compatibility note:** The 3-clause BSD license is permissive and
  unambiguously compatible with Ferraid's `GPL-3.0-or-later` license.
- **Vendored files (verbatim, unmodified):**
  - `isa-l/LICENSE` (`LICENSE`)
  - `isa-l/ec_base.c` (`erasure_code/ec_base.c`)
  - `isa-l/ec_base.h` (`erasure_code/ec_base.h`)
  - `isa-l/erasure_code.h` (`include/erasure_code.h`)
  - `isa-l/gf_vect_mul.h` (`include/gf_vect_mul.h`)
  - `isa-l/isal_api.h` (`include/isal_api.h`)

## Original Ferraid Test Harness

- `oracle_driver.c` is original Ferraid test code licensed under
  `GPL-3.0-or-later`. It wraps the unmodified Intel ISA-L C routines above over
  a simple binary stdin/stdout protocol so the Rust test suite can verify
  `ferraid-parity` without `unsafe` Rust or `build.rs`.
