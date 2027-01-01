# `ferraid-parity`

Standalone, `#![forbid(unsafe_code)]`, portable-SIMD `GF(2^8)` positional parity engine supporting up to 3 parity shards (`P`, `Q`, `R`) over `1..=255` data disks (`DataSlot(0..=254)`).

Its arithmetic is **bit-for-bit identical** to:
- **Linux kernel `lib/raid6`** & **Unraid / `qvr/nonraid` `nonraid6_pq`** for `P` and `Q` (with 0-based `DataSlot(s) = unraid_slot - 1`), and
- **OpenZFS `raidz3`** (`vdev_raidz_math_scalar.c`) for `P`, `Q`, and `R` (with fixed ascending slot exponents $s_i$ rather than OpenZFS's descending $N - 1 - i$).

---

## 1. Finite Field & Code Specification

### Field Definition

All non-XOR parity arithmetic operates byte-wise in the finite field:

$$\mathrm{GF}(2^8) = \mathrm{GF}(2)[x] \;/\; (x^8 + x^4 + x^3 + x^2 + 1)$$

- **Primitive polynomial:** `0x11d` ($x^8 + x^4 + x^3 + x^2 + 1$), giving overflow reduction mask `0x1d` (`xtime(x) = (x << 1) ^ ((x & 0x80) ? 0x1d : 0)`).
- **Primitive generator:** $g = x = \text{0x02}$. Because $0x11d$ is primitive and $g = 0x02$ generates the entire multiplicative group $\mathrm{GF}(2^8)^\times$, $g$ has **multiplicative order $2^8 - 1 = 255$**: $g^0, g^1, \dots, g^{254}$ are all 255 distinct non-zero elements of $\mathrm{GF}(2^8)$, and $g^{255} = g^0 = 1$.
- **Why slot `255` is forbidden:** Assigning `DataSlot(255)` alongside `DataSlot(0)` would give both disks identical coefficients ($g^{255} = g^0 = 1$), making their `P+Q` and `P+Q+R` erasure matrices singular. `DataSlot::new(255)` therefore rejects `255` with `ParityError::InvalidDataSlot { slot: 255 }`, bounding data slots to `0..=254` (`MAX_DATA_DISKS = 255`).

### Encoding Equations

For data shards $\{D_i\}$ assigned distinct slots $s_i \in \{0, \dots, 254\}$ (`DataSlot`), each byte offset $k$ is encoded independently across the three parity kinds (`ParityKind`):

- **`P` (`ParityKind::P`, slot `0`, coefficient $1$):**
  $$P = \bigoplus_i D_i$$
- **`Q` (`ParityKind::Q`, slot `1`, coefficient $2^{s_i}$):**
  $$Q = \bigoplus_i 2^{s_i} \cdot D_i$$
- **`R` (`ParityKind::R`, slot `2`, coefficient $4^{s_i}$):**
  $$R = \bigoplus_i 4^{s_i} \cdot D_i = \bigoplus_i (2^{s_i})^2 \cdot D_i$$

### MDS Proof for $\{1, 2^s, 4^s\}$ over $s \in \{0, \dots, 254\}$

Let $x_i = 2^{s_i}$. Since $s_i \in \{0, \dots, 254\}$ are distinct and $\mathrm{ord}(2) = 255$, the field elements $x_i \in \mathrm{GF}(2^8)^\times$ are all **non-zero and pairwise distinct**. Every $k \times k$ submatrix ($k \in \{1, 2, 3\}$) of the parity-check rows $[1, x_i, x_i^2]^T$ is invertible:

1. **$k = 1$ (any single parity `{P}`, `{Q}`, or `{R}`):**
   $1 \neq 0$, $x_a \neq 0$, and $x_a^2 \neq 0$ because $x_a \in \mathrm{GF}(2^8)^\times$.
2. **$k = 2$, `{P, Q}`:**
   $$\det \begin{bmatrix} 1 & 1 \\ x_a & x_b \end{bmatrix} = x_b \oplus x_a \neq 0 \quad (x_a \neq x_b).$$
3. **$k = 2$, `{Q, R}`:**
   $$\det \begin{bmatrix} x_a & x_b \\ x_a^2 & x_b^2 \end{bmatrix} = x_a x_b (x_b \oplus x_a) \neq 0 \quad (x_a, x_b \neq 0,\; x_a \neq x_b).$$
4. **$k = 2$, `{P, R}` (the non-trivial case!):**
   $$\det \begin{bmatrix} 1 & 1 \\ x_a^2 & x_b^2 \end{bmatrix} = x_b^2 \oplus x_a^2 = (x_b \oplus x_a)^2 \neq 0$$
   because squaring ($x \mapsto x^2$) is the **Frobenius automorphism** in characteristic $2$, which is injective over $\mathrm{GF}(2^8)$: $(a \oplus b)^2 = a^2 \oplus 2ab \oplus b^2 = a^2 \oplus b^2$.
   *(By contrast, a hypothetical 4th Vandermonde row $8^{s} = x^3$ is **not** MDS over all $255$ slots: $\gcd(3, 255) = 3$, so $x^3 = (x \cdot g^{85})^3$, causing `{P, S}` submatrices to become singular whenever $s_b \equiv s_a \pmod{85}$!)*
5. **$k = 3$, `{P, Q, R}`:**
   $$\det \begin{bmatrix} 1 & 1 & 1 \\ x_a & x_b & x_c \\ x_a^2 & x_b^2 & x_c^2 \end{bmatrix} = (x_b \oplus x_a)(x_c \oplus x_a)(x_c \oplus x_b) \neq 0$$
   since it is a standard Vandermonde matrix with distinct nodes $x_a, x_b, x_c$.

---

## 2. Upstream C Code Mapping

### Linux Kernel `lib/raid6/` & Unraid / `qvr/nonraid` (`nonraid6_pq`)

| Upstream Symbol / File | Purpose in C | `ferraid-parity` Equivalent |
|---|---|---|
| `lib/raid6/int.uc`: `SHLBYTE` / `MASK(v) & NBYTES(0x1d)` | Multiply byte lanes by `0x02` mod `0x11d` | `gf256::gf_xtime` (`(x << 1) ^ if x & 0x80 != 0 { 0x1d } else { 0 }`) |
| `lib/raid6/int.uc`: `raid6_int$#_gen_syndrome` | Horner loop `z = z0 - 1` down to `0` (`Q = xor 2^z * dptr[z]`, `P = xor dptr[z]`) | `ParityCode::solve` with `DataSlot(z)` and `[ParityKind::P, ParityKind::Q]` |
| `lib/raid6/tables.c`: `raid6_gfexp[256]`, `raid6_gfinv[256]`, `raid6_gfmul[256][256]` | Precomputed antilog, inverse, and `GF(2^8)` multiply tables | `gf256::GF_EXP` (doubled 512-entry table), `gf_inv`, `gf_mul` |
| `lib/raid6/recov.c`: `raid6_2data_recov` | 2-data erasure recovery using `pbmul = (1 ^ 2^{b-a})^{-1}` & `qmul = (2^a ^ 2^b)^{-1}` | `ParityCode::solve` (`m_d == 2` Gauss-Jordan over `{P, Q}`) |
| `lib/raid6/recov.c`: `raid6_datap_recov` | 1-data + `P` recovery using `qmul = 2^{-a}` & re-XOR for `P` | `ParityCode::solve` (`m_d == 1` on `Q` + re-encode `P`) |
| `lib/raid6/avx2.c`, `lib/raid6/neon.uc` | Split-nibble 4-bit LUTs (`vpshufb` / `vqtbl1q_u8`) | `gf256::{MUL_LO, MUL_HI}` + `simd::Dispatch::{mul_acc_or_verify, rmw_delta}` register-fused kernels via `fearless_simd::swizzle_dyn_within_blocks` |
| Unraid / `qvr/nonraid` (`nonraid6_pq` 30-slot map) | `slot 0 = P`, `slot 1..=28 -> dptr[slot - 1]`, `slot 29 = Q`; empty slots = zero | `ParityKind::P`, `DataSlot(unraid_slot - 1)` (`0..=27`), `ParityKind::Q` (sparse slots contribute `0`) |

**Unraid `disk1` invariant:** In Unraid, `disk1` is at 1-based slot `1`, which maps to `DataSlot(0)` ($e = 0 \implies 2^0 = 1$). When `disk1` is the sole active data disk in a dual-parity (`P+Q`) array, `P == Q == D_disk1` (3-way mirror). Placing that disk in `disk2` (`DataSlot(1)`) yields $Q = 2 \cdot D_{\text{disk2}} \neq P$.

### OpenZFS `module/zfs/vdev_raidz_math_scalar.c` (`raidz3`)

| OpenZFS C Symbol | Purpose in OpenZFS | `ferraid-parity` Equivalent & Difference |
|---|---|---|
| `VDEV_RAIDZ_MUL_2(x)` | Byte-lane `x * 2 mod 0x11d` (`0x1d` reduction) | `gf256::gf_xtime` |
| `VDEV_RAIDZ_MUL_4(x)` | `VDEV_RAIDZ_MUL_2(VDEV_RAIDZ_MUL_2(x))` (`x * 4 mod 0x11d`) | `gf_coeff(ParityKind::R, slot)` ($4^{s_i} = 2^{2 s_i \bmod 255}$) |
| `vdev_raidz_generate_pqr` | Horner loop `col = 1..N-1`: `p ^= d; q = MUL_2(q) ^ d; r = MUL_4(r) ^ d;` | Same `{1, 2^e, 4^e}` generator powers; **reversed** exponent assignment |
| `vdev_raidz_reconstruct_pqr` | 1/2/3-column `GF(2^8)` erasure recovery over `{P, Q, R}` | `ParityCode::solve` (arbitrary subset of `{P, Q, R}`, data and/or parity) |

**Descending ($N - 1 - i$) vs. Ascending ($s_i$) Slot Order:**
OpenZFS `vdev_raidz_generate_pqr` starts its Horner accumulator at `data[0]` and multiplies by `2` / `4` at each subsequent column `1..N-1`. That assigns descending exponents $e_i = N - 1 - i$ (`data[0]` gets $2^{N-1}$, `data[N-1]` gets $2^0 = 1$). Because ZFS RAIDZ vdevs are fixed-width, changing $N$ never happens in-place.

Ferraid instead follows Linux `lib/raid6` / Unraid by indexing each data disk with a **permanent 0-based `DataSlot(s_i)`** and assigning ascending exponent $s_i$ (`DataSlot(0)` always has $2^0 = 1$, `DataSlot(1)` always has $2^1 = 2$, etc.). Adding a new data disk in slot $N$ or leaving sparse gaps between slots **never shifts existing disks' parity coefficients**. Passing data columns in descending slot order `[slot_max, ..., slot_0]` (zero-filling any empty slots) to OpenZFS `vdev_raidz_generate_pqr` yields bit-for-bit identical `P`, `Q`, and `R`.

---

## 3. SIMD Dispatch & C Oracle Verification

Vector inner loops use `fearless_simd` for a single portable runtime-dispatched implementation (AVX-512 / AVX2 / SSE4.2 / NEON / WASM / scalar fallback) with zero `unsafe`.

`tests/c_reference_compat.rs` cross-validates `P`/`Q`/`R` encoding and erasure recovery against the vendored Intel ISA-L (`BSD-3-Clause`) C reference implementation.

## 4. Type-Safe, Order-Independent API

All [`ParityCode`](src/codec.rs) operations (`solve`, `verify`, and `update`) take `&self`, pair every data buffer explicitly with its [`DataSlot`], index parity roles with [`Parities<T>`], accept data slices in **any order**, validate exact topology membership, and perform **zero steady-state heap allocations**:

```rust
use ferraid_parity::{
    DataShard, DataSlot, Parities, ParityCode, ParityKind, ShardRole, SolveRequest, UpdateRequest,
    VerifyRequest,
};

let d0 = DataSlot::new(0)?;
let d4 = DataSlot::new(4)?; // sparse Unraid-style slot gap (slots 1..=3 empty)

let code = ParityCode::with_slots(&[d0, d4], &[ParityKind::P, ParityKind::Q, ParityKind::R])?;

let s0 = [0x11u8; 64];
let s4 = [0x42u8; 64];
let mut p = [0u8; 64];
let mut q = [0u8; 64];
let mut r = [0u8; 64];

// Encode in arbitrary data shard order via `solve`.
code.solve(SolveRequest {
    data: &mut [
        DataShard::new(d4, ShardRole::Input(&s4)),
        DataShard::new(d0, ShardRole::Input(&s0)),
    ],
    parity: Parities {
        p: ShardRole::Output(&mut p),
        q: ShardRole::Output(&mut q),
        r: ShardRole::Output(&mut r),
    },
})?;

// Verify consistency (non-short-circuiting; supports healthy and degraded arrays).
assert!(code.verify(VerifyRequest {
    data: &[DataShard::new(d0, Some(&s0)), DataShard::new(d4, Some(&s4))],
    parity: Parities {
        p: Some(&p),
        q: Some(&q),
        r: Some(&r),
    },
})?);

// Single-disk in-place RMW parity delta update (O(1) in data disk count;
// `delta = old ^ new` is computed in registers and `old` is never mutated).
let new_s4 = [0x99u8; 64];
code.update(UpdateRequest {
    slot: d4,
    old: &s4,
    new: &new_s4,
    parity: Parities {
        p: Some(&mut p),
        q: Some(&mut q),
        r: Some(&mut r),
    },
})?;

// Reconstruct up to P missing shards (here d0, d4, and Q simultaneously).
let mut rec_d0 = [0u8; 64];
let mut rec_d4 = [0u8; 64];
let mut rec_q = [0u8; 64];
code.solve(SolveRequest {
    data: &mut [
        DataShard::new(d4, ShardRole::Output(&mut rec_d4)),
        DataShard::new(d0, ShardRole::Output(&mut rec_d0)),
    ],
    parity: Parities {
        p: ShardRole::Input(&p),
        q: ShardRole::Output(&mut rec_q),
        r: ShardRole::Input(&r),
    },
})?;
assert_eq!(rec_d0, s0);
assert_eq!(rec_d4, new_s4);
assert_eq!(rec_q, q);
# Ok::<(), ferraid_parity::ParityError>(())
```
