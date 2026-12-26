//! Pure, clock-free wire protocol and observability schema crate shared by the
//! daemon, CLI/TUI, coordinator, and deterministic simulator.
//!
//! Defines versioned NDJSON RPC envelopes ([`rpc`]: `WireRequest`/`WireResponse`,
//! `RpcRequest`/`RpcResponse`, `RpcErrorCode`, `ConflictReason`, and stateless
//! `PreviewPlan -> Execute` schemas), the single shared status document
//! ([`status`]: `ArrayStatus`, `StatusInfo`, `VdevStatus`, `JobHandle`,
//! `JobTerminalState`), and pure telemetry math ([`telemetry`], [`sampler`]:
//! `LatencyHist`, `RateWindow`, `write_amp_x100`, `TelemetrySampler`).

pub mod rpc;
pub mod sampler;
pub mod status;
pub mod telemetry;
