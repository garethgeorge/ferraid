//! [`DiskRef`]: the array-wide member identifier (role + role-local index).

/// Identifies one member disk of the array. Serde value type: appears in
/// status reports carried over the wire.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DiskRef {
    /// Data disk `n` (0-based).
    Data(u32),
    /// Parity disk `n` (0-based).
    Parity(u32),
}
