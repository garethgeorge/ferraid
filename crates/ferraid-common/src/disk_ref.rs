//! [`DiskRef`]: the array-wide member identifier (role + role-local index).

/// Identifies one member disk of the array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiskRef {
    /// Data disk `n` (0-based).
    Data(u32),
    /// Parity disk `n` (0-based).
    Parity(u32),
}
