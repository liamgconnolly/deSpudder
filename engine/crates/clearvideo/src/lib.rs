//! ClearVideo engine: enhancement (Vulkan pre-chain, NPU backbone + SVDLUT, Vulkan post-chain) of decoded frames.
//! The binary (`main.rs`) is the `offline` replay over these modules.

pub mod face;
pub mod hands;
pub mod look;
pub mod offline;
pub mod pipeline;
pub mod spool;
pub mod state;
pub mod stats;
