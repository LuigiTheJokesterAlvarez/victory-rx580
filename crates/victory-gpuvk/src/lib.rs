pub mod caps;
pub mod console;
mod device;
pub mod dxgi;
mod object;
pub use caps::{GpuReport, PhysicalDeviceState, PhysicalDeviceStore, inspect_gpus};
