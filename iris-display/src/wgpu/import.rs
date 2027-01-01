//! Host memory imported into the device as storage buffers, so a kernel reads and writes it
//! where the CPU does. A range over one binding's size is imported as several slices, bound as a
//! binding array. `None` where the device cannot import: the caller keeps its own copy.

use std::num::NonZeroU32;
use std::sync::Arc;

use super::device::Gpu;

#[cfg(any(target_os = "linux", target_os = "windows", test))]
/// Largest guest address range the 32-bit byte offsets in the kernels reach.
const MAX_LEN: u64 = 0xFFFF_F000;

/// `(offset, size)` of each slice of `len` bytes cut at `slice_bytes`; the last may be shorter.
/// Empty for `len == 0` or `slice_bytes == 0`.
pub fn plan_slices(len: u64, slice_bytes: u64) -> Vec<(u64, u64)> {
    if slice_bytes == 0 {
        return Vec::new();
    }
    (0..len.div_ceil(slice_bytes)).map(|i| (i * slice_bytes, slice_bytes.min(len - i * slice_bytes))).collect()
}

/// Host memory the GPU reads and writes in place, as `slice_count()` storage buffers.
pub struct ImportedMemory {
    len: u64,
    slice_bytes: u64,
    buffers: Vec<wgpu::Buffer>,
    gpu: Arc<Gpu>,
}

impl ImportedMemory {
    /// Import `len` bytes at `ptr`, cut at the device's slice size. `Ok(None)`: the device cannot
    /// import, or needs more slices than it can bind. A `len` over `0xFFFF_F000` is an `Err`: the
    /// kernels' byte offsets are 32 bits, so RAM past 4 GiB (an 8 GiB Octane2) is out of reach.
    ///
    /// `owner` is what keeps the memory mapped. It is dropped once the device can no longer reach
    /// it: at once if nothing is imported, otherwise after the value is dropped and the work
    /// submitted with it has finished. That can be on a wgpu thread, so its drop must not call
    /// into the device.
    ///
    /// # Safety
    /// `ptr..ptr + len` must stay mapped and unmoved until `owner` is dropped, and the caller
    /// must order its own accesses against the GPU's: the device reads and writes it concurrently.
    pub unsafe fn new<O: Send + Sync + 'static>(gpu: &Arc<Gpu>, label: &str, ptr: *mut u8, len: u64, owner: O) -> Result<Option<ImportedMemory>, String> {
        let Some(h) = gpu.caps.host_import else { return Ok(None) };
        Self::with_slice_bytes(gpu, label, ptr, len, h.slice_bytes, owner)
    }

    /// As `new`, with slices of `slice_bytes` (a power of two between the import alignment and
    /// the device's slice size).
    ///
    /// # Safety
    /// As `new`.
    pub unsafe fn with_slice_bytes<O: Send + Sync + 'static>(gpu: &Arc<Gpu>, label: &str, ptr: *mut u8, len: u64, slice_bytes: u64, owner: O) -> Result<Option<ImportedMemory>, String> {
        let Some(h) = gpu.caps.host_import else { return Ok(None) };
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = (h, label, ptr, len, slice_bytes, owner);
            Ok(None)
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            if len == 0 || len > MAX_LEN {
                return Err(format!("{label}: import length {len:#x} is not in 1..={MAX_LEN:#x}"));
            }
            if h.alignment == 0 || ptr as u64 % h.alignment != 0 || len % h.alignment != 0 {
                return Err(format!("{label}: import {ptr:p}+{len:#x} is not a multiple of {:#x}", h.alignment));
            }
            if !slice_bytes.is_power_of_two() || slice_bytes < h.alignment || slice_bytes > h.slice_bytes {
                return Err(format!("{label}: slice size {slice_bytes:#x} is not a power of two in {:#x}..={:#x}", h.alignment, h.slice_bytes));
            }
            let plan = plan_slices(len, slice_bytes);
            if plan.len() as u64 > h.max_slices as u64 {
                return Ok(None);
            }
            let Some(buffers) = vk::import(gpu, label, ptr, &plan, Arc::new(owner))? else { return Ok(None) };
            Ok(Some(ImportedMemory { len, slice_bytes, buffers, gpu: Arc::clone(gpu) }))
        }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn slice_bytes(&self) -> u64 {
        self.slice_bytes
    }

    /// log2 of `slice_bytes()`.
    pub fn slice_shift(&self) -> u32 {
        self.slice_bytes.trailing_zeros()
    }

    pub fn slice_count(&self) -> u32 {
        self.buffers.len() as u32
    }

    pub fn buffers(&self) -> &[wgpu::Buffer] {
        &self.buffers
    }

    /// The compute-stage read-write storage binding array that `bind_group` fills.
    pub fn layout_entry(&self, binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: NonZeroU32::new(self.slice_count()),
        }
    }

    pub fn bind_group(&self, label: &str, layout: &wgpu::BindGroupLayout, binding: u32) -> wgpu::BindGroup {
        let slices: Vec<wgpu::BufferBinding> = self.buffers.iter().map(|buffer| wgpu::BufferBinding { buffer, offset: 0, size: None }).collect();
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::BufferArray(&slices) }],
        })
    }

    /// The shader defines the memory library files need.
    pub fn defines(&self) -> [(&'static str, u32); 3] {
        [("MEM_SLICE_SHIFT", self.slice_shift()), ("MEM_SLICES", self.slice_count()), ("MEM_BYTES", self.len as u32)]
    }
}

impl Drop for ImportedMemory {
    fn drop(&mut self) {
        // Bind groups may outlive us: let go once the GPU is done, not when they do.
        for b in &self.buffers {
            b.destroy();
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vk {
    use std::sync::Arc;

    use ash::vk;

    use super::Gpu;

    /// The Vulkan objects behind the slices. Never maps: the memory is the caller's.
    struct Raw<O> {
        device: ash::Device,
        buffers: Vec<vk::Buffer>,
        memories: Vec<vk::DeviceMemory>,
        _owner: Arc<O>,
    }

    impl<O> Drop for Raw<O> {
        /// Buffers before the memory they are bound to, and the owner last.
        fn drop(&mut self) {
            // SAFETY: made on this device, and no submitted work reaches them: wgpu has dropped the
            // buffer that holds this, or the import failed before making one.
            unsafe {
                for b in self.buffers.drain(..) {
                    self.device.destroy_buffer(b, None);
                }
                for m in self.memories.drain(..) {
                    self.device.free_memory(m, None);
                }
            }
        }
    }

    /// One buffer per `(offset, size)` of the plan over `ptr`, bound to imported host memory.
    /// `Ok(None)` when not Vulkan or no host-coherent memory type fits a slice.
    ///
    /// # Safety
    /// `ptr` and the plan satisfy `ImportedMemory::with_slice_bytes`'s checks and contract.
    pub unsafe fn import<O: Send + Sync + 'static>(gpu: &Arc<Gpu>, label: &str, ptr: *mut u8, plan: &[(u64, u64)], owner: Arc<O>) -> Result<Option<Vec<wgpu::Buffer>>, String> {
        let Some(hal) = gpu.device.as_hal::<wgpu::hal::api::Vulkan>() else { return Ok(None) };
        let device = hal.raw_device().clone();
        let instance = hal.shared_instance().raw_instance();
        let props = instance.get_physical_device_memory_properties(hal.raw_physical_device());
        let host = ash::ext::external_memory_host::Device::new(instance, &device);
        drop(hal);

        let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // A slice's buffer and memory, which its wgpu buffer owns; slices share the owner.
        let mut slices = Vec::with_capacity(plan.len());
        let err = |what: &str, e: vk::Result| format!("{label}: {what}: {e}");
        for &(offset, size) in plan {
            let p = ptr.add(offset as usize);
            let mut raw = Raw { device: device.clone(), buffers: Vec::new(), memories: Vec::new(), _owner: Arc::clone(&owner) };
            let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
            (host.fp().get_memory_host_pointer_properties_ext)(device.handle(), handle, p as *const _, &mut hp)
                .result()
                .map_err(|e| err("memory host pointer properties", e))?;
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .push_next(&mut ext);
            let buffer = device.create_buffer(&info, None).map_err(|e| err("create buffer", e))?;
            raw.buffers.push(buffer);
            let req = device.get_buffer_memory_requirements(buffer);
            let bits = req.memory_type_bits & hp.memory_type_bits;
            let types = &props.memory_types[..props.memory_type_count as usize];
            let Some(index) = types.iter().enumerate().position(|(i, t)| bits & (1 << i) != 0 && t.property_flags.contains(want)) else {
                return Ok(None);
            };
            if req.size > size {
                return Err(format!("{label}: a {size:#x}-byte slice needs {:#x} bytes of memory", req.size));
            }
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(handle).host_pointer(p as *mut _);
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(index as u32).push_next(&mut import);
            let memory = device.allocate_memory(&alloc, None).map_err(|e| err("import memory", e))?;
            raw.memories.push(memory);
            device.bind_buffer_memory(buffer, memory, 0).map_err(|e| err("bind buffer", e))?;
            slices.push((buffer, size, raw));
        }
        // wgpu drops each buffer once no submitted work reaches it, which frees its slice.
        let buffers = slices
            .into_iter()
            .map(|(b, size, raw)| {
                gpu.device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(
                    wgpu::hal::vulkan::Buffer::from_raw_externally_owned(b, Box::new(move || drop(raw))),
                    &wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                )
            })
            .collect();
        Ok(Some(buffers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::device::GpuOptions;

    const KIB: u64 = 1024;

    fn gpu(options: GpuOptions) -> Option<Arc<Gpu>> {
        match Gpu::new(&options, Box::new(|_| {})) {
            Ok(g) => Some(g),
            Err(e) => {
                if super::super::test_gpu::required() {
                    panic!("no GPU: {e}")
                }
                eprintln!("skipped: {e}");
                None
            }
        }
    }

    fn importing_gpu() -> Option<Arc<Gpu>> {
        let gpu = gpu(GpuOptions::default())?;
        if gpu.caps.host_import.is_none() {
            if super::super::test_gpu::required() {
                panic!("no host import on {}", gpu.caps);
            }
            eprintln!("skipped: no host import on {}", gpu.caps);
            return None;
        }
        Some(gpu)
    }

    /// A zeroed, 4096-aligned allocation.
    struct Aligned(*mut u8, std::alloc::Layout);

    // SAFETY: plain memory, freed on whichever thread drops it.
    unsafe impl Send for Aligned {}
    unsafe impl Sync for Aligned {}

    impl Aligned {
        fn new(len: usize) -> Aligned {
            let layout = std::alloc::Layout::from_size_align(len, 4096).unwrap();
            // SAFETY: non-zero size.
            let p = unsafe { std::alloc::alloc_zeroed(layout) };
            assert!(!p.is_null());
            Aligned(p, layout)
        }
    }

    impl Drop for Aligned {
        fn drop(&mut self) {
            // SAFETY: allocated with this layout.
            unsafe { std::alloc::dealloc(self.0, self.1) }
        }
    }

    #[test]
    fn plan_slices_cuts_exactly_and_keeps_a_short_tail() {
        assert_eq!(plan_slices(256, 64), [(0, 64), (64, 64), (128, 64), (192, 64)]);
        assert_eq!(plan_slices(200, 64), [(0, 64), (64, 64), (128, 64), (192, 8)]);
        assert_eq!(plan_slices(64, 64), [(0, 64)]);
        assert_eq!(plan_slices(10, 64), [(0, 10)]);
        assert!(plan_slices(0, 64).is_empty());
        assert!(plan_slices(64, 0).is_empty());
    }

    #[test]
    fn importing_four_slices_describes_them_and_leaves_memory_alone() {
        let Some(gpu) = importing_gpu() else { return };
        let len = 256 * KIB as usize;
        let mem = Aligned::new(len);
        // SAFETY: the allocation is len bytes.
        let host = unsafe { std::slice::from_raw_parts_mut(mem.0, len) };
        for (i, b) in host.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        let want = host.to_vec();
        {
            // SAFETY: the allocation outlives the import, which drops at the end of this block.
            let Some(imp) = (unsafe { ImportedMemory::with_slice_bytes(&gpu, "test", mem.0, len as u64, 64 * KIB, ()) }).unwrap() else {
                eprintln!("skipped: no coherent memory for host pointers on {}", gpu.caps);
                return;
            };
            assert_eq!((imp.len(), imp.slice_bytes(), imp.slice_shift(), imp.slice_count()), (len as u64, 64 * KIB, 16, 4));
            assert!(imp.buffers().iter().all(|b| b.size() == 64 * KIB));
            assert_eq!(imp.defines(), [("MEM_SLICE_SHIFT", 16), ("MEM_SLICES", 4), ("MEM_BYTES", len as u32)]);
            let entry = imp.layout_entry(0);
            assert_eq!(entry.count, NonZeroU32::new(4));
            let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("test"), entries: &[entry] });
            let _group = imp.bind_group("test", &layout, 0);
        }
        gpu.check().unwrap();
        assert_eq!(host, &want[..]);
    }

    /// A stuck kernel keeps imported memory past its drop, and after the fault it causes, later work holds none.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn imported_memory_is_released_only_when_the_work_on_it_finishes() {
        use crate::wgpu::device::import_tests::Held;
        let Some(gpu) = importing_gpu() else { return };
        let len = 64 * KIB;
        let mem = Arc::new(Aligned::new(len as usize));
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read_write> m: array<u32>; @compute @workgroup_size(1) fn main() { m[0] = 1u; }".into()),
        });
        let pipe = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: None, compilation_options: Default::default(), cache: None });
        // Import, run the kernel on it and drop the import.
        let run = || {
            // SAFETY: `mem` is the owner.
            let imp = unsafe { ImportedMemory::new(&gpu, "held", mem.0, len, Arc::clone(&mem)) }.unwrap()?;
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: imp.buffers()[0].as_entire_binding() }],
            });
            let mut enc = gpu.encoder("kernel");
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                crate::wgpu::set_bind_group(&mut pass, 0, &group);
                pass.dispatch_workgroups(1, 1, 1);
            }
            gpu.submit(enc);
            Some(())
        };
        // A submission before the hold, for the failed device to hand out again.
        let Some(()) = run() else { return };
        gpu.wait(None).unwrap();
        assert_eq!(Arc::strong_count(&mem), 1);
        let Some(held) = Held::new(&gpu) else { return };
        run().unwrap();
        gpu.fail("stalled");
        gpu.poll();
        assert_eq!(Arc::strong_count(&mem), 2, "released while the kernel could still run");
        for _ in 0..8 {
            run().unwrap();
        }
        gpu.poll();
        assert_eq!(Arc::strong_count(&mem), 2, "a failed device holds no more");
        held.release();
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(Arc::strong_count(&mem), 1, "released once the work finished");
    }

    #[test]
    fn bad_arguments_are_errors_and_missing_support_is_none() {
        let mem = Aligned::new(64 * KIB as usize);
        if let Some(gpu) = importing_gpu() {
            let h = gpu.caps.host_import.unwrap();
            // SAFETY: every call below fails its argument check before the pointer is used.
            unsafe {
                assert!(ImportedMemory::new(&gpu, "test", mem.0.add(1), 4 * KIB, ()).is_err());
                assert!(ImportedMemory::new(&gpu, "test", mem.0, 0, ()).is_err());
                assert!(ImportedMemory::new(&gpu, "test", mem.0, MAX_LEN + h.alignment, ()).is_err());
                assert!(ImportedMemory::with_slice_bytes(&gpu, "test", mem.0, 64 * KIB, 3 * 4 * KIB, ()).is_err());
                assert!(ImportedMemory::with_slice_bytes(&gpu, "test", mem.0, 64 * KIB, h.slice_bytes * 2, ()).is_err());
            }
        }
        let Some(gpu) = gpu(GpuOptions { host_import: false, ..GpuOptions::default() }) else { return };
        // SAFETY: with import off the pointer is never touched.
        assert!(unsafe { ImportedMemory::new(&gpu, "test", mem.0, 64 * KIB, ()) }.unwrap().is_none());
    }
}
