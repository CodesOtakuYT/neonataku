use std::ffi::CStr;
use std::time::{Duration, Instant};

use jay_ash::{Device, Entry, Instance, ext, khr, vk};
use tracing_subscriber::EnvFilter;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
    fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
}

/// Current Windows QueryPerformanceCounter tick (matches `VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR`).
#[inline]
pub fn qpc_now() -> u64 {
    let mut counter: i64 = 0;
    unsafe { QueryPerformanceCounter(&mut counter) };
    counter.max(0) as u64
}

/// Windows QPC ticks per second.
pub fn qpc_frequency() -> f64 {
    let mut freq: i64 = 1;
    unsafe { QueryPerformanceFrequency(&mut freq) };
    freq.max(1) as f64
}

/// Initializes structured `tracing` logging (`RUST_LOG` supported, defaults to `neonataku=info`).
pub fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("neonataku=info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(true)
        .compact()
        .init();
}

#[derive(Clone, Copy, Debug)]
pub struct CalibrationSample {
    pub gpu_tick: u64,
    pub qpc_tick: u64,
    pub max_deviation_ns: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct VramBudget {
    pub used_mb: f64,
    pub budget_mb: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuFrameTiming {
    pub gpu_cull_us: f64,
    pub gpu_render_us: f64,
    pub gpu_pass_us: f64,
    pub queue_latency_us: Option<f64>,
    pub cal_deviation_ns: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
pub struct PresentScanoutSample {
    pub gpu_to_scanout_ms: Option<f64>,
    pub scanout_interval_ms: Option<f64>,
}

struct CalibratedClock {
    loader: khr::calibrated_timestamps::Device,
    qpc_freq: f64,
    last_sample: CalibrationSample,
}

pub struct GpuObservability {
    debug_utils: Option<ext::debug_utils::Device>,
    calibrated_clock: Option<CalibratedClock>,
    device_fault: Option<khr::device_fault::Device>,
    memory_budget_enabled: bool,
    pub timestamp_period_ns: f64,
    pub timestamp_valid_bits: u32,
}

impl GpuObservability {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        entry: &Entry,
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        device: &Device,
        queue_family_index: u32,
        debug_utils_enabled: bool,
        calibrated_timestamps_enabled: bool,
        memory_budget_enabled: bool,
        device_fault_enabled: bool,
    ) -> Self {
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let qf_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let timestamp_valid_bits = qf_props[queue_family_index as usize].timestamp_valid_bits;
        let timestamp_period_ns = props.limits.timestamp_period as f64;

        let debug_utils = debug_utils_enabled.then(|| ext::debug_utils::Device::new(instance, device));
        let device_fault =
            device_fault_enabled.then(|| khr::device_fault::Device::new(instance, device));

        let calibrated_clock = if calibrated_timestamps_enabled {
            init_calibrated_clock(entry, instance, physical_device, device)
        } else {
            None
        };

        log_active_tools(instance, physical_device);

        if let Some(ref cal) = calibrated_clock {
            tracing::info!(
                timestamp_period_ns,
                timestamp_valid_bits,
                qpc_freq_mhz = cal.qpc_freq / 1_000_000.0,
                initial_max_deviation_ns = cal.last_sample.max_deviation_ns,
                "VK_KHR_calibrated_timestamps active (DEVICE <-> QUERY_PERFORMANCE_COUNTER)"
            );
        } else {
            tracing::info!(
                timestamp_period_ns,
                timestamp_valid_bits,
                "GPU queue timestamps active (uncalibrated)"
            );
        }

        Self {
            debug_utils,
            calibrated_clock,
            device_fault,
            memory_budget_enabled,
            timestamp_period_ns,
            timestamp_valid_bits,
        }
    }

    pub fn set_object_name<T: vk::Handle>(&self, handle: T, name: &CStr) {
        let Some(ref du) = self.debug_utils else {
            return;
        };
        let info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(handle)
            .object_name(name);
        unsafe {
            let _ = du.set_debug_utils_object_name(&info);
        }
    }

    pub fn cmd_begin_label(&self, cmd: vk::CommandBuffer, name: &CStr, color: [f32; 4]) {
        let Some(ref du) = self.debug_utils else {
            return;
        };
        let label = vk::DebugUtilsLabelEXT::default()
            .label_name(name)
            .color(color);
        unsafe { du.cmd_begin_debug_utils_label(cmd, &label) };
    }

    pub fn cmd_end_label(&self, cmd: vk::CommandBuffer) {
        let Some(ref du) = self.debug_utils else {
            return;
        };
        unsafe { du.cmd_end_debug_utils_label(cmd) };
    }

    pub fn queue_begin_label(&self, queue: vk::Queue, name: &CStr, color: [f32; 4]) {
        let Some(ref du) = self.debug_utils else {
            return;
        };
        let label = vk::DebugUtilsLabelEXT::default()
            .label_name(name)
            .color(color);
        unsafe { du.queue_begin_debug_utils_label(queue, &label) };
    }

    pub fn queue_end_label(&self, queue: vk::Queue) {
        let Some(ref du) = self.debug_utils else {
            return;
        };
        unsafe { du.queue_end_debug_utils_label(queue) };
    }

    /// Refreshes the simultaneous `(DEVICE, QUERY_PERFORMANCE_COUNTER)` anchor via `VK_KHR_calibrated_timestamps`.
    pub fn refresh_calibration(&mut self) -> Option<CalibrationSample> {
        let cal = self.calibrated_clock.as_mut()?;
        if let Some(sample) = sample_calibrated_timestamps(&cal.loader) {
            cal.last_sample = sample;
            Some(sample)
        } else {
            None
        }
    }

    /// Computes split GPU pass durations (`t0 -> t1` Compute Cull, `t1 -> t2` DGC Render Pass)
    /// and, when calibrated timestamps are available, CPU-submit -> GPU-start queue latency.
    pub fn compute_split_timing(
        &self,
        t_start: u64,
        t_post_cull: u64,
        t_end: u64,
        submit_qpc: u64,
    ) -> GpuFrameTiming {
        let mask = if self.timestamp_valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << self.timestamp_valid_bits) - 1
        };
        let cull_ticks = t_post_cull.wrapping_sub(t_start) & mask;
        let render_ticks = t_end.wrapping_sub(t_post_cull) & mask;
        let total_ticks = t_end.wrapping_sub(t_start) & mask;
        let gpu_cull_us = (cull_ticks as f64 * self.timestamp_period_ns) / 1_000.0;
        let gpu_render_us = (render_ticks as f64 * self.timestamp_period_ns) / 1_000.0;
        let gpu_pass_us = (total_ticks as f64 * self.timestamp_period_ns) / 1_000.0;

        let (queue_latency_us, cal_deviation_ns) = if let Some(ref cal) = self.calibrated_clock {
            let gpu_delta_ticks = (t_start as i128) - (cal.last_sample.gpu_tick as i128);
            let gpu_delta_ns = gpu_delta_ticks as f64 * self.timestamp_period_ns;

            let qpc_delta_ticks = (submit_qpc as i128) - (cal.last_sample.qpc_tick as i128);
            let submit_delta_ns = (qpc_delta_ticks as f64 / cal.qpc_freq) * 1_000_000_000.0;

            let latency_us = ((gpu_delta_ns - submit_delta_ns) / 1_000.0).max(0.0);
            (Some(latency_us), Some(cal.last_sample.max_deviation_ns))
        } else {
            (None, None)
        };

        GpuFrameTiming {
            gpu_cull_us,
            gpu_render_us,
            gpu_pass_us,
            queue_latency_us,
            cal_deviation_ns,
        }
    }

    /// Queries live `DEVICE_LOCAL` VRAM usage & OS budget via `VK_EXT_memory_budget`.
    pub fn query_vram_budget(
        &self,
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
    ) -> Option<VramBudget> {
        if !self.memory_budget_enabled {
            return None;
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mem_props = {
            let mut mem_props2 =
                vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
            unsafe {
                instance.get_physical_device_memory_properties2(physical_device, &mut mem_props2)
            };
            mem_props2.memory_properties
        };

        let heap_count = mem_props.memory_heap_count as usize;
        let mut used_bytes = 0u64;
        let mut budget_bytes = 0u64;
        for i in 0..heap_count {
            let heap = mem_props.memory_heaps[i];
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                used_bytes = used_bytes.saturating_add(budget_props.heap_usage[i]);
                budget_bytes = budget_bytes.saturating_add(budget_props.heap_budget[i]);
            }
        }

        const MIB: f64 = 1024.0 * 1024.0;
        Some(VramBudget {
            used_mb: used_bytes as f64 / MIB,
            budget_mb: budget_bytes as f64 / MIB,
        })
    }

    /// If Vulkan reports `VK_ERROR_DEVICE_LOST`, inspects hardware fault telemetry via `VK_KHR_device_fault`.
    pub fn report_fault_if_device_lost(&self, err: vk::Result) {
        if err != vk::Result::ERROR_DEVICE_LOST {
            return;
        }
        let Some(ref fault) = self.device_fault else {
            tracing::error!("VK_ERROR_DEVICE_LOST (VK_KHR_device_fault not enabled)");
            return;
        };

        let mut fault_count = 0u32;
        let res = unsafe {
            (fault.fp().get_device_fault_reports_khr)(
                fault.device(),
                1_000_000_000, // 1s timeout
                &mut fault_count,
                std::ptr::null_mut(),
            )
        };
        if (res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE) || fault_count == 0 {
            tracing::error!(?res, fault_count, "vkGetDeviceFaultReportsKHR returned no reports");
            return;
        }

        let mut reports = vec![vk::DeviceFaultInfoKHR::default(); fault_count as usize];
        let res2 = unsafe {
            (fault.fp().get_device_fault_reports_khr)(
                fault.device(),
                1_000_000_000,
                &mut fault_count,
                reports.as_mut_ptr(),
            )
        };
        if res2 == vk::Result::SUCCESS || res2 == vk::Result::INCOMPLETE {
            tracing::error!(
                report_count = fault_count,
                "VK_KHR_device_fault diagnostics captured after DEVICE_LOST"
            );
            for (i, info) in reports.iter().take(fault_count as usize).enumerate() {
                let desc = unsafe { CStr::from_ptr(info.description.as_ptr()) }.to_string_lossy();
                let vdesc = unsafe { CStr::from_ptr(info.vendor_info.description.as_ptr()) }
                    .to_string_lossy();
                tracing::error!(
                    index = i,
                    group_id = info.group_id,
                    description = %desc,
                    fault_addr_type = ?info.fault_address_info.address_type,
                    fault_addr = format_args!("0x{:016x}", info.fault_address_info.reported_address),
                    instr_addr = format_args!("0x{:016x}", info.instruction_address_info.reported_address),
                    vendor_code = info.vendor_info.vendor_fault_code,
                    vendor_data = info.vendor_info.vendor_fault_data,
                    vendor_desc = %vdesc,
                    "GPU fault report"
                );
            }
        }
    }
}

/// Rolling 1-second telemetry aggregator for clean periodic `tracing::info!` reports.
pub struct FrameTelemetry {
    window_start: Instant,
    frame_count: u64,
    gpu_cull_us_sum: f64,
    gpu_render_us_sum: f64,
    gpu_pass_us_sum: f64,
    gpu_samples: u64,
    queue_latency_us_sum: f64,
    queue_latency_samples: u64,
    present_wait_ms_sum: f64,
    present_wait_samples: u64,
    gpu_to_scanout_ms_sum: f64,
    gpu_to_scanout_samples: u64,
    scanout_interval_ms_sum: f64,
    scanout_interval_samples: u64,
    last_cal_dev_ns: Option<u64>,
}

pub struct TelemetrySummary {
    pub fps: f64,
    pub frame_ms: f64,
    pub avg_gpu_cull_us: f64,
    pub avg_gpu_render_us: f64,
    pub avg_gpu_pass_us: f64,
    pub avg_queue_latency_us: Option<f64>,
    pub avg_present_wait_ms: Option<f64>,
    pub avg_gpu_to_scanout_ms: Option<f64>,
    pub avg_scanout_hz: Option<f64>,
    pub cal_dev_ns: Option<u64>,
}

impl FrameTelemetry {
    pub fn new() -> Self {
        Self {
            window_start: Instant::now(),
            frame_count: 0,
            gpu_cull_us_sum: 0.0,
            gpu_render_us_sum: 0.0,
            gpu_pass_us_sum: 0.0,
            gpu_samples: 0,
            queue_latency_us_sum: 0.0,
            queue_latency_samples: 0,
            present_wait_ms_sum: 0.0,
            present_wait_samples: 0,
            gpu_to_scanout_ms_sum: 0.0,
            gpu_to_scanout_samples: 0,
            scanout_interval_ms_sum: 0.0,
            scanout_interval_samples: 0,
            last_cal_dev_ns: None,
        }
    }

    pub fn record_scanout(&mut self, sample: PresentScanoutSample) {
        if let Some(ms) = sample.gpu_to_scanout_ms {
            self.gpu_to_scanout_ms_sum += ms;
            self.gpu_to_scanout_samples += 1;
        }
        if let Some(iv) = sample.scanout_interval_ms
            && iv > 0.1
            && iv < 1_000.0
        {
            self.scanout_interval_ms_sum += iv;
            self.scanout_interval_samples += 1;
        }
    }

    pub fn record_frame(
        &mut self,
        gpu_timing: Option<GpuFrameTiming>,
        present_wait_ms: Option<f64>,
    ) -> Option<TelemetrySummary> {
        self.frame_count += 1;
        if let Some(t) = gpu_timing {
            self.gpu_cull_us_sum += t.gpu_cull_us;
            self.gpu_render_us_sum += t.gpu_render_us;
            self.gpu_pass_us_sum += t.gpu_pass_us;
            self.gpu_samples += 1;
            if let Some(lat) = t.queue_latency_us {
                self.queue_latency_us_sum += lat;
                self.queue_latency_samples += 1;
            }
            if t.cal_deviation_ns.is_some() {
                self.last_cal_dev_ns = t.cal_deviation_ns;
            }
        }
        if let Some(pw) = present_wait_ms {
            self.present_wait_ms_sum += pw;
            self.present_wait_samples += 1;
        }

        let elapsed = self.window_start.elapsed();
        if elapsed < Duration::from_secs(1) {
            return None;
        }

        let secs = elapsed.as_secs_f64();
        let fps = self.frame_count as f64 / secs;
        let frame_ms = (secs * 1_000.0) / self.frame_count.max(1) as f64;
        let avg_gpu_cull_us = if self.gpu_samples > 0 {
            self.gpu_cull_us_sum / self.gpu_samples as f64
        } else {
            0.0
        };
        let avg_gpu_render_us = if self.gpu_samples > 0 {
            self.gpu_render_us_sum / self.gpu_samples as f64
        } else {
            0.0
        };
        let avg_gpu_pass_us = if self.gpu_samples > 0 {
            self.gpu_pass_us_sum / self.gpu_samples as f64
        } else {
            0.0
        };
        let avg_queue_latency_us = if self.queue_latency_samples > 0 {
            Some(self.queue_latency_us_sum / self.queue_latency_samples as f64)
        } else {
            None
        };
        let avg_present_wait_ms = if self.present_wait_samples > 0 {
            Some(self.present_wait_ms_sum / self.present_wait_samples as f64)
        } else {
            None
        };
        let avg_gpu_to_scanout_ms = if self.gpu_to_scanout_samples > 0 {
            Some(self.gpu_to_scanout_ms_sum / self.gpu_to_scanout_samples as f64)
        } else {
            None
        };
        let avg_scanout_hz = if self.scanout_interval_samples > 0 {
            let avg_iv = self.scanout_interval_ms_sum / self.scanout_interval_samples as f64;
            Some(1_000.0 / avg_iv)
        } else {
            None
        };
        let cal_dev_ns = self.last_cal_dev_ns;

        self.window_start = Instant::now();
        self.frame_count = 0;
        self.gpu_cull_us_sum = 0.0;
        self.gpu_render_us_sum = 0.0;
        self.gpu_pass_us_sum = 0.0;
        self.gpu_samples = 0;
        self.queue_latency_us_sum = 0.0;
        self.queue_latency_samples = 0;
        self.present_wait_ms_sum = 0.0;
        self.present_wait_samples = 0;
        self.gpu_to_scanout_ms_sum = 0.0;
        self.gpu_to_scanout_samples = 0;
        self.scanout_interval_ms_sum = 0.0;
        self.scanout_interval_samples = 0;

        Some(TelemetrySummary {
            fps,
            frame_ms,
            avg_gpu_cull_us,
            avg_gpu_render_us,
            avg_gpu_pass_us,
            avg_queue_latency_us,
            avg_present_wait_ms,
            avg_gpu_to_scanout_ms,
            avg_scanout_hz,
            cal_dev_ns,
        })
    }
}

fn init_calibrated_clock(
    entry: &Entry,
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
) -> Option<CalibratedClock> {
    let cal_inst = khr::calibrated_timestamps::Instance::new(entry, instance);
    let mut count = 0u32;
    let res = unsafe {
        (cal_inst
            .fp()
            .get_physical_device_calibrateable_time_domains_khr)(
            physical_device,
            &mut count,
            std::ptr::null_mut(),
        )
    };
    if res != vk::Result::SUCCESS || count == 0 {
        return None;
    }

    let mut domains = vec![vk::TimeDomainKHR::DEVICE; count as usize];
    let res2 = unsafe {
        (cal_inst
            .fp()
            .get_physical_device_calibrateable_time_domains_khr)(
            physical_device,
            &mut count,
            domains.as_mut_ptr(),
        )
    };
    if res2 != vk::Result::SUCCESS {
        return None;
    }

    if !domains.contains(&vk::TimeDomainKHR::DEVICE)
        || !domains.contains(&vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER)
    {
        tracing::warn!(
            ?domains,
            "Required calibrated time domains (DEVICE + QUERY_PERFORMANCE_COUNTER) unavailable"
        );
        return None;
    }

    let loader = khr::calibrated_timestamps::Device::new(instance, device);
    let initial = sample_calibrated_timestamps(&loader)?;
    Some(CalibratedClock {
        loader,
        qpc_freq: qpc_frequency(),
        last_sample: initial,
    })
}

fn sample_calibrated_timestamps(
    loader: &khr::calibrated_timestamps::Device,
) -> Option<CalibrationSample> {
    let infos = [
        vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
        vk::CalibratedTimestampInfoKHR::default()
            .time_domain(vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER),
    ];
    let mut timestamps = [0u64; 2];
    let mut max_deviation_ns = 0u64;
    let res = unsafe {
        (loader.fp().get_calibrated_timestamps_khr)(
            loader.device(),
            infos.len() as u32,
            infos.as_ptr(),
            timestamps.as_mut_ptr(),
            &mut max_deviation_ns,
        )
    };
    if res == vk::Result::SUCCESS {
        Some(CalibrationSample {
            gpu_tick: timestamps[0],
            qpc_tick: timestamps[1],
            max_deviation_ns,
        })
    } else {
        tracing::warn!(?res, "vkGetCalibratedTimestampsKHR failed");
        None
    }
}

fn log_active_tools(instance: &Instance, physical_device: vk::PhysicalDevice) {
    let count = match unsafe { instance.get_physical_device_tool_properties_len(physical_device) } {
        Ok(n) => n,
        Err(err) => {
            tracing::debug!(?err, "get_physical_device_tool_properties_len unavailable");
            return;
        }
    };
    if count == 0 {
        tracing::debug!("No external Vulkan profiling/debug tools attached");
        return;
    }

    let mut tools = vec![vk::PhysicalDeviceToolProperties::default(); count];
    if let Err(err) =
        unsafe { instance.get_physical_device_tool_properties(physical_device, &mut tools) }
    {
        tracing::debug!(?err, "get_physical_device_tool_properties failed");
        return;
    }

    for tool in &tools {
        let name = unsafe { CStr::from_ptr(tool.name.as_ptr()) }.to_string_lossy();
        let version = unsafe { CStr::from_ptr(tool.version.as_ptr()) }.to_string_lossy();
        let layer = unsafe { CStr::from_ptr(tool.layer.as_ptr()) }.to_string_lossy();
        tracing::info!(
            tool = %name,
            version = %version,
            purposes = ?tool.purposes,
            layer = %layer,
            "Active Vulkan profiling/debug tool detected (Vulkan 1.4 Tooling Info)"
        );
    }
}
