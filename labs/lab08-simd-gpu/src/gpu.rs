use crate::dataset::{Dataset, QueryParams};
use crate::AggResult;
use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use std::time::Instant;
use wgpu::util::DeviceExt;

const WORKGROUP_SIZE: u32 = 256;
const MAX_WORKGROUPS: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShaderParams {
    len: u32,
    threshold: i32,
    cap: i32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PartialAgg {
    sum_lo: u32,
    sum_hi: u32,
    cnt_lo: u32,
    cnt_hi: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuRunReport {
    pub adapter_name: String,
    pub backend: String,
    pub device_type: String,
    pub result: AggResult,
    pub h2d_upload_ms: f64,
    pub kernel_exec_ms: f64,
    pub d2h_readback_ms: f64,
    pub total_e2e_ms: f64,
    pub kernel_gb_s: f64,
    pub e2e_gb_s: f64,
}

pub struct GpuExecutor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    pub adapter_name: String,
    pub backend: String,
    pub device_type: String,
}

impl GpuExecutor {
    /// Initialize portable `wgpu` compute pipeline (works on RTX Vulkan, Apple Metal,
    /// or Mesa Lavapipe software Vulkan inside headless Linux Docker containers).
    pub fn try_new() -> Result<Self> {
        pollster::block_on(Self::try_new_async())
    }

    async fn try_new_async() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .or_else(|| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                }))
            })
            .ok_or_else(|| anyhow!("no wgpu adapter available (install mesa-vulkan-drivers for headless Vulkan)"))?;

        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("lab08-compute-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("filter-sum-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("filter-sum-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_ro_entry(1),
                storage_ro_entry(2),
                storage_ro_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("filter-sum-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("filter-sum-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        })
    }

    /// Execute the WGSL compute shader with strict honest accounting separating:
    /// 1. Host-to-Device allocation & upload time
    /// 2. Isolated GPU kernel dispatch + sync time
    /// 3. Device-to-Host staging map & readback time
    /// 4. Total End-to-End latency
    pub fn evaluate(&self, ds: &Dataset, params: QueryParams) -> Result<GpuRunReport> {
        let total_start = Instant::now();
        if ds.is_empty() {
            return Ok(GpuRunReport {
                adapter_name: self.adapter_name.clone(),
                backend: self.backend.clone(),
                device_type: self.device_type.clone(),
                result: AggResult { sum_z: 0, count: 0 },
                h2d_upload_ms: 0.0,
                kernel_exec_ms: 0.0,
                d2h_readback_ms: 0.0,
                total_e2e_ms: 0.0,
                kernel_gb_s: 0.0,
                e2e_gb_s: 0.0,
            });
        }

        let n = u32::try_from(ds.len())?;
        let num_wg = n.div_ceil(WORKGROUP_SIZE).clamp(1, MAX_WORKGROUPS);

        // --- Phase 1: Host-to-Device Buffer Creation & Upload ---
        let t_h2d = Instant::now();
        let uniform_data = ShaderParams {
            len: n,
            threshold: params.threshold,
            cap: params.cap,
            _pad: 0,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&uniform_data),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let x_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("col_x"),
                contents: bytemuck::cast_slice(&ds.x),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("col_y"),
                contents: bytemuck::cast_slice(&ds.y),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let z_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("col_z"),
                contents: bytemuck::cast_slice(&ds.z),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let out_size = (num_wg as u64) * (std::mem::size_of::<PartialAgg>() as u64);
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("partials"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("filter-sum-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: z_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: partials_buf.as_entire_binding(),
                },
            ],
        });
        self.device.poll(wgpu::Maintain::Wait);
        let h2d_upload_ms = t_h2d.elapsed().as_secs_f64() * 1000.0;

        // --- Phase 2: Isolated GPU Compute Kernel Dispatch ---
        let t_kern = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("compute-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("filter-sum-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(num_wg, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let kernel_exec_ms = t_kern.elapsed().as_secs_f64() * 1000.0;

        // --- Phase 3: Device-to-Host Staging Copy & Readback ---
        let t_d2h = Instant::now();
        let mut copy_enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-enc"),
            });
        copy_enc.copy_buffer_to_buffer(&partials_buf, 0, &staging_buf, 0, out_size);
        self.queue.submit(Some(copy_enc.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()??;

        let data = slice.get_mapped_range();
        let partials: &[PartialAgg] = bytemuck::cast_slice(&data);
        let mut total_sum: i64 = 0;
        let mut total_cnt: u64 = 0;
        for p in partials {
            let s_u64 = ((p.sum_hi as u64) << 32) | (p.sum_lo as u64);
            let c_u64 = ((p.cnt_hi as u64) << 32) | (p.cnt_lo as u64);
            total_sum = total_sum.wrapping_add(s_u64 as i64);
            total_cnt += c_u64;
        }
        drop(data);
        staging_buf.unmap();
        let d2h_readback_ms = t_d2h.elapsed().as_secs_f64() * 1000.0;

        let total_e2e_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let gb = ds.active_bytes() as f64 / 1e9;
        let kernel_gb_s = gb / (kernel_exec_ms / 1000.0).max(1e-9);
        let e2e_gb_s = gb / (total_e2e_ms / 1000.0).max(1e-9);

        Ok(GpuRunReport {
            adapter_name: self.adapter_name.clone(),
            backend: self.backend.clone(),
            device_type: self.device_type.clone(),
            result: AggResult {
                sum_z: total_sum,
                count: total_cnt,
            },
            h2d_upload_ms,
            kernel_exec_ms,
            d2h_readback_ms,
            total_e2e_ms,
            kernel_gb_s,
            e2e_gb_s,
        })
    }
}

fn storage_ro_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
