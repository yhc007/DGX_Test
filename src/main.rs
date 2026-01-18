use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::driver::sys::{self as cuda_sys, CUdevice_attribute};
use cudarc::nvrtc::Ptx;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys as cublas_sys};
use std::sync::Arc;
use std::io::{self, stdout};
use std::time::Duration;
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
    ExecutableCommand,
};
use ratatui::{
    prelude::*,
    widgets::*,
};

// ============================================================================
// Data Structures
// ============================================================================

#[derive(Clone)]
struct VersionInfo {
    driver_version: String,
    runtime_version: String,
    cuda_toolkit: String,
    cublas_version: String,
    ptx_version: String,
    cudarc_version: String,
}

#[derive(Clone)]
struct DeviceInfo {
    index: usize,
    name: String,
    compute_capability: String,
    multiprocessors: i32,
    max_threads_per_block: i32,
    clock_rate_ghz: f64,
    memory_clock_ghz: f64,
    memory_bus_width: i32,
    total_memory_gb: f64,
}

#[derive(Clone)]
struct BenchResult {
    name: String,
    time_ms: f64,
    gflops: f64,
    speedup: f64,
}

#[derive(Clone)]
struct BenchmarkData {
    matrix_size: usize,
    total_flops: f64,
    results: Vec<BenchResult>,
}

struct AppState {
    version_info: VersionInfo,
    devices: Vec<DeviceInfo>,
    benchmark: Option<BenchmarkData>,
    selected_tab: usize,
    scroll_offset: u16,
    running_benchmark: bool,
    status_message: String,
}

// ============================================================================
// Version Detection
// ============================================================================

fn get_version_info() -> VersionInfo {
    // Get CUDA driver version from API
    let (driver_version, driver_cuda_version) = unsafe {
        let mut version: i32 = 0;
        cuda_sys::cuDriverGetVersion(&mut version);
        let major = version / 1000;
        let minor = (version % 1000) / 10;

        // Get actual driver version string via nvidia-smi parsing would be complex,
        // so we'll show the CUDA version the driver supports
        (format!("{}.{}", major, minor), format!("{}.{}", major, minor))
    };

    // Get NVIDIA driver version from sysfs
    let nvidia_driver = std::fs::read_to_string("/sys/module/nvidia/version")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "Unknown".to_string());

    let runtime_version = driver_cuda_version.clone();
    let cuda_toolkit = "12.9.1".to_string();

    // cuBLAS version is tied to the runtime
    let cublas_version = format!("{} (from driver)", driver_version);

    let ptx_version = "8.5 (downgraded from 8.8)".to_string();
    let cudarc_version = "0.18".to_string();

    VersionInfo {
        driver_version: format!("{} (NVIDIA {})", driver_version, nvidia_driver),
        runtime_version,
        cuda_toolkit,
        cublas_version,
        ptx_version,
        cudarc_version,
    }
}

fn get_device_info(ctx: &Arc<CudaContext>, index: usize) -> Result<DeviceInfo, Box<dyn std::error::Error>> {
    let name = ctx.name()?;
    let (major, minor) = ctx.compute_capability()?;
    let mp_count = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
    let max_threads = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
    let clock_rate = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLOCK_RATE)?;
    let mem_clock = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?;
    let bus_width = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?;

    // Get total memory
    let total_memory = unsafe {
        let mut free: usize = 0;
        let mut total: usize = 0;
        cuda_sys::cuMemGetInfo_v2(&mut free, &mut total);
        total as f64 / (1024.0 * 1024.0 * 1024.0)
    };

    Ok(DeviceInfo {
        index,
        name,
        compute_capability: format!("{}.{}", major, minor),
        multiprocessors: mp_count,
        max_threads_per_block: max_threads,
        clock_rate_ghz: clock_rate as f64 / 1_000_000.0,
        memory_clock_ghz: mem_clock as f64 / 1_000_000.0,
        memory_bus_width: bus_width,
        total_memory_gb: total_memory,
    })
}

// ============================================================================
// Benchmark Functions
// ============================================================================

fn run_benchmarks(ctx: &Arc<CudaContext>) -> Result<BenchmarkData, Box<dyn std::error::Error>> {
    let stream = ctx.default_stream();
    let n: usize = 2048;

    // Create input matrices
    let mut a: Vec<f32> = vec![0.0; n * n];
    let mut b: Vec<f32> = vec![0.0; n * n];

    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = ((i + j) % 10) as f32 * 0.1;
            b[i * n + j] = ((i * 2 + j) % 10) as f32 * 0.1;
        }
    }

    // Load PTX kernels
    let ptx = Ptx::from_file(std::path::Path::new("kernel_compat.ptx"));
    let module = ctx.load_module(ptx)?;

    let func_naive = module.load_function("matrix_mul")?;
    let func_shared = module.load_function("matrix_mul_shared")?;
    let func_shared_v2 = module.load_function("matrix_mul_shared_v2")?;
    let func_convert_to_fp16 = module.load_function("convert_fp32_to_fp16")?;
    let func_wmma = module.load_function("matrix_mul_wmma_simple")?;

    let blas = CudaBlas::new(stream.clone())?;

    // Allocate device memory
    let dev_a = stream.clone_htod(&a)?;
    let dev_b = stream.clone_htod(&b)?;
    let mut dev_c: CudaSlice<f32> = stream.alloc_zeros(n * n)?;

    let flops = 2.0 * (n as f64).powi(3);
    let iterations = 10;
    let mut results: Vec<BenchResult> = Vec::new();

    // ===== Test 1: Naive kernel =====
    {
        let block_size = 16u32;
        let grid_size = (n as u32 + block_size - 1) / block_size;
        let cfg = LaunchConfig {
            grid_dim: (grid_size, grid_size, 1),
            block_dim: (block_size, block_size, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            stream.launch_builder(&func_naive)
                .arg(&dev_a).arg(&dev_b).arg(&mut dev_c).arg(&(n as i32))
                .launch(cfg.clone())?;
        }
        stream.synchronize()?;

        let start = std::time::Instant::now();
        for _ in 0..iterations {
            unsafe {
                stream.launch_builder(&func_naive)
                    .arg(&dev_a).arg(&dev_b).arg(&mut dev_c).arg(&(n as i32))
                    .launch(cfg.clone())?;
            }
        }
        stream.synchronize()?;
        let avg_time = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops = flops / avg_time / 1e9;
        results.push(BenchResult {
            name: "Naive (Global Memory)".to_string(),
            time_ms: avg_time * 1000.0,
            gflops,
            speedup: 1.0,
        });
    }

    // ===== Test 2: Shared Memory Tiling =====
    {
        let block_size = 32u32;
        let grid_size = (n as u32 + block_size - 1) / block_size;
        let cfg = LaunchConfig {
            grid_dim: (grid_size, grid_size, 1),
            block_dim: (block_size, block_size, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            stream.launch_builder(&func_shared)
                .arg(&dev_a).arg(&dev_b).arg(&mut dev_c).arg(&(n as i32))
                .launch(cfg.clone())?;
        }
        stream.synchronize()?;

        let start = std::time::Instant::now();
        for _ in 0..iterations {
            unsafe {
                stream.launch_builder(&func_shared)
                    .arg(&dev_a).arg(&dev_b).arg(&mut dev_c).arg(&(n as i32))
                    .launch(cfg.clone())?;
            }
        }
        stream.synchronize()?;
        let avg_time = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops = flops / avg_time / 1e9;
        results.push(BenchResult {
            name: "Shared Memory Tiling".to_string(),
            time_ms: avg_time * 1000.0,
            gflops,
            speedup: results[0].time_ms / (avg_time * 1000.0),
        });
    }

    // ===== Test 3: Shared Memory V2 =====
    {
        let block_size = 32u32;
        let grid_size = (n as u32 + block_size - 1) / block_size;
        let cfg = LaunchConfig {
            grid_dim: (grid_size, grid_size, 1),
            block_dim: (block_size, block_size, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            stream.launch_builder(&func_shared_v2)
                .arg(&dev_a).arg(&dev_b).arg(&mut dev_c).arg(&(n as i32))
                .launch(cfg.clone())?;
        }
        stream.synchronize()?;

        let start = std::time::Instant::now();
        for _ in 0..iterations {
            unsafe {
                stream.launch_builder(&func_shared_v2)
                    .arg(&dev_a).arg(&dev_b).arg(&mut dev_c).arg(&(n as i32))
                    .launch(cfg.clone())?;
            }
        }
        stream.synchronize()?;
        let avg_time = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops = flops / avg_time / 1e9;
        results.push(BenchResult {
            name: "Shared Mem + FMA".to_string(),
            time_ms: avg_time * 1000.0,
            gflops,
            speedup: results[0].time_ms / (avg_time * 1000.0),
        });
    }

    // ===== Test 4: Tensor Core WMMA =====
    {
        let mut dev_a_fp16: CudaSlice<u16> = stream.alloc_zeros(n * n)?;
        let mut dev_b_fp16: CudaSlice<u16> = stream.alloc_zeros(n * n)?;

        let total_elements = (n * n) as i32;
        let convert_block = 256u32;
        let convert_grid = ((n * n) as u32 + convert_block - 1) / convert_block;
        let convert_cfg = LaunchConfig {
            grid_dim: (convert_grid, 1, 1),
            block_dim: (convert_block, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            stream.launch_builder(&func_convert_to_fp16)
                .arg(&dev_a).arg(&mut dev_a_fp16).arg(&total_elements)
                .launch(convert_cfg.clone())?;
            stream.launch_builder(&func_convert_to_fp16)
                .arg(&dev_b).arg(&mut dev_b_fp16).arg(&total_elements)
                .launch(convert_cfg.clone())?;
        }
        stream.synchronize()?;

        let wmma_m = 16u32;
        let block_x = 32u32;
        let block_y = 4u32;
        let grid_x = (n as u32 + 16 - 1) / 16;
        let grid_y = ((n as u32 + wmma_m - 1) / wmma_m / block_y).max(1);

        let wmma_cfg = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_x, block_y, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            stream.launch_builder(&func_wmma)
                .arg(&dev_a_fp16).arg(&dev_b_fp16).arg(&mut dev_c)
                .arg(&(n as i32)).arg(&(n as i32)).arg(&(n as i32))
                .launch(wmma_cfg.clone())?;
        }
        stream.synchronize()?;

        let start = std::time::Instant::now();
        for _ in 0..iterations {
            unsafe {
                stream.launch_builder(&func_wmma)
                    .arg(&dev_a_fp16).arg(&dev_b_fp16).arg(&mut dev_c)
                    .arg(&(n as i32)).arg(&(n as i32)).arg(&(n as i32))
                    .launch(wmma_cfg.clone())?;
            }
        }
        stream.synchronize()?;
        let avg_time = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops = flops / avg_time / 1e9;
        results.push(BenchResult {
            name: "Tensor Core WMMA (FP16)".to_string(),
            time_ms: avg_time * 1000.0,
            gflops,
            speedup: results[0].time_ms / (avg_time * 1000.0),
        });
    }

    // ===== Test 5: cuBLAS SGEMM =====
    {
        unsafe {
            blas.gemm(
                GemmConfig {
                    transa: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                    transb: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                    m: n as i32, n: n as i32, k: n as i32,
                    alpha: 1.0f32, lda: n as i32, ldb: n as i32,
                    beta: 0.0f32, ldc: n as i32,
                },
                &dev_b, &dev_a, &mut dev_c,
            )?;
        }
        stream.synchronize()?;

        let start = std::time::Instant::now();
        for _ in 0..iterations {
            unsafe {
                blas.gemm(
                    GemmConfig {
                        transa: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                        transb: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                        m: n as i32, n: n as i32, k: n as i32,
                        alpha: 1.0f32, lda: n as i32, ldb: n as i32,
                        beta: 0.0f32, ldc: n as i32,
                    },
                    &dev_b, &dev_a, &mut dev_c,
                )?;
            }
        }
        stream.synchronize()?;
        let avg_time = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops = flops / avg_time / 1e9;
        results.push(BenchResult {
            name: "cuBLAS SGEMM".to_string(),
            time_ms: avg_time * 1000.0,
            gflops,
            speedup: results[0].time_ms / (avg_time * 1000.0),
        });
    }

    Ok(BenchmarkData {
        matrix_size: n,
        total_flops: flops,
        results,
    })
}

// ============================================================================
// TUI Rendering
// ============================================================================

fn render_ui(frame: &mut Frame, state: &AppState) {
    let area = frame.area();

    // Main layout: header, tabs, content, footer
    let main_layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),  // Header
            Constraint::Length(3),  // Tabs
            Constraint::Min(10),    // Content
            Constraint::Length(3),  // Footer
        ])
        .split(area);

    // Header
    let header = Paragraph::new("CUDA Benchmark Dashboard")
        .style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
        .alignment(Alignment::Center)
        .block(Block::default().borders(Borders::ALL).border_style(Style::default().fg(Color::Cyan)));
    frame.render_widget(header, main_layout[0]);

    // Tabs
    let tab_titles = vec!["[1] System Info", "[2] GPU Devices", "[3] Benchmarks"];
    let tabs = Tabs::new(tab_titles)
        .select(state.selected_tab)
        .style(Style::default().fg(Color::White))
        .highlight_style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD))
        .divider(" | ")
        .block(Block::default().borders(Borders::ALL));
    frame.render_widget(tabs, main_layout[1]);

    // Content based on selected tab
    match state.selected_tab {
        0 => render_system_info(frame, state, main_layout[2]),
        1 => render_devices(frame, state, main_layout[2]),
        2 => render_benchmarks(frame, state, main_layout[2]),
        _ => {}
    }

    // Footer
    let footer_text = if state.running_benchmark {
        "Running benchmark... Please wait."
    } else {
        "Press [1-3] to switch tabs | [R] Run benchmark | [Q] Quit"
    };
    let footer = Paragraph::new(footer_text)
        .style(Style::default().fg(Color::Gray))
        .alignment(Alignment::Center)
        .block(Block::default().borders(Borders::ALL));
    frame.render_widget(footer, main_layout[3]);
}

fn render_system_info(frame: &mut Frame, state: &AppState, area: Rect) {
    let layout = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);

    // CUDA Versions
    let version_items: Vec<Line> = vec![
        Line::from(vec![
            Span::styled("CUDA Driver:      ", Style::default().fg(Color::Gray)),
            Span::styled(&state.version_info.driver_version, Style::default().fg(Color::Green)),
        ]),
        Line::from(vec![
            Span::styled("CUDA Runtime:     ", Style::default().fg(Color::Gray)),
            Span::styled(&state.version_info.runtime_version, Style::default().fg(Color::Green)),
        ]),
        Line::from(vec![
            Span::styled("CUDA Toolkit:     ", Style::default().fg(Color::Gray)),
            Span::styled(&state.version_info.cuda_toolkit, Style::default().fg(Color::Green)),
        ]),
        Line::from(vec![
            Span::styled("cuBLAS:           ", Style::default().fg(Color::Gray)),
            Span::styled(&state.version_info.cublas_version, Style::default().fg(Color::Green)),
        ]),
        Line::from(vec![
            Span::styled("PTX Version:      ", Style::default().fg(Color::Gray)),
            Span::styled(&state.version_info.ptx_version, Style::default().fg(Color::Yellow)),
        ]),
        Line::from(vec![
            Span::styled("cudarc (Rust):    ", Style::default().fg(Color::Gray)),
            Span::styled(&state.version_info.cudarc_version, Style::default().fg(Color::Green)),
        ]),
    ];

    let versions = Paragraph::new(version_items)
        .block(Block::default()
            .title(" CUDA Versions ")
            .title_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Blue)));
    frame.render_widget(versions, layout[0]);

    // System Summary
    let device_count = state.devices.len();
    let total_memory: f64 = state.devices.iter().map(|d| d.total_memory_gb).sum();
    let total_sms: i32 = state.devices.iter().map(|d| d.multiprocessors).sum();

    let summary_items: Vec<Line> = vec![
        Line::from(vec![
            Span::styled("Total GPUs:       ", Style::default().fg(Color::Gray)),
            Span::styled(format!("{}", device_count), Style::default().fg(Color::Magenta)),
        ]),
        Line::from(vec![
            Span::styled("Total Memory:     ", Style::default().fg(Color::Gray)),
            Span::styled(format!("{:.1} GB", total_memory), Style::default().fg(Color::Magenta)),
        ]),
        Line::from(vec![
            Span::styled("Total SMs:        ", Style::default().fg(Color::Gray)),
            Span::styled(format!("{}", total_sms), Style::default().fg(Color::Magenta)),
        ]),
        Line::from(""),
        Line::from(vec![
            Span::styled("GPU Model:        ", Style::default().fg(Color::Gray)),
            Span::styled(
                state.devices.first().map(|d| d.name.as_str()).unwrap_or("N/A"),
                Style::default().fg(Color::Cyan)
            ),
        ]),
        Line::from(vec![
            Span::styled("Compute Cap:      ", Style::default().fg(Color::Gray)),
            Span::styled(
                state.devices.first().map(|d| d.compute_capability.as_str()).unwrap_or("N/A"),
                Style::default().fg(Color::Cyan)
            ),
        ]),
    ];

    let summary = Paragraph::new(summary_items)
        .block(Block::default()
            .title(" System Summary ")
            .title_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Blue)));
    frame.render_widget(summary, layout[1]);
}

fn render_devices(frame: &mut Frame, state: &AppState, area: Rect) {
    let header_cells = ["#", "Name", "SM", "CC", "Clock", "Mem Clock", "Bus", "Memory"]
        .iter()
        .map(|h| Cell::from(*h).style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)));
    let header = Row::new(header_cells).height(1);

    let rows: Vec<Row> = state.devices.iter().map(|d| {
        Row::new(vec![
            Cell::from(format!("{}", d.index)),
            Cell::from(d.name.clone()).style(Style::default().fg(Color::Cyan)),
            Cell::from(format!("{}", d.multiprocessors)),
            Cell::from(d.compute_capability.clone()),
            Cell::from(format!("{:.2} GHz", d.clock_rate_ghz)),
            Cell::from(format!("{:.2} GHz", d.memory_clock_ghz)),
            Cell::from(format!("{} bit", d.memory_bus_width)),
            Cell::from(format!("{:.1} GB", d.total_memory_gb)).style(Style::default().fg(Color::Green)),
        ])
    }).collect();

    let widths = [
        Constraint::Length(3),
        Constraint::Length(25),
        Constraint::Length(5),
        Constraint::Length(5),
        Constraint::Length(10),
        Constraint::Length(10),
        Constraint::Length(8),
        Constraint::Length(10),
    ];

    let table = Table::new(rows, widths)
        .header(header)
        .block(Block::default()
            .title(" GPU Devices ")
            .title_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Blue)))
        .row_highlight_style(Style::default().add_modifier(Modifier::REVERSED));

    frame.render_widget(table, area);
}

fn render_benchmarks(frame: &mut Frame, state: &AppState, area: Rect) {
    if state.benchmark.is_none() {
        let msg = Paragraph::new("Press [R] to run benchmarks")
            .style(Style::default().fg(Color::Yellow))
            .alignment(Alignment::Center)
            .block(Block::default()
                .title(" Matrix Multiplication Benchmark ")
                .title_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Blue)));
        frame.render_widget(msg, area);
        return;
    }

    let bench = state.benchmark.as_ref().unwrap();

    let layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(10), Constraint::Length(6)])
        .split(area);

    // Benchmark info
    let info = Paragraph::new(vec![
        Line::from(vec![
            Span::styled("Matrix Size: ", Style::default().fg(Color::Gray)),
            Span::styled(format!("{}x{}", bench.matrix_size, bench.matrix_size), Style::default().fg(Color::Cyan)),
            Span::raw("  |  "),
            Span::styled("FLOPs: ", Style::default().fg(Color::Gray)),
            Span::styled(format!("{:.2}G", bench.total_flops / 1e9), Style::default().fg(Color::Cyan)),
        ]),
    ])
    .block(Block::default()
        .title(" Benchmark Info ")
        .title_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Blue)));
    frame.render_widget(info, layout[0]);

    // Results table
    let header_cells = ["Kernel", "Time (ms)", "GFLOPS", "Speedup", "Efficiency"]
        .iter()
        .map(|h| Cell::from(*h).style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)));
    let header = Row::new(header_cells).height(1);

    let cublas_gflops = bench.results.last().map(|r| r.gflops).unwrap_or(1.0);

    let rows: Vec<Row> = bench.results.iter().map(|r| {
        let efficiency = r.gflops / cublas_gflops * 100.0;
        let color = if efficiency > 90.0 {
            Color::Green
        } else if efficiency > 50.0 {
            Color::Yellow
        } else {
            Color::Red
        };

        Row::new(vec![
            Cell::from(r.name.clone()),
            Cell::from(format!("{:.4}", r.time_ms)),
            Cell::from(format!("{:.2}", r.gflops)).style(Style::default().fg(color)),
            Cell::from(format!("{:.2}x", r.speedup)),
            Cell::from(format!("{:.1}%", efficiency)).style(Style::default().fg(color)),
        ])
    }).collect();

    let widths = [
        Constraint::Length(28),
        Constraint::Length(12),
        Constraint::Length(12),
        Constraint::Length(10),
        Constraint::Length(12),
    ];

    let table = Table::new(rows, widths)
        .header(header)
        .block(Block::default()
            .title(" Results ")
            .title_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Blue)))
        .row_highlight_style(Style::default().add_modifier(Modifier::REVERSED));

    frame.render_widget(table, layout[1]);

    // Summary
    let best_shared = bench.results.iter().take(3).map(|r| r.gflops).fold(0.0f64, f64::max);
    let wmma_gflops = bench.results.get(3).map(|r| r.gflops).unwrap_or(0.0);

    let summary_lines = vec![
        Line::from(vec![
            Span::styled("Best Shared Memory:  ", Style::default().fg(Color::Gray)),
            Span::styled(format!("{:>10.2} GFLOPS", best_shared), Style::default().fg(Color::Yellow)),
            Span::styled(format!(" ({:.1}% of cuBLAS)", best_shared / cublas_gflops * 100.0), Style::default().fg(Color::Gray)),
        ]),
        Line::from(vec![
            Span::styled("Tensor Core WMMA:    ", Style::default().fg(Color::Gray)),
            Span::styled(format!("{:>10.2} GFLOPS", wmma_gflops), Style::default().fg(Color::Green)),
            Span::styled(format!(" ({:.1}% of cuBLAS)", wmma_gflops / cublas_gflops * 100.0), Style::default().fg(Color::Gray)),
        ]),
        Line::from(vec![
            Span::styled("cuBLAS SGEMM:        ", Style::default().fg(Color::Gray)),
            Span::styled(format!("{:>10.2} GFLOPS", cublas_gflops), Style::default().fg(Color::Cyan)),
            Span::styled(" (reference)", Style::default().fg(Color::Gray)),
        ]),
    ];

    let summary = Paragraph::new(summary_lines)
        .block(Block::default()
            .title(" Summary ")
            .title_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Blue)));
    frame.render_widget(summary, layout[2]);
}

// ============================================================================
// Main
// ============================================================================

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize CUDA first (before TUI)
    let _ = CudaContext::new(0)?;  // Initialize driver

    let version_info = get_version_info();

    // Get all device info
    let device_count = CudaContext::device_count()?;
    let mut devices = Vec::new();
    for i in 0..device_count as usize {
        let ctx = CudaContext::new(i)?;
        if let Ok(info) = get_device_info(&ctx, i) {
            devices.push(info);
        }
    }

    let mut state = AppState {
        version_info,
        devices,
        benchmark: None,
        selected_tab: 0,
        scroll_offset: 0,
        running_benchmark: false,
        status_message: String::new(),
    };

    // Setup terminal
    enable_raw_mode()?;
    stdout().execute(EnterAlternateScreen)?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout()))?;

    // Main loop
    loop {
        terminal.draw(|frame| render_ui(frame, &state))?;

        if event::poll(Duration::from_millis(100))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Char('Q') | KeyCode::Esc => break,
                        KeyCode::Char('1') => state.selected_tab = 0,
                        KeyCode::Char('2') => state.selected_tab = 1,
                        KeyCode::Char('3') => state.selected_tab = 2,
                        KeyCode::Char('r') | KeyCode::Char('R') => {
                            if !state.running_benchmark {
                                state.running_benchmark = true;
                                state.status_message = "Running benchmark...".to_string();

                                // Draw loading state
                                terminal.draw(|frame| render_ui(frame, &state))?;

                                // Run benchmark
                                let ctx = CudaContext::new(0)?;
                                match run_benchmarks(&ctx) {
                                    Ok(bench) => {
                                        state.benchmark = Some(bench);
                                        state.selected_tab = 2;  // Switch to benchmark tab
                                    }
                                    Err(e) => {
                                        state.status_message = format!("Error: {}", e);
                                    }
                                }
                                state.running_benchmark = false;
                            }
                        }
                        KeyCode::Left => {
                            if state.selected_tab > 0 {
                                state.selected_tab -= 1;
                            }
                        }
                        KeyCode::Right => {
                            if state.selected_tab < 2 {
                                state.selected_tab += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Restore terminal
    disable_raw_mode()?;
    stdout().execute(LeaveAlternateScreen)?;

    Ok(())
}
