mod camera;
mod gltf_loader;
mod ibl;
mod math;
mod mesh;
mod observability;
mod octree_planet;
mod scene;
mod smooth_voxel;
mod texture;
mod ui;
mod voxel_planet;
mod vulkan;

use std::path::PathBuf;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use vulkan::VulkanRenderer;

struct App {
    gltf_path: Option<PathBuf>,
    window: Option<Window>,
    renderer: Option<VulkanRenderer>,
    mouse_locked: bool,
}

impl App {
    fn set_mouse_locked(&mut self, locked: bool) {
        self.mouse_locked = locked;
        if let Some(window) = self.window.as_ref() {
            if locked {
                let _ = window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
                window.set_cursor_visible(false);
            } else {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                window.set_cursor_visible(true);
            }
        }
        if !locked && let Some(renderer) = self.renderer.as_mut() {
            renderer.clear_camera_keys();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let _span = tracing::info_span!("app_init").entered();
        let attrs = Window::default_attributes()
            .with_title("Neonataku Vulkan 1.4 GPU-Driven Engine (glTF + MaterialX OpenPBR + DGC + Mesh Shaders)")
            .with_inner_size(LogicalSize::new(1280, 800))
            .with_visible(false);

        let window = event_loop
            .create_window(attrs)
            .expect("failed to create window");
        let renderer = VulkanRenderer::new(&window, self.gltf_path.as_deref())
            .expect("failed to initialize Vulkan 1.4");
        window.set_visible(true);

        self.window = Some(window);
        self.renderer = Some(renderer);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                tracing::info!("Close requested, shutting down cleanly");
                event_loop.exit();
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat,
                        ..
                    },
                ..
            } => {
                let pressed = state == ElementState::Pressed;
                match code {
                    KeyCode::KeyW => {
                        if let Some(r) = self.renderer.as_mut() {
                            r.on_move_key('w', pressed);
                        }
                    }
                    KeyCode::KeyS => {
                        if let Some(r) = self.renderer.as_mut() {
                            r.on_move_key('s', pressed);
                        }
                    }
                    KeyCode::KeyA => {
                        if let Some(r) = self.renderer.as_mut() {
                            r.on_move_key('a', pressed);
                        }
                    }
                    KeyCode::KeyD => {
                        if let Some(r) = self.renderer.as_mut() {
                            r.on_move_key('d', pressed);
                        }
                    }
                    KeyCode::KeyE => {
                        if let Some(r) = self.renderer.as_mut() {
                            r.on_move_key('e', pressed);
                        }
                    }
                    KeyCode::KeyQ => {
                        if let Some(r) = self.renderer.as_mut() {
                            r.on_move_key('q', pressed);
                        }
                    }
                    KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                        if let Some(r) = self.renderer.as_mut() {
                            r.on_move_key('^', pressed);
                        }
                    }
                    KeyCode::Escape if pressed && !repeat => {
                        if self.mouse_locked {
                            self.set_mouse_locked(false);
                        } else {
                            tracing::info!("Escape pressed, shutting down cleanly");
                            event_loop.exit();
                        }
                    }
                    KeyCode::KeyP if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.toggle_plane_mode();
                        }
                    }
                    KeyCode::KeyV if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.toggle_present_mode();
                        }
                    }
                    KeyCode::KeyM if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.cycle_render_mode();
                        }
                    }
                    KeyCode::Space if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.toggle_pause();
                        }
                    }
                    KeyCode::Tab if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut()
                            && let Err(e) = renderer.switch_scene(1)
                        {
                            tracing::error!(error = %e, "Scene switch failed");
                        }
                    }
                    KeyCode::BracketRight if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut()
                            && let Err(e) = renderer.switch_scene(1)
                        {
                            tracing::error!(error = %e, "Scene switch failed");
                        }
                    }
                    KeyCode::BracketLeft if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut()
                            && let Err(e) = renderer.switch_scene(-1)
                        {
                            tracing::error!(error = %e, "Scene switch failed");
                        }
                    }
                    KeyCode::KeyR if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.reset_camera();
                        }
                    }
                    KeyCode::Digit1 if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.select_instance_preset(0);
                        }
                    }
                    KeyCode::Digit2 if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.select_instance_preset(1);
                        }
                    }
                    KeyCode::Digit3 if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.select_instance_preset(2);
                        }
                    }
                    KeyCode::Digit4 if pressed && !repeat => {
                        if let Some(renderer) = self.renderer.as_mut() {
                            renderer.select_instance_preset(3);
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
                ..
            } => {
                if !self.mouse_locked {
                    self.set_mouse_locked(true);
                }
            }
            WindowEvent::Focused(false) => {
                if self.mouse_locked {
                    self.set_mouse_locked(false);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) / 48.0,
                };
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.on_scroll(lines);
                }
            }
            WindowEvent::Resized(size) => {
                tracing::debug!(width = size.width, height = size.height, "Window resized");
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.mark_resized(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                if let (Some(window), Some(renderer)) =
                    (self.window.as_ref(), self.renderer.as_mut())
                {
                    if let Err(err) = renderer.render(window) {
                        tracing::error!(error = %err, "Render error");
                        event_loop.exit();
                    }
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if self.mouse_locked
            && let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && let Some(renderer) = self.renderer.as_mut()
        {
            renderer.on_mouse_delta(dx, dy);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn parse_gltf_arg() -> Option<PathBuf> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--galaxy") {
        return None;
    }
    if args.iter().any(|a| a == "--voxel-planet") {
        return Some(PathBuf::from("builtin:voxel-planet"));
    }
    if args.iter().any(|a| a == "--smooth-voxel") {
        return Some(PathBuf::from("builtin:smooth-voxel"));
    }
    if args.iter().any(|a| a == "--octree-planet") {
        return Some(PathBuf::from("builtin:octree-planet"));
    }
    if let Some(pos) = args.iter().position(|a| a == "--gltf")
        && let Some(p) = args.get(pos + 1)
    {
        return Some(PathBuf::from(p));
    }
    let default_glb = PathBuf::from("assets/DamagedHelmet.glb");
    if default_glb.is_file() {
        Some(default_glb)
    } else {
        None
    }
}

fn main() {
    observability::init_tracing();

    let gltf_path = parse_gltf_arg();
    if std::env::args().any(|arg| arg == "--verify") {
        let _span = tracing::info_span!("headless_verify").entered();
        if let Err(err) = vulkan::run_headless_verify(gltf_path.as_deref()) {
            tracing::error!(error = %err, "Headless GPU verification failed");
            std::process::exit(1);
        }
        return;
    }

    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        gltf_path,
        window: None,
        renderer: None,
        mouse_locked: false,
    };
    event_loop.run_app(&mut app).expect("event loop error");
}
