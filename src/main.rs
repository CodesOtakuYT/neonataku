mod camera;
mod math;
mod mesh;
mod observability;
mod texture;
mod vulkan;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use vulkan::VulkanRenderer;

#[derive(Default)]
struct App {
    window: Option<Window>,
    renderer: Option<VulkanRenderer>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let _span = tracing::info_span!("app_init").entered();
        let attrs = Window::default_attributes()
            .with_title("Neonataku Vulkan 1.4 GPU-Driven Engine (Compute Cull + DGC + Mesh Shaders + OpenPBR)")
            .with_inner_size(LogicalSize::new(1280, 800));

        let window = event_loop
            .create_window(attrs)
            .expect("failed to create window");
        let renderer = VulkanRenderer::new(&window).expect("failed to initialize Vulkan 1.4");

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
                        state: ElementState::Pressed,
                        repeat,
                        ..
                    },
                ..
            } => match code {
                KeyCode::Escape => {
                    tracing::info!("Escape pressed, shutting down cleanly");
                    event_loop.exit();
                }
                KeyCode::KeyV if !repeat => {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.toggle_present_mode();
                    }
                }
                KeyCode::KeyM if !repeat => {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.cycle_render_mode();
                    }
                }
                KeyCode::Space if !repeat => {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.toggle_pause();
                    }
                }
                KeyCode::KeyR if !repeat => {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.reset_camera();
                    }
                }
                KeyCode::Digit1 if !repeat => {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.set_instance_count(256);
                    }
                }
                KeyCode::Digit2 if !repeat => {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.set_instance_count(1_024);
                    }
                }
                KeyCode::Digit3 if !repeat => {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.set_instance_count(4_096);
                    }
                }
                KeyCode::Digit4 if !repeat => {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.set_instance_count(16_384);
                    }
                }
                _ => {}
            },
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.on_mouse_drag(state == ElementState::Pressed);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.on_cursor_moved(position.x, position.y);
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

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn main() {
    observability::init_tracing();

    if std::env::args().any(|arg| arg == "--verify") {
        let _span = tracing::info_span!("headless_verify").entered();
        if let Err(err) = vulkan::run_headless_verify() {
            tracing::error!(error = %err, "Headless GPU verification failed");
            std::process::exit(1);
        }
        return;
    }

    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("event loop error");
}
