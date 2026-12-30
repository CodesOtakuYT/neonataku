mod math;
mod observability;
mod texture;
mod vulkan;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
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
            .with_title("Vulkan 1.4 3D Cube (Descriptor Heaps + Host Image Copy + Reverse-Z)")
            .with_inner_size(LogicalSize::new(1024, 768));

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
                        physical_key: PhysicalKey::Code(KeyCode::Escape),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                tracing::info!("Escape pressed, shutting down cleanly");
                event_loop.exit();
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::KeyV),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.toggle_present_mode();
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
