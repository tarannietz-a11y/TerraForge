mod camera;
mod renderer;
mod scene;

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

use terraforge_world_core::{ChunkCoord, WorldPosition, WorldSeed};

use camera::OrbitCamera;

use renderer::{FrameInput, Renderer, SceneSettings};
use scene::{CubeColor, Scene};

// ==================================================
// APPLICATION
// ==================================================

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,

    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    camera: OrbitCamera,
    settings: SceneSettings,

    scene: Scene,
    rotating: bool,

    orbit_dragging: bool,
    last_cursor: Option<(f64, f64)>,

    last_frame_time: Instant,
}

impl Default for App {
    fn default() -> Self {
        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());

        // Explicit font sizes improve readability on high-DPI displays.
        egui_ctx.global_style_mut(|style| {
            style.text_styles.insert(
                egui::TextStyle::Body,
                egui::FontId::proportional(16.0),
            );
            style.text_styles.insert(
                egui::TextStyle::Button,
                egui::FontId::proportional(15.0),
            );
            style.text_styles.insert(
                egui::TextStyle::Heading,
                egui::FontId::proportional(20.0),
            );
            style.text_styles.insert(
                egui::TextStyle::Small,
                egui::FontId::proportional(13.0),
            );
            style.spacing.slider_width = 160.0;
        });

        Self {
            window: None,
            renderer: None,

            egui_ctx,
            egui_state: None,

            camera: OrbitCamera::default(),
            settings: SceneSettings::default(),

            scene: Scene::playground(),
            rotating: true,

            orbit_dragging: false,
            last_cursor: None,

            last_frame_time: Instant::now(),
        }
    }
}

// ==================================================
// MAIN
// ==================================================

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("==============================");
    println!("       TERRAFORGE 0.1.0");
    println!("       3D PLAYGROUND");
    println!("==============================");

    // World Core test initialization
    let seed = WorldSeed::new(42);

    let origin_chunk = ChunkCoord::from_position(WorldPosition::new(0.0, 0.0), 256.0)
        .expect("Origin must be valid");

    println!("World Seed: {}", seed.value());

    println!("Origin Chunk: {}, {}", origin_chunk.x, origin_chunk.z);

    // Window event loop
    let event_loop = EventLoop::new()?;

    event_loop.set_control_flow(ControlFlow::Wait);

    let mut app = App::default();

    event_loop.run_app(&mut app)?;

    Ok(())
}

// ==================================================
// WINDOW INITIALIZATION
// ==================================================

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        println!("[TerraForge] Creating window...");

        let attributes = Window::default_attributes()
            .with_title("TerraForge 0.1.0")
            .with_inner_size(LogicalSize::new(1440.0, 900.0));

        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),

            Err(error) => {
                eprintln!("[TerraForge] Window error: {error}");

                event_loop.exit();
                return;
            }
        };

        // Create wgpu instance with Wayland display handle.
        let display_handle = event_loop.owned_display_handle();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(display_handle),
        ));

        println!("[TerraForge] Initializing renderer...");

        let renderer = pollster::block_on(Renderer::new(window.clone(), instance));

        let renderer = match renderer {
            Ok(renderer) => renderer,

            Err(error) => {
                eprintln!("[TerraForge] Renderer initialization failed: {error}");

                event_loop.exit();
                return;
            }
        };

        println!("[TerraForge] Creating GUI integration...");

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            Some(renderer.max_texture_dimension_2d() as usize),
        );

        self.window = Some(window.clone());
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);

        self.last_frame_time = Instant::now();

        println!("[TerraForge] Ready.");

        window.request_redraw();
    }

    // ==================================================
    // WINDOW EVENTS
    // ==================================================

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.clone() else {
            return;
        };

        if window.id() != window_id {
            return;
        }

        // Forward events to egui first.
        let consumed = self
            .egui_state
            .as_mut()
            .map(|state| state.on_window_event(&window, &event).consumed)
            .unwrap_or(false);

        match event {
            WindowEvent::CloseRequested => {
                println!("[TerraForge] Shutdown requested.");

                // Release UI state first, then GPU resources, then the window.
                // Keep the event loop alive throughout native resource teardown.
                self.egui_state.take();
                println!("[TerraForge] GUI integration released.");

                self.renderer.take();
                println!("[TerraForge] Renderer released.");

                self.window.take();
                println!("[TerraForge] Window released.");

                println!("[TerraForge] Shutdown complete.");
                event_loop.exit();
            }

            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size);
                }

                window.request_redraw();
            }

            // Right mouse button: Orbit camera
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right,
                ..
            } => {
                self.orbit_dragging = state == ElementState::Pressed && !consumed;

                self.last_cursor = None;
            }

            // Mouse movement
            WindowEvent::CursorMoved { position, .. } => {
                if self.orbit_dragging
                    && !consumed
                    && let Some((last_x, last_y)) = self.last_cursor
                {
                    self.camera.orbit(position.x - last_x, position.y - last_y);
                }

                self.last_cursor = Some((position.x, position.y));
            }

            // Mouse wheel: Zoom
            WindowEvent::MouseWheel { delta, .. } => {
                if !consumed {
                    let zoom = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,

                        MouseScrollDelta::PixelDelta(position) => position.y as f32 / 80.0,
                    };

                    self.camera.zoom(zoom);
                }
            }

            WindowEvent::Focused(false) => {
                self.orbit_dragging = false;
                self.last_cursor = None;
            }

            WindowEvent::RedrawRequested => {
                self.redraw();
            }

            _ => {}
        }
    }

    // ==================================================
    // FRAME SCHEDULING
    // ==================================================

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }

        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_millis(16),
        ));
    }
}

// ==================================================
// FRAME DRAWING
// ==================================================

impl App {
    fn redraw(&mut self) {
        let Some(window) = self.window.clone() else {
            return;
        };

        let size = window.inner_size();

        if size.width == 0 || size.height == 0 {
            return;
        }

        // Collect egui input.
        let raw_input = match &mut self.egui_state {
            Some(state) => state.take_egui_input(&window),
            None => return,
        };

        // Run egui 0.38 UI pass.
        let egui_ctx = self.egui_ctx.clone();

        let output = egui_ctx.run_ui(raw_input, |ui| {
            draw_topbar(
                ui,
                &mut self.camera,
                &mut self.settings,
                &mut self.scene,
                &mut self.rotating,
            );
        });

        // Advance the camera itself, not the scene objects. Because yaw is
        // updated cumulatively from its current value, pausing preserves the
        // exact position and resuming continues from that same position.
        let now = Instant::now();
        let delta_seconds = now
            .duration_since(self.last_frame_time)
            .as_secs_f32()
            .min(0.1);
        self.last_frame_time = now;

        if self.rotating {
            self.camera.rotate_automatically(delta_seconds);
        }

        // Send platform output back to winit.
        if let Some(state) = &mut self.egui_state {
            state.handle_platform_output(&window, output.platform_output);
        }

        // Convert GUI shapes into rendering primitives.
        let paint_jobs = self
            .egui_ctx
            .tessellate(output.shapes, output.pixels_per_point);

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.width, size.height],

            pixels_per_point: output.pixels_per_point,
        };

        // Render 3D scene and 2D GUI.
        if let Some(renderer) = &mut self.renderer {
            renderer.render(
                &window,
                FrameInput {
                    camera: &self.camera,
                    settings: &self.settings,
                    scene: &self.scene,

                    paint_jobs: &paint_jobs,
                    screen_descriptor: &screen_descriptor,
                    textures_delta: output.textures_delta,
                },
            );
        }
    }
}

// ==================================================
// TOPBAR
// ==================================================

fn draw_topbar(
    root_ui: &mut egui::Ui,

    camera: &mut OrbitCamera,
    settings: &mut SceneSettings,

    scene: &mut Scene,
    rotating: &mut bool,
) {
    // egui 0.38 uses Panel instead of TopBottomPanel.
    egui::Panel::top("main_topbar").show(root_ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.heading("TerraForge");

            ui.separator();

            // ACTIVE SCENE OBJECT MATERIAL
            ui.label("Objekt:");

            if let Some(object) = scene.first_object_mut() {
                egui::ComboBox::from_id_salt("cube_color")
                    .selected_text(object.color.label())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut object.color, CubeColor::Blue, "Blau");
                        ui.selectable_value(&mut object.color, CubeColor::Red, "Rot");
                        ui.selectable_value(&mut object.color, CubeColor::Green, "Grün");
                        ui.selectable_value(&mut object.color, CubeColor::Gold, "Gold");
                        ui.selectable_value(&mut object.color, CubeColor::Violet, "Violett");
                        ui.selectable_value(&mut object.color, CubeColor::White, "Weiß");
                    });
            } else {
                ui.label("Keine Szeneobjekte");
            }

            ui.separator();

            // CAMERA
            egui::containers::menu::MenuButton::new("Kamera")
                .config(
                    egui::containers::menu::MenuConfig::default()
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                )
                .ui(ui, |ui| {
                if ui.button("Ansicht zurücksetzen").clicked() {
                    *camera = OrbitCamera::default();
                }

                ui.separator();

                ui.add(
                    egui::Slider::new(&mut camera.fov_degrees, 25.0..=90.0)
                        .text("Sichtfeld")
                        .suffix("°")
                        .show_value(true),
                );

                ui.separator();

                ui.label("Rechtsklick + Ziehen: Orbit");
                ui.label("Mausrad: Zoom");
            });

            // LIGHT
            egui::containers::menu::MenuButton::new("Licht")
                .config(
                    egui::containers::menu::MenuConfig::default()
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                )
                .ui(ui, |ui| {
                ui.checkbox(&mut settings.light_enabled, "Licht aktiv");

                ui.add(
                    egui::Slider::new(&mut settings.light_intensity, 0.0..=8.0)
                        .text("Intensität")
                        .show_value(true),
                );

                ui.separator();

                ui.label("Lichtposition");

                ui.add(
                    egui::Slider::new(&mut settings.light_position[0], -8.0..=8.0)
                        .text("X")
                        .show_value(true),
                );

                ui.add(
                    egui::Slider::new(&mut settings.light_position[1], -8.0..=8.0)
                        .text("Y")
                        .show_value(true),
                );

                ui.add(
                    egui::Slider::new(&mut settings.light_position[2], -8.0..=8.0)
                        .text("Z")
                        .show_value(true),
                );
            });

            // TEXTURES
            egui::containers::menu::MenuButton::new("Textur")
                .config(
                    egui::containers::menu::MenuConfig::default()
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                )
                .ui(ui, |ui| {
                ui.checkbox(&mut settings.checker_texture, "Schachbretttextur");

                if settings.checker_texture {
                    ui.add(
                        egui::Slider::new(&mut settings.checker_scale, 2.0..=16.0)
                            .text("Kacheln")
                            .show_value(true),
                    );
                }

                ui.separator();

                ui.label("Prozedurales UV-Muster");
            });

            ui.separator();

            // ROTATION
            ui.checkbox(rotating, "Kamera-Rotation");

            ui.separator();

            ui.label("Orbit: Rechtsklick + Ziehen");
        });
    });
}
