use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

use crate::{
    camera::OrbitCamera,
    scene::{PrimitiveMesh, Scene},
};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MAX_SCENE_OBJECTS: usize = 64;

// ==================================================
// Material colors and scene objects are defined in scene.rs.

// SCENE SETTINGS
// ==================================================

pub struct SceneSettings {
    pub light_enabled: bool,
    pub light_intensity: f32,
    pub light_position: [f32; 3],

    pub checker_texture: bool,
    pub checker_scale: f32,
}

impl Default for SceneSettings {
    fn default() -> Self {
        Self {
            light_enabled: true,
            light_intensity: 3.5,
            light_position: [-3.0, 4.0, 4.0],

            checker_texture: false,
            checker_scale: 8.0,
        }
    }
}

// ==================================================
// FRAME INPUT
// ==================================================

pub struct FrameInput<'a> {
    pub camera: &'a OrbitCamera,
    pub settings: &'a SceneSettings,
    pub scene: &'a Scene,

    pub rotating: bool,
    pub elapsed_seconds: f32,

    pub paint_jobs: &'a [egui::epaint::ClippedPrimitive],

    pub screen_descriptor: &'a egui_wgpu::ScreenDescriptor,

    pub textures_delta: egui::epaint::textures::TexturesDelta,
}

// ==================================================
// GPU DATA
// ==================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],

    base_color: [f32; 4],
    camera_pos: [f32; 4],
    light_pos: [f32; 4],
    light_params: [f32; 4],
}

struct ObjectUniform {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

// ==================================================
// RENDERER
// ==================================================

pub struct Renderer {
    // Drop the surface and GPU resources before their owning instance.
    surface: wgpu::Surface<'static>,

    config: wgpu::SurfaceConfiguration,

    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,

    pipeline: wgpu::RenderPipeline,

    object_uniforms: Vec<ObjectUniform>,

    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    num_indices: u32,

    egui_renderer: egui_wgpu::Renderer,

    queue: wgpu::Queue,
    device: wgpu::Device,

    max_texture_dimension_2d: u32,

    // Must be dropped after the surface, device, queue and all GPU resources.
    _instance: wgpu::Instance,
}


impl Drop for Renderer {
    fn drop(&mut self) {
        // Wait for submitted GPU work before wgpu resources are destroyed.
        println!("[TerraForge] Waiting for GPU work to finish...");
        match self.device.poll(wgpu::PollType::wait_indefinitely()) {
            Ok(_) => println!("[TerraForge] GPU work finished."),
            Err(error) => {
                eprintln!("[TerraForge] GPU shutdown synchronization failed: {error:?}");
            }
        }
    }
}

impl Renderer {
    // ==================================================
    // INITIALIZATION
    // ==================================================

    pub async fn new(
        window: Arc<Window>,
        instance: wgpu::Instance,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Create rendering surface.
        let surface = instance.create_surface(window.clone())?;

        // Select GPU adapter.
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,

                compatible_surface: Some(&surface),

                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await?;

        let info = adapter.get_info();

        println!();
        println!("GPU INFORMATION");
        println!("---------------");
        println!("Name: {}", info.name);
        println!("Backend: {:?}", info.backend);
        println!("Device Type: {:?}", info.device_type);

        // Hardware limits.
        let adapter_limits = adapter.limits();

        let max_texture_dimension_2d = adapter_limits.max_texture_dimension_2d;

        println!("Max Texture Dimension: {}", max_texture_dimension_2d);

        // Request device.
        let required_limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits);

        let descriptor = wgpu::DeviceDescriptor {
            label: Some("TerraForge Device"),

            required_features: wgpu::Features::empty(),

            required_limits,

            ..Default::default()
        };

        let (device, queue) = adapter.request_device(&descriptor).await?;

        // Configure surface.
        let size = window.inner_size();

        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| std::io::Error::other("Surface configuration unsupported"))?;

        config.present_mode = wgpu::PresentMode::Fifo;
        config.desired_maximum_frame_latency = 2;

        surface.configure(&device, &config);

        // Create depth buffer.
        let (depth_texture, depth_view) =
            Self::create_depth_texture(&device, config.width, config.height);

        // Create shader module.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TerraForge Cube Shader"),

            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        // Uniform layout.
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Scene Uniform Layout"),

            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,

                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,

                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },

                count: None,
            }],
        });

        // Allocate an independent uniform buffer for each scene object.
        let object_uniforms = (0..MAX_SCENE_OBJECTS)
            .map(|_| {
                let initial_globals = Globals::zeroed();

                let buffer = device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("Scene Object Uniform Buffer"),
                        contents: bytemuck::bytes_of(&initial_globals),
                        usage: wgpu::BufferUsages::UNIFORM
                            | wgpu::BufferUsages::COPY_DST,
                    }
                );

                let bind_group = device.create_bind_group(
                    &wgpu::BindGroupDescriptor {
                        label: Some("Scene Object Uniform Bind Group"),
                        layout: &uniform_layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buffer.as_entire_binding(),
                        }],
                    }
                );

                ObjectUniform { buffer, bind_group }
            })
            .collect::<Vec<_>>();

                // Pipeline layout.
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cube Pipeline Layout"),

            bind_group_layouts: &[Some(&uniform_layout)],

            immediate_size: 0,
        });

        // Vertex attributes.
        const ATTRIBUTES: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2
        ];

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,

            step_mode: wgpu::VertexStepMode::Vertex,

            attributes: &ATTRIBUTES,
        };

        let vertex_buffers = [Some(vertex_layout)];

        let color_targets = [Some(wgpu::ColorTargetState {
            format: config.format,

            blend: Some(wgpu::BlendState::ALPHA_BLENDING),

            write_mask: wgpu::ColorWrites::ALL,
        })];

        // Create cube render pipeline.
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("TerraForge Cube Pipeline"),

            layout: Some(&pipeline_layout),

            vertex: wgpu::VertexState {
                module: &shader,

                entry_point: Some("vs_main"),

                compilation_options: Default::default(),

                buffers: &vertex_buffers,
            },

            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },

            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,

                depth_write_enabled: Some(true),

                depth_compare: Some(wgpu::CompareFunction::Less),

                stencil: Default::default(),
                bias: Default::default(),
            }),

            multisample: wgpu::MultisampleState::default(),

            fragment: Some(wgpu::FragmentState {
                module: &shader,

                entry_point: Some("fs_main"),

                compilation_options: Default::default(),

                targets: &color_targets,
            }),

            multiview_mask: None,
            cache: None,
        });

        // Create cube geometry.
        let vertices = cube_vertices();
        let indices = cube_indices();

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cube Vertex Buffer"),

            contents: bytemuck::cast_slice(&vertices),

            usage: wgpu::BufferUsages::VERTEX,
        });

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cube Index Buffer"),

            contents: bytemuck::cast_slice(&indices),

            usage: wgpu::BufferUsages::INDEX,
        });

        // Create egui renderer.
        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            config.format,
            egui_wgpu::RendererOptions {
                // Use software filtering for consistent font-atlas sampling
                // across different GPU drivers, including Raspberry Pi V3D.
                predictable_texture_filtering: true,
                dithering: false,
                ..Default::default()
            },
        );

        Ok(Self {
            surface,

            config,

            _depth_texture: depth_texture,
            depth_view,

            pipeline,

            object_uniforms,

            vertex_buffer,
            index_buffer,
            num_indices: indices.len() as u32,

            egui_renderer,

            queue,
            device,

            max_texture_dimension_2d,

            _instance: instance,
        })
    }

    // ==================================================
    // PUBLIC GPU INFORMATION
    // ==================================================

    pub fn max_texture_dimension_2d(&self) -> u32 {
        self.max_texture_dimension_2d
    }

    // ==================================================
    // DEPTH TEXTURE
    // ==================================================

    fn create_depth_texture(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("TerraForge Depth Texture"),

            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },

            mip_level_count: 1,
            sample_count: 1,

            dimension: wgpu::TextureDimension::D2,

            format: DEPTH_FORMAT,

            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,

            view_formats: &[],
        });

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        (texture, view)
    }

    // ==================================================
    // RESIZE
    // ==================================================

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }

        self.config.width = size.width;
        self.config.height = size.height;

        self.surface.configure(&self.device, &self.config);

        let (depth_texture, depth_view) =
            Self::create_depth_texture(&self.device, size.width, size.height);

        self._depth_texture = depth_texture;
        self.depth_view = depth_view;
    }

    // ==================================================
    // FRAME RENDERING
    // ==================================================

    pub fn render(&mut self, window: &Window, input: FrameInput<'_>) {
        let FrameInput {
            camera,
            settings,
            scene,
            rotating,
            elapsed_seconds,
            paint_jobs,
            screen_descriptor,
            mut textures_delta,
        } = input;

        // --------------------------------------------------
        // Update egui textures.
        // Each texture can contain multiple image deltas.
        // --------------------------------------------------

        // Apply and consume all egui texture updates.
        for (id, deltas) in textures_delta.set.drain() {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, id, &delta);
            }
        }

        // --------------------------------------------------
        // Acquire surface frame.
        // --------------------------------------------------

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,

            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,

            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                for id in textures_delta.free.drain() {
                    self.egui_renderer.free_texture(&id);
                }
                return;
            }

            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => {
                for id in textures_delta.free.drain() {
                    self.egui_renderer.free_texture(&id);
                }
                return;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // --------------------------------------------------
        // Camera matrices.
        let aspect_ratio =
            self.config.width as f32
            / self.config.height.max(1) as f32;

        let (view_proj, camera_position) =
            camera.view_projection(aspect_ratio);

        // Update one independent uniform buffer per visible scene object.
        let mut visible_objects = Vec::new();

        for object in scene
            .objects
            .iter()
            .filter(|object| object.visible)
            .take(MAX_SCENE_OBJECTS)
        {
            let angle = if rotating && object.auto_rotate {
                elapsed_seconds * 0.8
            } else {
                0.0
            };

            let rotation =
                Mat4::from_rotation_y(angle)
                * Mat4::from_rotation_x(angle * 0.55);

            let model = object.transform * rotation;

            let globals = Globals {
                view_proj: view_proj.to_cols_array_2d(),
                model: model.to_cols_array_2d(),
                base_color: object.color.rgba(),

                camera_pos: [
                    camera_position.x,
                    camera_position.y,
                    camera_position.z,
                    1.0,
                ],

                light_pos: [
                    settings.light_position[0],
                    settings.light_position[1],
                    settings.light_position[2],
                    1.0,
                ],

                light_params: [
                    settings.light_intensity,
                    if settings.light_enabled { 1.0 } else { 0.0 },
                    if settings.checker_texture { 1.0 } else { 0.0 },
                    settings.checker_scale,
                ],
            };

            let object_index = visible_objects.len();
            let uniform = &self.object_uniforms[object_index];

            self.queue.write_buffer(
                &uniform.buffer,
                0,
                bytemuck::bytes_of(&globals),
            );

            visible_objects.push(object);
        }

        // Command encoder.
        // --------------------------------------------------

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("TerraForge Frame Encoder"),
            });

        // Prepare egui vertex/index buffers.
        let user_command_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            paint_jobs,
            screen_descriptor,
        );

        // --------------------------------------------------
        // 3D RENDER PASS.
        // --------------------------------------------------

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TerraForge 3D Scene"),

                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,

                    depth_slice: None,
                    resolve_target: None,

                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.025,
                            g: 0.035,
                            b: 0.055,
                            a: 1.0,
                        }),

                        store: wgpu::StoreOp::Store,
                    },
                })],

                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,

                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),

                    stencil_ops: None,
                }),

                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&self.pipeline);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.set_index_buffer(
                self.index_buffer.slice(..),
                wgpu::IndexFormat::Uint16,
            );

            for (index, object) in visible_objects.iter().enumerate() {
                match object.mesh {
                    PrimitiveMesh::Cube => {
                        pass.set_bind_group(
                            0,
                            &self.object_uniforms[index].bind_group,
                            &[],
                        );

                        pass.draw_indexed(
                            0..self.num_indices,
                            0,
                            0..1,
                        );
                    }
                }
            }
        }

        // --------------------------------------------------
        // 2D EGUI RENDER PASS.
        // --------------------------------------------------

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TerraForge GUI"),

                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,

                    depth_slice: None,
                    resolve_target: None,

                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],

                depth_stencil_attachment: None,

                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            self.egui_renderer
                .render(&mut pass.forget_lifetime(), paint_jobs, screen_descriptor);
        }

        // --------------------------------------------------
        // Submit GPU commands.
        // --------------------------------------------------

        self.queue.submit(
            user_command_buffers
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );

        // --------------------------------------------------
        // Free unused egui textures.
        // --------------------------------------------------

        for id in textures_delta.free.drain() {
            self.egui_renderer.free_texture(&id);
        }

        // Present frame.
        window.pre_present_notify();

        self.queue.present(frame);
    }
}

// ==================================================
// CUBE GEOMETRY
// ==================================================

fn cube_vertices() -> [Vertex; 24] {
    let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
        (
            [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
            [0.0, 0.0, 1.0],
        ),
        (
            [
                [1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
            ],
            [0.0, 0.0, -1.0],
        ),
        (
            [
                [1.0, -1.0, 1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
            ],
            [1.0, 0.0, 0.0],
        ),
        (
            [
                [-1.0, -1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [-1.0, 1.0, -1.0],
            ],
            [-1.0, 0.0, 0.0],
        ),
        (
            [
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
            ],
            [0.0, 1.0, 0.0],
        ),
        (
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
                [-1.0, -1.0, 1.0],
            ],
            [0.0, -1.0, 0.0],
        ),
    ];

    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    let mut vertices = [Vertex::zeroed(); 24];

    for (face_index, (positions, normal)) in faces.iter().enumerate() {
        for (i, (position, tex_coord)) in positions.iter().zip(uv.iter()).enumerate() {
            vertices[face_index * 4 + i] = Vertex {
                position: *position,
                normal: *normal,
                uv: *tex_coord,
            };
        }
    }

    vertices
}

fn cube_indices() -> [u16; 36] {
    [
        0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11, 12, 13, 14, 12, 14, 15, 16, 17,
        18, 16, 18, 19, 20, 21, 22, 20, 22, 23,
    ]
}

// ==================================================
// WGSL SHADER
// ==================================================

const SHADER: &str = r#"

struct Globals {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,

    base_color: vec4<f32>,
    camera_pos: vec4<f32>,
    light_pos: vec4<f32>,
    light_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> globals: Globals;


struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};


struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,

    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};


// ==================================================
// VERTEX SHADER
// ==================================================

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;

    let world_position =
        globals.model * vec4<f32>(input.position, 1.0);

    let world_normal =
        globals.model * vec4<f32>(input.normal, 0.0);

    output.clip_position =
        globals.view_proj * world_position;

    output.world_position = world_position.xyz;
    output.world_normal = normalize(world_normal.xyz);
    output.uv = input.uv;

    return output;
}


// ==================================================
// FRAGMENT SHADER
// ==================================================

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(input.world_normal);

    // Point light.
    let to_light =
        globals.light_pos.xyz - input.world_position;

    let distance = max(length(to_light), 0.001);

    let light_direction = to_light / distance;

    // Camera direction.
    let view_direction = normalize(
        globals.camera_pos.xyz - input.world_position
    );

    // Blinn-Phong specular reflection.
    let halfway = normalize(
        light_direction + view_direction
    );

    let diffuse = max(
        dot(normal, light_direction),
        0.0
    );

    let specular = pow(
        max(dot(normal, halfway), 0.0),
        48.0
    );

    // Light attenuation.
    let attenuation =
        1.0 / (1.0 + 0.07 * distance * distance);

    // Ambient illumination.
    let ambient = vec3<f32>(
        0.15,
        0.17,
        0.21
    );

    var lighting = ambient;

    if globals.light_params.y > 0.5 {
        let direct = vec3<f32>(
            1.0,
            0.95,
            0.85
        ) * globals.light_params.x
          * attenuation
          * (diffuse * 0.95 + specular * 0.45);

        lighting += direct;
    }

    // Procedural checker texture.
    var pattern = 1.0;

    if globals.light_params.z > 0.5 {
        let cell = floor(
            input.uv * globals.light_params.w
        );

        let checker_index =
            i32(cell.x + cell.y);

        if (checker_index % 2) == 1 {
            pattern = 0.68;
        }
    }

    let final_color =
        globals.base_color.rgb
        * pattern
        * lighting;

    return vec4<f32>(final_color, 1.0);
}

"#;
