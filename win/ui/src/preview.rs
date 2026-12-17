//! The preview's drawing: the newest NV12 frame in two wgpu textures (R8 Y, RG8 UV), one upload per frame, and
//! lib.rs's BT.709 full-range shader to RGB in egui's own render pass; bilinear scaling, or 1:1 by the uv rect.

use crate::camera::{H, W};
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, ScreenDescriptor, wgpu};
use std::sync::Arc;

struct Res {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    y: wgpu::Texture,
    uv: wgpu::Texture,
    ubuf: wgpu::Buffer,
}

pub fn init(rs: &egui_wgpu::RenderState) {
    let d = &rs.device;
    let tex = |label, format, w, h| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    };
    let (y, uv) = (tex("nv12 y", wgpu::TextureFormat::R8Unorm, W, H), tex("nv12 uv", wgpu::TextureFormat::Rg8Unorm, W / 2, H / 2));
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("nv12"),
        source: wgpu::ShaderSource::Wgsl(despudder_ui::SHADER.into()),
    });
    let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("nv12"),
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(rs.target_format.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let ubuf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nv12 uv rect"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let (yv, uvv) = (y.create_view(&Default::default()), uv.create_view(&Default::default()));
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nv12"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&yv) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&uvv) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: ubuf.as_entire_binding() },
        ],
    });
    rs.renderer.write().callback_resources.insert(Res { pipeline, bind, y, uv, ubuf });
}

/// One preview draw: a new frame to upload (None: keep the last), and the part of the picture to show (u0, v0, u1, v1).
pub struct Draw {
    pub frame: Option<Arc<Vec<u8>>>,
    pub uv: [f32; 4],
}

impl CallbackTrait for Draw {
    fn prepare(
        &self,
        _: &wgpu::Device,
        queue: &wgpu::Queue,
        _: &ScreenDescriptor,
        _: &mut wgpu::CommandEncoder,
        res: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(r) = res.get::<Res>() else { return vec![] };
        if let Some(f) = &self.frame {
            let put = |t: &wgpu::Texture, data: &[u8], w: usize, h: usize| {
                queue.write_texture(
                    t.as_image_copy(),
                    data,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W as u32), rows_per_image: None },
                    wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
                );
            };
            put(&r.y, &f[..W * H], W, H);
            put(&r.uv, &f[W * H..], W / 2, H / 2);
        }
        let bytes: Vec<u8> = self.uv.iter().flat_map(|v| v.to_le_bytes()).collect();
        queue.write_buffer(&r.ubuf, 0, &bytes);
        vec![]
    }

    fn paint(&self, _: eframe::egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &CallbackResources) {
        if let Some(r) = res.get::<Res>() {
            pass.set_pipeline(&r.pipeline);
            pass.set_bind_group(0, &r.bind, &[]);
            pass.draw(0..4, 0..1);
        }
    }
}
