use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use cosmic_text::{
    Attrs, Buffer, CacheKey, Family, FontSystem, Metrics, Shaping, SwashCache, SwashContent,
};
use taffy::prelude::*;

pub const UI_ATLAS_SIZE: u32 = 1024;
pub const MAX_UI_QUADS: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct UiQuad {
    pub rect: [f32; 4],
    pub uv_rect: [f32; 4],
    pub color: [f32; 4],
    pub border_color: [f32; 4],
    pub params: [f32; 4], // x=corner_radius, y=border_width, z=kind (0=rect, 1=glyph)
}

const _: () = assert!(std::mem::size_of::<UiQuad>() == 80);

pub struct HudSnapshot<'a> {
    pub scene_name: &'a str,
    pub present_mode: &'a str,
    pub shading_mode: &'a str,
    pub fps: f64,
    pub gpu_cull_us: f64,
    pub gpu_render_us: f64,
    pub visible_draws: u32,
    pub total_instances: u32,
    pub nav_line: &'a str,
}

#[derive(Clone, Copy)]
struct AtlasEntry {
    uv_rect: [f32; 4],
    placement_left: i32,
    placement_top: i32,
    width: u32,
    height: u32,
}

struct GlyphAtlas {
    pixels: Vec<u8>, // R8_UNORM, UI_ATLAS_SIZE x UI_ATLAS_SIZE
    cursor_x: u32,
    cursor_y: u32,
    row_height: u32,
    entries: HashMap<CacheKey, AtlasEntry>,
    dirty: bool,
}

impl GlyphAtlas {
    fn new() -> Self {
        Self {
            pixels: vec![0u8; (UI_ATLAS_SIZE * UI_ATLAS_SIZE) as usize],
            cursor_x: 1,
            cursor_y: 1,
            row_height: 0,
            entries: HashMap::new(),
            dirty: true,
        }
    }

    fn get_or_insert(
        &mut self,
        font_system: &mut FontSystem,
        swash_cache: &mut SwashCache,
        cache_key: CacheKey,
    ) -> Option<AtlasEntry> {
        if let Some(&entry) = self.entries.get(&cache_key) {
            return Some(entry);
        }

        let image = swash_cache.get_image_uncached(font_system, cache_key)?;
        let w = image.placement.width;
        let h = image.placement.height;
        if w == 0 || h == 0 {
            let empty = AtlasEntry {
                uv_rect: [0.0; 4],
                placement_left: 0,
                placement_top: 0,
                width: 0,
                height: 0,
            };
            self.entries.insert(cache_key, empty);
            return Some(empty);
        }

        // Shelf-pack with 1px padding to prevent bilinear bleed
        if self.cursor_x + w + 1 >= UI_ATLAS_SIZE {
            self.cursor_x = 1;
            self.cursor_y += self.row_height + 1;
            self.row_height = 0;
        }
        if self.cursor_y + h + 1 >= UI_ATLAS_SIZE {
            // Atlas full: reset cleanly
            self.pixels.fill(0);
            self.entries.clear();
            self.cursor_x = 1;
            self.cursor_y = 1;
            self.row_height = 0;
        }

        let dst_x = self.cursor_x;
        let dst_y = self.cursor_y;
        self.cursor_x += w + 1;
        self.row_height = self.row_height.max(h);

        match image.content {
            SwashContent::Mask => {
                for row in 0..h {
                    let src_start = (row * w) as usize;
                    let dst_start = ((dst_y + row) * UI_ATLAS_SIZE + dst_x) as usize;
                    self.pixels[dst_start..dst_start + w as usize]
                        .copy_from_slice(&image.data[src_start..src_start + w as usize]);
                }
            }
            SwashContent::Color => {
                // Convert RGBA glyph alpha to coverage mask
                for row in 0..h {
                    for col in 0..w {
                        let src_idx = ((row * w + col) * 4 + 3) as usize;
                        let dst_idx = ((dst_y + row) * UI_ATLAS_SIZE + dst_x + col) as usize;
                        self.pixels[dst_idx] = image.data[src_idx];
                    }
                }
            }
            SwashContent::SubpixelMask => {
                for row in 0..h {
                    for col in 0..w {
                        let src_idx = ((row * w + col) * 4) as usize;
                        let r = image.data[src_idx] as u16;
                        let g = image.data[src_idx + 1] as u16;
                        let b = image.data[src_idx + 2] as u16;
                        let dst_idx = ((dst_y + row) * UI_ATLAS_SIZE + dst_x + col) as usize;
                        self.pixels[dst_idx] = ((r + g + b) / 3) as u8;
                    }
                }
            }
        }

        let inv = 1.0 / UI_ATLAS_SIZE as f32;
        let entry = AtlasEntry {
            uv_rect: [
                dst_x as f32 * inv,
                dst_y as f32 * inv,
                (dst_x + w) as f32 * inv,
                (dst_y + h) as f32 * inv,
            ],
            placement_left: image.placement.left,
            placement_top: image.placement.top,
            width: w,
            height: h,
        };
        self.entries.insert(cache_key, entry);
        self.dirty = true;
        Some(entry)
    }
}

pub struct UiSystem {
    font_system: FontSystem,
    swash_cache: SwashCache,
    atlas: GlyphAtlas,
    quads: Vec<UiQuad>,
}

impl UiSystem {
    pub fn new() -> Self {
        Self {
            font_system: FontSystem::new(),
            swash_cache: SwashCache::new(),
            atlas: GlyphAtlas::new(),
            quads: Vec::with_capacity(1024),
        }
    }

    pub fn mark_atlas_dirty(&mut self) {
        self.atlas.dirty = true;
    }

    pub fn take_dirty_atlas(&mut self) -> Option<&[u8]> {
        if self.atlas.dirty {
            self.atlas.dirty = false;
            Some(&self.atlas.pixels)
        } else {
            None
        }
    }

    pub fn quads(&self) -> &[UiQuad] {
        &self.quads
    }

    /// Builds the live Taffy Flexbox HUD + cosmic-text (English + Arabic RTL) quads.
    pub fn build_hud(&mut self, width: u32, height: u32, hud: &HudSnapshot<'_>) {
        self.quads.clear();
        let sw = width as f32;
        let sh = height as f32;

        // 1. Lay out HUD with Taffy Flexbox (top-left telemetry card + bottom-left keybind bar)
        let mut taffy: TaffyTree<()> = TaffyTree::new();

        let title_node = taffy
            .new_leaf(Style {
                size: Size {
                    width: length(390.0_f32),
                    height: length(24.0_f32),
                },
                ..Default::default()
            })
            .unwrap();
        let row1_node = taffy
            .new_leaf(Style {
                size: Size {
                    width: length(390.0_f32),
                    height: length(20.0_f32),
                },
                ..Default::default()
            })
            .unwrap();
        let row2_node = taffy
            .new_leaf(Style {
                size: Size {
                    width: length(390.0_f32),
                    height: length(20.0_f32),
                },
                ..Default::default()
            })
            .unwrap();
        let row3_node = taffy
            .new_leaf(Style {
                size: Size {
                    width: length(390.0_f32),
                    height: length(20.0_f32),
                },
                ..Default::default()
            })
            .unwrap();

        let card_node = taffy
            .new_with_children(
                Style {
                    flex_direction: FlexDirection::Column,
                    padding: Rect {
                        left: length(14.0_f32),
                        right: length(14.0_f32),
                        top: length(10.0_f32),
                        bottom: length(10.0_f32),
                    },
                    gap: Size {
                        width: length(0.0_f32),
                        height: length(4.0_f32),
                    },
                    ..Default::default()
                },
                &[title_node, row1_node, row2_node, row3_node],
            )
            .unwrap();

        let footer_text_node = taffy
            .new_leaf(Style {
                size: Size {
                    width: length(560.0_f32),
                    height: length(18.0_f32),
                },
                ..Default::default()
            })
            .unwrap();
        let footer_node = taffy
            .new_with_children(
                Style {
                    padding: Rect {
                        left: length(12.0_f32),
                        right: length(12.0_f32),
                        top: length(6.0_f32),
                        bottom: length(6.0_f32),
                    },
                    ..Default::default()
                },
                &[footer_text_node],
            )
            .unwrap();

        let root_node = taffy
            .new_with_children(
                Style {
                    size: Size {
                        width: length(sw),
                        height: length(sh),
                    },
                    flex_direction: FlexDirection::Column,
                    justify_content: Some(JustifyContent::SpaceBetween),
                    align_items: Some(AlignItems::FlexStart),
                    padding: Rect {
                        left: length(16.0_f32),
                        right: length(16.0_f32),
                        top: length(16.0_f32),
                        bottom: length(16.0_f32),
                    },
                    ..Default::default()
                },
                &[card_node, footer_node],
            )
            .unwrap();

        let _ = taffy.compute_layout(
            root_node,
            Size {
                width: AvailableSpace::Definite(sw),
                height: AvailableSpace::Definite(sh),
            },
        );

        let card_l = *taffy.layout(card_node).unwrap();
        let title_l = *taffy.layout(title_node).unwrap();
        let r1_l = *taffy.layout(row1_node).unwrap();
        let r2_l = *taffy.layout(row2_node).unwrap();
        let r3_l = *taffy.layout(row3_node).unwrap();
        let footer_l = *taffy.layout(footer_node).unwrap();
        let ft_l = *taffy.layout(footer_text_node).unwrap();

        // 2. Emit SDF rounded-rect panels
        self.push_rect(
            [
                card_l.location.x,
                card_l.location.y,
                card_l.size.width,
                card_l.size.height,
            ],
            [0.03, 0.04, 0.07, 0.76],
            [0.22, 0.78, 0.96, 0.45],
            10.0,
            1.25,
        );
        self.push_rect(
            [
                footer_l.location.x,
                footer_l.location.y,
                footer_l.size.width,
                footer_l.size.height,
            ],
            [0.03, 0.04, 0.07, 0.68],
            [1.0, 1.0, 1.0, 0.14],
            8.0,
            1.0,
        );

        // 3. Emit shaped cosmic-text (HarfRust + BiDi + Arabic RTL + English)
        let cx = card_l.location.x;
        let cy = card_l.location.y;

        self.push_text(
            "NEONATAKU 1.4  |  نيوناتاكو",
            cx + title_l.location.x,
            cy + title_l.location.y,
            title_l.size.width,
            16.0,
            [0.35, 0.88, 1.0, 1.0],
        );

        let line1 = format!(
            "{:.1} FPS  |  GPU {:.0}us (Cull {:.0}us)  |  {}",
            hud.fps,
            hud.gpu_cull_us + hud.gpu_render_us,
            hud.gpu_cull_us,
            hud.present_mode
        );
        self.push_text(
            &line1,
            cx + r1_l.location.x,
            cy + r1_l.location.y,
            r1_l.size.width,
            13.0,
            [0.92, 0.95, 1.0, 0.95],
        );

        let line2 = format!(
            "Scene: {}  |  Draws: {}/{}",
            hud.scene_name, hud.visible_draws, hud.total_instances
        );
        self.push_text(
            &line2,
            cx + r2_l.location.x,
            cy + r2_l.location.y,
            r2_l.size.width,
            13.0,
            [0.75, 0.82, 0.92, 0.9],
        );

        let line3 = if !hud.nav_line.is_empty() {
            hud.nav_line.to_string()
        } else {
            format!("Shading: {}", hud.shading_mode)
        };
        self.push_text(
            &line3,
            cx + r3_l.location.x,
            cy + r3_l.location.y,
            r3_l.size.width,
            13.0,
            [0.75, 0.82, 0.92, 0.9],
        );

        self.push_text(
            "[Click] Lock  [WASD/QE] Fly  [P] Jet  [Shift] Boost  [Tab] Scene  [M] Mode  [V] Sync  [Esc] Unlock",
            footer_l.location.x + ft_l.location.x,
            footer_l.location.y + ft_l.location.y,
            ft_l.size.width,
            12.0,
            [0.70, 0.78, 0.88, 0.85],
        );
    }

    fn push_rect(
        &mut self,
        rect: [f32; 4],
        color: [f32; 4],
        border_color: [f32; 4],
        radius: f32,
        border_width: f32,
    ) {
        if self.quads.len() >= MAX_UI_QUADS {
            return;
        }
        self.quads.push(UiQuad {
            rect,
            uv_rect: [0.0; 4],
            color,
            border_color,
            params: [radius, border_width, 0.0, 0.0],
        });
    }

    fn push_text(
        &mut self,
        text: &str,
        x: f32,
        y: f32,
        max_width: f32,
        font_size: f32,
        color: [f32; 4],
    ) {
        let mut buffer = Buffer::new(&mut self.font_system, Metrics::new(font_size, font_size * 1.25));
        buffer.set_size(&mut self.font_system, Some(max_width), None);
        buffer.set_text(
            &mut self.font_system,
            text,
            &Attrs::new().family(Family::SansSerif),
            Shaping::Advanced,
            None,
        );
        buffer.shape_until_scroll(&mut self.font_system, false);

        for run in buffer.layout_runs() {
            for glyph in run.glyphs.iter() {
                if self.quads.len() >= MAX_UI_QUADS {
                    return;
                }
                let physical = glyph.physical((x, y + run.line_y), 1.0);
                let Some(entry) = self.atlas.get_or_insert(
                    &mut self.font_system,
                    &mut self.swash_cache,
                    physical.cache_key,
                ) else {
                    continue;
                };
                if entry.width == 0 || entry.height == 0 {
                    continue;
                }

                let gx = (physical.x + entry.placement_left) as f32;
                let gy = (physical.y - entry.placement_top) as f32;
                self.quads.push(UiQuad {
                    rect: [gx, gy, entry.width as f32, entry.height as f32],
                    uv_rect: entry.uv_rect,
                    color,
                    border_color: [0.0; 4],
                    params: [0.0, 0.0, 1.0, 0.0],
                });
            }
        }
    }
}
