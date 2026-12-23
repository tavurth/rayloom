//! Identical camera, material data and WGSL for desktop and web.
use super::{
    arena::{self, MAX, MIN, WORLD_MAX, WORLD_MIN},
    clouds::{self, CLOUDS},
    gallery, lights, Finish, Game, BAR, BOUNDS, GOAL,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::shared::segments;
use glam::Vec3;
#[cfg(target_arch = "wasm32")]
#[path = "../shared/segments.rs"]
mod segments;
const _: () = assert!(MAX % 128 == 0);

const LIGHT_OFFSET: usize = 6 + 2 * MAX;
const STATUE_OFFSET: usize = LIGHT_OFFSET + 2 * lights::COUNT;
const CLOUD_OFFSET: usize = STATUE_OFFSET + 3 * gallery::STATUES.len();
const SUPPORT: usize = CLOUD_OFFSET + 3 * CLOUDS.len();
const BANDS: usize = SUPPORT + 10;
const GRIDS: usize = BANDS + gallery::MODELS * 4;
const MASKS: usize = GRIDS + 2 * (MAX / 128);
const FLOOR: usize = MASKS + segments::ROWS * (MAX / 128);
// Unit strips over the complete cross-shaped world.
const FLOOR_X: usize = (WORLD_MAX.x - WORLD_MIN.x) as usize;
const FLOOR_Z: usize = (WORLD_MAX.z - WORLD_MIN.z) as usize;
const SHADOWS: usize = FLOOR + (FLOOR_X + FLOOR_Z) * (MAX / 128);
const VIEWPORT: usize = SHADOWS + lights::COUNT * lights::ROWS * (MAX / 128);
const _: () = assert!(size_of::<Uniforms>() <= 65536);
pub(crate) type Uniforms = [[f32; 4]; VIEWPORT + 1];

pub(crate) const EMPTY: Uniforms = [[0.; 4]; VIEWPORT + 1];

impl Game {
    pub(crate) fn uniforms(&self, width: u32, height: u32, support: &super::clouds::Supports) -> Uniforms {
        let mut data = EMPTY;
        let size = width.min(height) as f32;
        data[VIEWPORT] = [
            width as f32,
            height as f32,
            arena::room_index(self.player.eye) as f32,
            self.secondary_limit.min(self.bounces) as f32,
        ];
        data[0] = self.player.eye.extend(size).to_array();
        let target = self.target();
        data[1] = self.player.forward().extend(target.map_or(-1., |i| i as f32)).to_array();
        // bounds.xyz is unread by the shader; bounds.x carries the x-ray flag.
        data[2] = [self.xray as u8 as f32, BOUNDS.y, BOUNDS.z, GOAL];
        data[3] = [BAR, self.score() as f32, self.balls.len() as f32, self.panel.open as u8 as f32];
        data[4] = [self.panel.cursor.x, self.panel.cursor.y, MIN as f32, MAX as f32];
        let highest = self.balls.iter().filter(|b| b.radius > 0.).map(|b| b.p.y + b.radius).fold(0f32, f32::max);
        data[5] = [self.mirrors as u8 as f32, highest, self.bounces as f32, super::MAX_BOUNCES as f32];
        for (i, b) in self.balls.iter().enumerate() {
            data[6 + 2 * i] = b.p.extend(b.radius).to_array();
            data[7 + 2 * i] = match b.finish {
                Finish::Jade(rgb) => rgb.extend(3.),
                Finish::Gold => Vec3::new(1., 0.44, 0.035).extend(-1.),
                Finish::Frosted(rgb) => rgb.extend(2.5),
                Finish::Glow(rgb) => rgb.extend(-2.),
                Finish::Metal(rgb) => rgb.extend(0.),
                Finish::Glass(rgb, ior) => rgb.extend(ior),
            }
            .to_array();
        }
        for (i, (p, radius, rgb)) in lights::sample(self.seed, self.ticks).into_iter().enumerate() {
            let stride = lights::ROWS * (MAX / 128);
            let start = SHADOWS + i * stride;
            lights::blockers(&mut data[start..start + stride], p, radius, &self.balls);
            data[LIGHT_OFFSET + 2 * i] = p.extend(radius).to_array();
            data[LIGHT_OFFSET + 2 * i + 1] = rgb.extend(0.).to_array();
        }
        let models = gallery::bounds();
        for (dst, model) in data[BANDS..GRIDS].chunks_exact_mut(4).zip(&models) {
            dst.copy_from_slice(&model.bands);
        }
        for (i, s) in self.statues().iter().enumerate() {
            data[STATUE_OFFSET + 3 * i] = s.centre.extend(s.size).to_array();
            let material = match s.finish {
                gallery::Finish::Glass(ior) => ior,
                gallery::Finish::Painted if self.textured => -1.,
                _ => 0.,
            };
            let scale = 1. / gallery::MODELS as f32;
            data[STATUE_OFFSET + 3 * i + 1] = [s.model as f32 * scale, scale, s.model as f32, 0.];
            data[STATUE_OFFSET + 3 * i + 2] = [s.yaw.cos(), s.yaw.sin(), material, models[s.model].radius * s.size];
        }
        for (i, cloud) in CLOUDS.iter().enumerate() {
            let bounds = &support[cloud.layer as usize];
            let occupied = (0..4).any(|j| bounds[0][j] <= bounds[1][j]);
            let size = if self.clouds && occupied { cloud.size } else { 0. };
            data[CLOUD_OFFSET + 3 * i] = cloud.centre.extend(size).to_array();
            data[CLOUD_OFFSET + 3 * i + 1] = [cloud.yaw.cos(), cloud.yaw.sin(), cloud.dusk, cloud.layer];
            data[CLOUD_OFFSET + 3 * i + 2] = cloud.gain.extend(0.).to_array();
        }
        for (dst, src) in data[SUPPORT..BANDS].chunks_exact_mut(5).zip(support) {
            dst.copy_from_slice(src);
        }
        // Each 128-bit group gets its own fitted coordinate system. Keep
        // the original IDs so floor, light and ray masks remain compatible.
        for (group, balls) in self.balls.chunks(128).enumerate() {
            let bounds = balls
                .iter()
                .enumerate()
                .filter_map(|(id, b)| (b.radius > 0.).then_some((id, b.p, Vec3::splat(b.radius))));
            let grid = segments::Segments::<4>::fit(bounds);
            data[GRIDS + group * 2] = grid.centre.extend(0.).to_array();
            data[GRIDS + group * 2 + 1] = grid.half.extend(0.).to_array();
            for (j, row) in grid.axes.iter().flat_map(|a| a.rows()).enumerate() {
                data[MASKS + j * (MAX / 128) + group] = row.map(f32::from_bits);
            }
        }
        self.floor_masks(&mut data[FLOOR..SHADOWS], target);
        data
    }

    // Match both contact terms in floor_light. Beyond 5 sqrt(radius * height)
    // from each centre, the broader term is at most 0.45 exp(-0.78 * 25)
    // for height >= radius. Subtracting either term from 1 rounds to 1 in
    // f32. Pad the bounds for rounding and retain ID order in the shader.
    fn floor_masks(&self, rows: &mut [[f32; 4]], target: Option<usize>) {
        for (id, ball) in self.balls.iter().enumerate() {
            let r = ball.radius;
            if r <= 0. {
                continue;
            }
            let y = ball.p.y;
            let reach = 5. * (r * y.max(r)).sqrt() + 0.001;
            // Glow and the targeting ring have independent falloffs.
            let global = matches!(ball.finish, Finish::Glow(_)) || Some(id) == target || y < r;
            for (base, count, centre, shift) in
                [
                    (0, FLOOR_X, ball.p.x - WORLD_MIN.x, 0.44 * y),
                    (FLOOR_X, FLOOR_Z, ball.p.z - WORLD_MIN.z, -0.23 * y),
                ]
            {
                let lo = if global { 0 } else { ((centre + shift.min(0.) - reach) as usize).min(count - 1) };
                let hi = if global { count - 1 } else { ((centre + shift.max(0.) + reach) as usize).min(count - 1) };
                for bin in lo..=hi {
                    let word = &mut rows[(base + bin) * (MAX / 128) + id / 128][id / 32 % 4];
                    *word = f32::from_bits(word.to_bits() | 1 << (id % 32));
                }
            }
        }
    }
}

#[test]
fn floor_masks_cover_offset_shadows_and_keep_global_effects() {
    let mut game = Game::with_balls(MAX);
    for id in [0, 31, 32, 127, 128, 255] {
        let ball = &mut game.balls[id];
        ball.p = Vec3::new(0., 4., 18.);
        ball.radius = 0.25;
        ball.finish = Finish::Gold;
    }
    game.balls[31].finish = Finish::Glow(Vec3::ONE);
    game.balls[32].radius = 0.;
    let mut rows = [[0.; 4]; SHADOWS - FLOOR];
    game.floor_masks(&mut rows, Some(128));
    let present = |id: usize, x: usize, z: usize| {
        [x, FLOOR_X + z].into_iter().all(|bin| {
            let row = bin * (MAX / 128) + id / 128;
            rows[row][id / 32 % 4].to_bits() & (1 << (id % 32)) != 0
        })
    };
    let x = (0. - WORLD_MIN.x) as usize;
    let z = (18. - WORLD_MIN.z) as usize;
    for id in [0, 127, 255] {
        assert!(present(id, x, z));
        assert!(present(id, x + 6, z - 1)); // shifted in +x
        assert!(present(id, x + 1, z - 6)); // shifted in -z
        assert!(!present(id, 0, 0));
    }
    assert!(!present(32, x, z));
    for id in [31, 128] {
        assert!(present(id, 0, 0) && present(id, FLOOR_X - 1, FLOOR_Z - 1));
    }
}

#[test]
fn moving_balls_survive_packed_masks() {
    let mut game = Game::with_balls(MAX);
    game.kick();
    for _ in 0..12 {
        game.advance(0.1);
        let data = game.uniforms(960, 540, &super::clouds::FULL);
        for (id, ball) in game.balls.iter().enumerate() {
            for axis in 0..3 {
                let scale = 0.5 * segments::BINS as f32;
                let centre = data[GRIDS + 2 * (id / 128)][axis];
                let half = data[GRIDS + 2 * (id / 128) + 1][axis];
                let bin = |x: f32| ((scale + (x - centre) * (scale / half)) as usize).min(segments::BINS - 1);
                let base = axis * 2 * segments::BINS;
                let present = |j: usize| {
                    let row = MASKS + (base + j) * (MAX / 128) + id / 128;
                    data[row][id / 32 % 4].to_bits() & (1 << (id % 32)) != 0
                };
                let lo = bin(ball.p[axis] - ball.radius);
                let hi = bin(ball.p[axis] + ball.radius);
                assert_eq!(present(lo), ball.radius > 0.);
                assert_eq!(present(2 * segments::BINS - 1 - hi), ball.radius > 0.);
            }
        }
    }
}

fn wgsl_vec3(v: Vec3) -> String {
    format!("vec3f({:?},{:?},{:?})", v.x, v.y, v.z)
}

fn geometry_constants() -> String {
    let mut source = String::new();
    for (name, index) in [
        ("COURT", arena::COURT),
        ("MIRROR", arena::MIRRORS),
        ("GALLERY", arena::GALLERY),
        ("DOME", arena::DOME),
    ] {
        let room = arena::ROOMS[index];
        source.push_str(&format!(
            "const {name}_ROOM: u32 = {index}u;\nconst {name}_CENTRE: vec3f = {};\nconst {name}_HALF: vec3f = {};\n",
            wgsl_vec3(room.centre),
            wgsl_vec3(room.half)
        ));
    }
    source.push_str(&format!(
        "const HUGE_ROOM: u32 = {}u;\nconst HUGE_CENTRE: vec3f = {};\nconst HUGE_HALF: vec3f = {};\n",
        arena::HUGE,
        wgsl_vec3(arena::HUGE_CENTRE),
        wgsl_vec3(arena::HUGE_HALF)
    ));
    source.push_str(&format!(
        "const NO_ROOM: u32 = 255u;\nconst DOOR_HALF_WIDTH: f32 = {GOAL:?};\nconst DOOR_HEIGHT: f32 = {BAR:?};\nconst MIRROR_DOOR: f32 = {:?};\nconst MIRROR_BACK: f32 = {:?};\nconst GALLERY_DOOR: f32 = {:?};\nconst GALLERY_BACK: f32 = {:?};\nconst DOME_DOOR: f32 = {:?};\nconst DOME_BACK: f32 = {:?};\nconst WORLD_MIN: vec2f = vec2f({:?},{:?});\nconst WORLD_MAX: vec2f = vec2f({:?},{:?});\n",
        arena::MIRROR_DOOR,
        arena::MIRROR_BACK,
        arena::GALLERY_DOOR,
        arena::GALLERY_BACK,
        arena::DOME_DOOR,
        arena::DOME_BACK,
        WORLD_MIN.x,
        WORLD_MIN.z,
        WORLD_MAX.x,
        WORLD_MAX.z,
    ));
    source
}

pub(crate) fn shader() -> String {
    shader_options(true, true)
}

pub(super) fn shader_options(shadows: bool, bands: bool) -> String {
    let direction = |v: Vec3| {
        let [x, y, z] = v.normalize().to_array();
        format!("vec3f({x:?}, {y:?}, {z:?})")
    };
    let storm = format!(
        "const STORM: u32 = {}u;\nconst STORM_KEY = {};\nconst STORM_RIM = {};\nconst PHASE_G = {:?};\nconst DIRECT_FRACTION = {:?};",
        clouds::STORM, direction(clouds::KEY), direction(clouds::RIM), clouds::ASYMMETRY, clouds::DIRECT_FRACTION,
    );
    format!(
        "const FLOOR_X: u32 = {FLOOR_X}u;\nconst FLOOR_Z: u32 = {FLOOR_Z}u;\nconst BALL_SHADOWS: bool = {shadows};\nconst STATUE_BANDS: bool = {bands};\nconst MAX_BALLS: u32 = {MAX}u;\nconst AXIS_BINS: u32 = {axis_bins}u;\nconst LIGHT_COUNT: u32 = {light_count}u;\nconst SHADOW_BINS: u32 = {shadow_bins}u;\nconst CORE: f32 = {core};\nconst STATUE_COUNT: u32 = {statue_count}u;\nconst CLOUD_COUNT: u32 = {cloud_count}u;\nconst PI: f32 = {pi};\n{storm}\n{geometry}\n{rooms}\n{transport}\n{segments}\n{lights}\n{balls}\n{gallery}\n{clouds}\n{mirrors}\n{panel}",
        axis_bins = segments::BINS,
        light_count = lights::COUNT,
        shadow_bins = lights::BINS,
        core = lights::CORE,
        statue_count = gallery::STATUES.len(),
        cloud_count = CLOUDS.len(),
        pi = std::f32::consts::PI,
        geometry = geometry_constants(),
        rooms = include_str!("rooms.wgsl"),
        transport = format!("{}\n{}", rayloom::TRANSPORT_WGSL, include_str!("court.wgsl")),
        segments = include_str!("../shared/segments.wgsl"),
        lights = include_str!("lights.wgsl"),
        balls = include_str!("balls.wgsl"),
        gallery = include_str!("gallery.wgsl"),
        clouds = include_str!("clouds.wgsl"),
        mirrors = include_str!("mirrors.wgsl"),
        panel = include_str!("panel.wgsl")
    )
}

/// Force the shadow shader to examine every active ball, or none.
/// The full scan also disables primary and floor culling. The unshadowed
/// control keeps those masks and clears only the moving-light masks.
#[cfg(test)]
pub(super) fn shadow_control(frame: &mut Uniforms, game: &Game, all: bool) {
    let mut groups = [[0u32; 4]; MAX / 128];
    if all {
        for (id, b) in game.balls.iter().enumerate() {
            if b.radius > 0. {
                groups[id / 128][id / 32 % 4] |= 1 << (id % 32);
            }
        }
    }
    if all {
        // Reference the entire model cube, independent of scanned bounds.
        for statue in frame[STATUE_OFFSET..CLOUD_OFFSET].chunks_exact_mut(3) {
            statue[2][3] = statue[0][3];
        }
        for bands in frame[BANDS..GRIDS].chunks_exact_mut(4) {
            let half = gallery::SIZE as f32 * 0.5;
            bands.copy_from_slice(&[[-half; 4], [half; 4], [-half; 4], [half; 4]]);
        }
    }
    let start = if all { MASKS } else { SHADOWS };
    for (row, mask) in frame[start..VIEWPORT].iter_mut().zip(groups.iter().cycle()) {
        *row = mask.map(f32::from_bits);
    }
}
