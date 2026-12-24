//! Single-threaded WebAssembly adapter. JS copies a frame before calling Rust again.
#[path = "../src/game/mod.rs"]
mod game;
#[path = "../src/rng.rs"]
mod rng;

use game::{frame, Game};
use std::cell::RefCell;

#[derive(Clone, Copy, PartialEq)]
enum KeyCode {
    KeyW,
    KeyA,
    KeyS,
    KeyD,
    ArrowUp,
    ArrowLeft,
    ArrowDown,
    ArrowRight,
    ShiftLeft,
    Space,
    KeyM,
    KeyN,
    KeyR,
    KeyJ,
    KeyB,
    KeyT,
    KeyV,
    KeyC,
    KeyX,
}
use KeyCode::*;
const KEYS: &[KeyCode] = &[
    KeyW, KeyA, KeyS, KeyD, ArrowUp, ArrowLeft, ArrowDown, ArrowRight, ShiftLeft, Space, KeyM, KeyN, KeyR, KeyJ, KeyB, KeyT, KeyV, KeyC, KeyX,
];

thread_local! {
    static GAME: RefCell<Game> = RefCell::new(Game::default());
    static FRAME: RefCell<frame::Uniforms> = RefCell::new(frame::EMPTY);
    static SUPPORT: std::cell::Cell<game::clouds::Support> = const { std::cell::Cell::new(game::clouds::FULL[0]) };
    static DOME_SUPPORT: std::cell::Cell<game::clouds::Support> = const { std::cell::Cell::new(game::clouds::FULL[1]) };
    static CLOUD: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static DOME: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static TILE: Vec<u8> = game::glaze::tile();
    static SHADER: String = format!("{}\n{}", include_str!("../src/gpu/screen.wgsl"), frame::shader());
}

// JS copies the sparse file in and uploads the decoded volume once.
#[unsafe(no_mangle)]
pub fn cloud_input(len: usize) -> *mut u8 {
    CLOUD.with_borrow_mut(|data| {
        data.resize(len, 0);
        data.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub fn cloud_decode() -> *const u8 {
    CLOUD.with_borrow_mut(|data| {
        let Some((volume, support)) = game::clouds::unpack(data) else { return std::ptr::null() };
        SUPPORT.set(support);
        *data = volume;
        data.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub fn cloud_release() {
    CLOUD.with_borrow_mut(|data| *data = Vec::new());
}

#[unsafe(no_mangle)]
pub fn dome_input(len: usize) -> *mut u8 {
    DOME.with_borrow_mut(|data| {
        data.resize(len, 0);
        data.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub fn dome_decode() -> *const u8 {
    DOME.with_borrow_mut(|data| {
        let Some((volume, support)) = game::clouds::unpack(data) else { return std::ptr::null() };
        DOME_SUPPORT.set(support);
        *data = volume;
        data.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub fn dome_release() {
    DOME.with_borrow_mut(|data| *data = Vec::new());
}

#[unsafe(no_mangle)]
pub fn field_ptr() -> *mut u8 {
    game::gallery::upload_ptr()
}
#[unsafe(no_mangle)]
pub fn field_size() -> usize {
    game::gallery::SIZE
}

/// The shared cloud atlas side (both layers), for the page's texture sizes.
#[unsafe(no_mangle)]
pub fn cloud_side() -> u32 {
    game::clouds::CLOUD_SIDE as u32
}

#[unsafe(no_mangle)]
pub fn tile_ptr() -> *const u8 {
    TILE.with(|tile| tile.as_ptr())
}
#[unsafe(no_mangle)]
pub fn tile_size() -> u32 {
    game::glaze::SIDE
}
#[unsafe(no_mangle)]
pub fn tile_levels() -> u32 {
    game::glaze::LEVELS
}
#[unsafe(no_mangle)]
pub fn subject() -> usize {
    GAME.with_borrow(|g| g.subject)
}
#[unsafe(no_mangle)]
pub fn field_count() -> usize {
    game::gallery::MODELS
}
#[unsafe(no_mangle)]
pub fn textured() -> bool {
    GAME.with_borrow(|g| g.textured)
}

#[unsafe(no_mangle)]
pub fn shader() -> *const u8 {
    SHADER.with(|s| s.as_ptr())
}
#[unsafe(no_mangle)]
pub fn shader_len() -> usize {
    SHADER.with(|s| s.len())
}
#[unsafe(no_mangle)]
pub fn frame_len() -> usize {
    std::mem::size_of::<frame::Uniforms>()
}

#[unsafe(no_mangle)]
pub fn draw(dt: f32, width: u32, height: u32) -> *const frame::Uniforms {
    GAME.with_borrow_mut(|g| {
        g.advance(dt);
        FRAME.with(|buf| {
            let support = [SUPPORT.get(), DOME_SUPPORT.get()];
            *buf.borrow_mut() = g.uniforms(width.max(1), height.max(1), &support);
            buf.as_ptr()
        })
    })
}

#[unsafe(no_mangle)]
pub fn set_balls(count: usize) {
    GAME.with_borrow_mut(|g| g.set_balls(count));
}

#[unsafe(no_mangle)]
pub fn set_bounces(count: u32) {
    GAME.with_borrow_mut(|g| g.set_bounces(count));
}

#[unsafe(no_mangle)]
pub fn key(index: usize, down: bool) {
    if let Some(&key) = KEYS.get(index) {
        GAME.with_borrow_mut(|g| g.key(key, down));
    }
}

#[unsafe(no_mangle)]
pub fn release() {
    GAME.with_borrow_mut(Game::release);
}
#[unsafe(no_mangle)]
pub fn secondary_limit() -> u32 {
    GAME.with_borrow(|g| g.secondary_limit)
}
#[unsafe(no_mangle)]
pub fn score() -> usize {
    GAME.with_borrow(Game::score)
}

/// The room containing the eye (arena.rs: court 0, mirrors 1, gallery 2,
/// dome 3, huge hall 4), so the page can stream room content on entry.
#[unsafe(no_mangle)]
pub fn room() -> u32 {
    GAME.with_borrow(|g| g.room() as u32)
}
#[unsafe(no_mangle)]
pub fn look(dx: f64, dy: f64) {
    GAME.with_borrow_mut(|g| {
        if !g.panel.open {
            g.look((dx, dy))
        }
    });
}
#[unsafe(no_mangle)]
pub fn panel(open: bool) {
    GAME.with_borrow_mut(|g| {
        g.release();
        g.panel.open = open;
    });
}
#[unsafe(no_mangle)]
pub fn pointer(x: f32, y: f32, button: i32) -> bool {
    GAME.with_borrow_mut(|g| {
        if g.panel.open {
            g.cursor(x, y, 768);
            if button >= 0 {
                g.click(button != 0);
            }
        }
        g.panel.open
    })
}
