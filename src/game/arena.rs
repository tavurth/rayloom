//! A clear opening shot down the middle, with banks of glass and metal to either side.
use super::physics::{Ball, Finish::*};
use glam::Vec3;

// Half width, ceiling and half length. The floor is at y = 0.
pub(super) const BOUNDS: Vec3 = Vec3::new(8., 7., 9.);
pub(super) const GOAL: f32 = 2.15;
pub(super) const BAR: f32 = 2.8;
pub(super) const REACH: f32 = 2.15;
pub(super) const MIN: usize = 3;
pub(super) const MAX: usize = 256;
pub(super) const DEFAULT: usize = 96;

pub(super) const COURT: usize = 0;
pub(super) const MIRRORS: usize = 1;
pub(super) const GALLERY: usize = 2;
pub(super) const DOME: usize = 3;

#[derive(Clone, Copy)]
pub(super) struct Room {
    pub centre: Vec3,
    pub half: Vec3,
}

pub(super) const MIRROR_DOOR: f32 = BOUNDS.z;
pub(super) const MIRROR_BACK: f32 = 3. * BOUNDS.z;
pub(super) const GALLERY_DOOR: f32 = BOUNDS.x;
pub(super) const GALLERY_BACK: f32 = BOUNDS.x + 2. * BOUNDS.z;
pub(super) const DOME_DOOR: f32 = -BOUNDS.x;
pub(super) const DOME_BACK: f32 = -GALLERY_BACK;

// The enclosing hall, seen only through the left room's x-ray walls and
// ceiling: four times the rooms' bounding box, centred on it. Its walls are
// mirrors; the rooms sit inside it as solid dark boxes.
pub(super) const HUGE: usize = 4;
pub(super) const HUGE_CENTRE: Vec3 = Vec3::new(
    (GALLERY_BACK + DOME_BACK) * 0.5,
    BOUNDS.y * 0.5,
    (MIRROR_BACK - BOUNDS.z) * 0.5,
);
pub(super) const HUGE_HALF: Vec3 = Vec3::new(
    (GALLERY_BACK - DOME_BACK) * 2.0,
    BOUNDS.y * 2.0,
    (MIRROR_BACK + BOUNDS.z) * 2.0,
);

// The court and rear room retain their original coordinates. The side rooms
// are the same 18 m long, rotated a quarter turn around the court.
pub(super) const ROOMS: [Room; 4] = [
    Room { centre: Vec3::new(0., BOUNDS.y * 0.5, 0.), half: Vec3::new(BOUNDS.x, BOUNDS.y * 0.5, BOUNDS.z) },
    Room {
        centre: Vec3::new(0., BOUNDS.y * 0.5, 2. * BOUNDS.z),
        half: Vec3::new(BOUNDS.x, BOUNDS.y * 0.5, BOUNDS.z),
    },
    Room {
        centre: Vec3::new((GALLERY_DOOR + GALLERY_BACK) * 0.5, BOUNDS.y * 0.5, 0.),
        half: Vec3::new((GALLERY_BACK - GALLERY_DOOR) * 0.5, BOUNDS.y * 0.5, BOUNDS.z),
    },
    Room {
        centre: Vec3::new((DOME_DOOR + DOME_BACK) * 0.5, BOUNDS.y * 0.5, 0.),
        half: Vec3::new((DOME_DOOR - DOME_BACK) * 0.5, BOUNDS.y * 0.5, BOUNDS.z),
    },
];
pub(super) const WORLD_MIN: Vec3 = Vec3::new(DOME_BACK, 0., -BOUNDS.z);
pub(super) const WORLD_MAX: Vec3 = Vec3::new(GALLERY_BACK, BOUNDS.y, MIRROR_BACK);

pub(super) fn room_index(p: Vec3) -> usize {
    if p.z > MIRROR_DOOR && p.z <= MIRROR_BACK && p.x.abs() <= BOUNDS.x {
        MIRRORS
    } else if p.x > GALLERY_DOOR && p.x <= GALLERY_BACK && p.z.abs() <= BOUNDS.z {
        GALLERY
    } else if p.x < DOME_DOOR && p.x >= DOME_BACK && p.z.abs() <= BOUNDS.z {
        DOME
    } else {
        COURT
    }
}

#[cfg(test)]
pub(super) fn inside_room(p: Vec3, radius: f32) -> bool {
    let room = ROOMS[room_index(p)];
    (p - room.centre).abs().cmple(room.half - Vec3::splat(radius)).all()
}

// Face axes are X=0, Y=1 and Z=2; positive is the outward direction.
fn connection(room: usize, axis: usize, positive: bool) -> Option<usize> {
    match (room, axis, positive) {
        (COURT, 2, true) => Some(MIRRORS),
        (COURT, 0, true) => Some(GALLERY),
        (COURT, 0, false) => Some(DOME),
        (MIRRORS, 2, false) => Some(COURT),
        (GALLERY, 0, false) => Some(COURT),
        (DOME, 0, true) => Some(COURT),
        _ => None,
    }
}

// Objects in different rooms can interact only through their shared open
// doorway. Distance and radius checks still happen in the caller.
pub(super) fn can_interact(a: Vec3, b: Vec3) -> bool {
    let first = room_index(a);
    let second = room_index(b);
    if first == second {
        return true;
    }
    let (room, other, axis, positive) = match (first, second) {
        (COURT, MIRRORS) => (COURT, MIRRORS, 2, true),
        (MIRRORS, COURT) => (MIRRORS, COURT, 2, false),
        (COURT, GALLERY) => (COURT, GALLERY, 0, true),
        (GALLERY, COURT) => (GALLERY, COURT, 0, false),
        (COURT, DOME) => (COURT, DOME, 0, false),
        (DOME, COURT) => (DOME, COURT, 0, true),
        _ => return false,
    };
    if connection(room, axis, positive) != Some(other) {
        return false;
    }
    let bounds = ROOMS[room];
    let offset = if axis == 0 { bounds.centre.z } else { bounds.centre.x };
    let fits = |p: Vec3| {
        let along = if axis == 0 { p.z } else { p.x };
        (along - offset).abs() <= GOAL && p.y >= 0. && p.y <= BAR
    };
    fits(a) && fits(b)
}

// Constrain a circle/sphere to the union of the four rooms. The previous
// position selects the side of a doorway, including grazing jamb and lintel
// hits, while open connections permit movement into the adjacent room.
pub(super) fn constrain(mut p: Vec3, old: Vec3, radius: f32) -> Vec3 {
    let mut room = room_index(old);
    let mut previous = old;
    for _ in 0..=ROOMS.len() {
        let bounds = ROOMS[room];
        let mut crossed = None;
        for axis in 0..3 {
            for positive in [false, true] {
                let direction = if positive { 1. } else { -1. };
                let wall = bounds.centre[axis] + direction * bounds.half[axis];
                let outside = (p[axis] - wall) * direction;
                if outside < -radius {
                    continue;
                }
                let Some(next) = connection(room, axis, positive) else {
                    p[axis] = wall - direction * radius;
                    continue;
                };
                let delta = p[axis] - previous[axis];
                let t = if delta.abs() > 1e-8 { (wall - previous[axis]) / delta } else { 0. };
                let q = previous + (p - previous) * t.clamp(0., 1.);
                let along = if axis == 0 { q.z } else { q.x };
                let fits = along.abs() + radius <= GOAL && q.y >= 0. && q.y + radius <= BAR;
                if fits {
                    if outside > 0. {
                        crossed = Some((next, q));
                        break;
                    }
                } else {
                    p[axis] = wall - direction * radius;
                }
            }
            if crossed.is_some() {
                break;
            }
        }
        if let Some((next, q)) = crossed {
            room = next;
            previous = q;
            continue;
        }
        return p;
    }
    p
}

const GOLD_RADIUS: f32 = 0.46;

fn opening() -> [Ball; 24] {
    let chrome = Metal(Vec3::new(0.82, 0.88, 0.98));
    let red = Metal(Vec3::new(0.89, 0.055, 0.09));
    let blue = Metal(Vec3::new(0.055, 0.26, 0.95));
    let jade = Jade(Vec3::new(0.085, 0.72, 0.42));
    let clear = |ior| Glass(Vec3::ONE, ior);
    let ice = Glass(Vec3::new(0.65, 0.92, 1.), 1.33);
    let violet = Glass(Vec3::new(0.54, 0.2, 0.93), 1.67);
    [
        Ball::new(0., 4.85, GOLD_RADIUS, Gold),
        Ball::new(-3.1, -2.4, GOLD_RADIUS, Gold),
        Ball::new(3.5, -4.7, GOLD_RADIUS, Gold),
        Ball::new(-1.85, 3.32, 0.61, jade),
        Ball::new(1.62, 3.65, 0.55, chrome),
        Ball::new(-3.6, 2.18, 0.56, clear(1.33)),
        Ball::new(3.45, 1.72, 0.72, Frosted(Vec3::new(0.56, 0.25, 0.97))),
        Ball::new(1.58, 0.78, 0.38, clear(1.52)),
        Ball::new(-1.35, 0.42, 0.41, Glow(Vec3::new(0.02, 0.59, 1.))),
        Ball::new(-4.6, -1.2, 0.75, chrome),
        Ball::new(4.8, -1.1, 0.58, blue),
        Ball::new(2.36, -2., 0.62, clear(1.76)),
        Ball::new(-1.8, -4.5, 0.48, Frosted(Vec3::new(0.52, 0.94, 1.))),
        Ball::new(-5.5, -4.3, 0.59, violet),
        Ball::new(5.9, -4.8, 0.53, red),
        Ball::new(4.7, -6.9, 0.48, chrome),
        Ball::new(-4.2, -6.7, 0.49, jade),
        Ball::new(-6.5, 2.4, 0.45, ice),
        Ball::new(6.6, 2.1, 0.48, chrome),
        Ball::new(-3.6, 17.5, 0.58, blue),
        Ball::new(3.8, 16.1, 0.68, clear(1.42)),
        Ball::new(-1.84, 13.65, 0.65, Glow(Vec3::new(1., 0.06, 0.38))),
        Ball::new(1.8, 13.19, 0.61, jade),
        Ball::new(0., 18., 0.78, chrome),
    ]
}

// Local room coordinates have `across` on the entrance wall and `along`
// pointing into the room. Side rooms use the same quarter-turn as their contents.
pub(super) fn room_point(room: usize, across: f32, along: f32, y: f32) -> Vec3 {
    let centre = ROOMS[room].centre;
    match room {
        COURT | MIRRORS => Vec3::new(across, y, centre.z + along),
        GALLERY => Vec3::new(centre.x + along, y, -across),
        DOME => Vec3::new(centre.x - along, y, across),
        _ => unreachable!(),
    }
}

// Derive every additional ball from its own slot so sliding up and down
// recreates the same layout without moving any existing balls.
fn extra(placed: &[Ball], eye: Vec3, seed: u32) -> Ball {
    use crate::rng::Rng;
    let mut rng = Rng(seed.wrapping_mul(0x85ebca6b) ^ (placed.len() as u32).wrapping_mul(0x9e3779b9));
    let hue = rng.next() * std::f32::consts::TAU;
    let rgb = Vec3::from_array([0., 2.1, 4.2].map(|phase| 0.08 + 0.86 * (hue + phase).cos().max(0.)));
    let finish = match (rng.next() * 10.) as u32 {
        0 => Glow(rgb),
        1 | 2 => Glass(rgb.lerp(Vec3::ONE, 0.24), 1.25 + rng.next() * 0.48),
        3 | 4 => Frosted(rgb.lerp(Vec3::ONE, 0.19)),
        5 | 6 => Glass(Vec3::ONE, 1.2 + rng.next() * 0.7),
        7 => Jade(Vec3::new(0.05 + 0.15 * rng.next(), 0.7, 0.28 + 0.24 * rng.next())),
        _ => Metal(rgb),
    };
    let radius = 0.24 + 0.39 * rng.next();
    let fits = |b: &Ball| {
        // Leave the opening shot clear even when the court is crowded.
        (room_index(b.p) != COURT || b.p.x.abs() > b.radius + GOLD_RADIUS + 0.04)
            && (b.p - eye).with_y(0.).length() > b.radius + 0.48
            && placed.iter().all(|a| a.radius == 0. || a.p.distance(b.p) > a.radius + b.radius + 0.04)
    };
    for _ in 0..96 {
        let room = placed.len() % ROOMS.len();
        let across_half = if room == COURT || room == MIRRORS { BOUNDS.x } else { BOUNDS.z };
        let across = (2. * rng.next() - 1.) * (across_half - radius - 0.08);
        let along = (2. * rng.next() - 1.) * (BOUNDS.z - radius - 0.08);
        let mut b = Ball::new(0., 0., radius, finish);
        b.p = room_point(room, across, along, radius);
        if fits(&b) {
            return b;
        }
    }
    // A crowded floor still has room above it. Drop a small ball into play.
    for room in 0..ROOMS.len() {
        for y in 1..=6 {
            for along in -8..=8 {
                for across in -7..=7 {
                    let mut b = Ball::new(0., 0., 0.24, finish);
                    b.p = room_point(room, across as f32, along as f32, y as f32);
                    if fits(&b) {
                        return b;
                    }
                }
            }
        }
    }
    unreachable!("more free drop positions than balls")
}

pub(super) fn resize(balls: &mut Vec<Ball>, count: usize, eye: Vec3, seed: u32) {
    let count = count.clamp(MIN, MAX);
    balls.truncate(count);
    let initial = opening();
    while balls.len() < count {
        let b = if seed == 0 && balls.len() < initial.len() {
            let original = initial[balls.len()];
            if (eye - original.p).with_y(0.).length() > original.radius + 0.4
                && balls.iter().all(|b| b.p.distance(original.p) > b.radius + original.radius)
            {
                original
            } else {
                extra(balls, eye, seed)
            }
        } else {
            extra(balls, eye, seed)
        };
        balls.push(b);
    }
}

pub(super) fn balls(count: usize, seed: u32) -> Vec<Ball> {
    let mut balls = opening()[..MIN].to_vec();
    resize(&mut balls, count, super::Player::default().eye, seed);
    balls
}
