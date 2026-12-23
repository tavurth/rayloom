// Four axis-aligned rooms around the opening court. The generated constants
// in frame.rs are shared with the Rust collision and instance layout.
struct RoomExit {
    t: f32,
    face: u32,
}

struct Boundary {
    t: f32,
    flip: vec3f,
    rear: bool,
    room: u32,
    face: u32,
    door: bool,
}

fn room_center(room: u32) -> vec3f {
    if room == MIRROR_ROOM { return MIRROR_CENTRE; }
    if room == GALLERY_ROOM { return GALLERY_CENTRE; }
    if room == DOME_ROOM { return DOME_CENTRE; }
    if room == HUGE_ROOM { return HUGE_CENTRE; }
    return COURT_CENTRE;
}

fn room_half(room: u32) -> vec3f {
    if room == MIRROR_ROOM { return MIRROR_HALF; }
    if room == GALLERY_ROOM { return GALLERY_HALF; }
    if room == DOME_ROOM { return DOME_HALF; }
    if room == HUGE_ROOM { return HUGE_HALF; }
    return COURT_HALF;
}

fn room_index(p: vec3f) -> u32 {
    if p.z > MIRROR_DOOR && p.z <= MIRROR_BACK && abs(p.x) <= COURT_HALF.x {
        return MIRROR_ROOM;
    }
    if p.x > GALLERY_DOOR && p.x <= GALLERY_BACK && abs(p.z) <= GALLERY_HALF.z {
        return GALLERY_ROOM;
    }
    if p.x < DOME_DOOR && p.x >= DOME_BACK && abs(p.z) <= DOME_HALF.z {
        return DOME_ROOM;
    }
    // The court is the fallback for the four rooms; make it explicit (with a
    // small epsilon for hit-point round-off) so the hall check below only
    // catches points genuinely outside every room.
    if abs(p.x) <= COURT_HALF.x+1e-4 && p.y >= -1e-4 && p.y <= 2.0*COURT_HALF.y+1e-4 && abs(p.z) <= COURT_HALF.z+1e-4 {
        return COURT_ROOM;
    }
    if abs(p.x-HUGE_CENTRE.x) <= HUGE_HALF.x+1e-4 && p.y >= HUGE_CENTRE.y-HUGE_HALF.y-1e-4 && p.y <= HUGE_CENTRE.y+HUGE_HALF.y+1e-4 && abs(p.z-HUGE_CENTRE.z) <= HUGE_HALF.z+1e-4 {
        return HUGE_ROOM;
    }
    return COURT_ROOM;
}

fn room_local(p: vec3f, room: u32) -> vec3f {
    return p - room_center(room);
}

// Faces are encoded as axis * 2 + positive: X=0/1, Y=2/3, Z=4/5.
fn face_normal(face: u32) -> vec3f {
    let sign = select(-1.0, 1.0, (face & 1u) == 1u);
    let axis = face / 2u;
    if axis == 0u { return vec3f(sign, 0.0, 0.0); }
    if axis == 1u { return vec3f(0.0, sign, 0.0); }
    return vec3f(0.0, 0.0, sign);
}

fn face_flip(face: u32) -> vec3f {
    return vec3f(1.0) - 2.0 * abs(face_normal(face));
}

fn connection(room: u32, face: u32) -> u32 {
    if room == COURT_ROOM {
        if face == 5u { return MIRROR_ROOM; }
        if face == 1u { return GALLERY_ROOM; }
        if face == 0u { return DOME_ROOM; }
    }
    if room == MIRROR_ROOM && face == 4u { return COURT_ROOM; }
    if room == GALLERY_ROOM && face == 0u { return COURT_ROOM; }
    if room == DOME_ROOM && face == 1u { return COURT_ROOM; }
    return NO_ROOM;
}

fn door_open(room: u32, face: u32, p: vec3f) -> bool {
    if connection(room, face) == NO_ROOM { return false; }
    let axis = face / 2u;
    let along = select(p.x, p.z, axis == 0u);
    let centre = room_center(room);
    let offset = select(centre.x, centre.z, axis == 0u);
    return abs(along - offset) < DOOR_HALF_WIDTH && p.y > 0.0 && p.y < DOOR_HEIGHT;
}

fn room_exit(o: vec3f, d: vec3f, room: u32) -> RoomExit {
    let centre = room_center(room);
    let half = room_half(room);
    let lo = centre - half;
    let hi = centre + half;
    var t = vec3f(1e6);
    if abs(d.x) > 1e-7 {
        t.x = select((lo.x - o.x) / d.x, (hi.x - o.x) / d.x, d.x > 0.0);
    }
    if abs(d.y) > 1e-7 {
        t.y = select((lo.y - o.y) / d.y, (hi.y - o.y) / d.y, d.y > 0.0);
    }
    if abs(d.z) > 1e-7 {
        t.z = select((lo.z - o.z) / d.z, (hi.z - o.z) / d.z, d.z > 0.0);
    }
    let plane = min(t.x, min(t.y, t.z));
    var face = 0u;
    if t.x <= plane + 1e-5 { face = u32(d.x > 0.0); }
    if t.y <= plane + 1e-5 { face = 2u + u32(d.y > 0.0); }
    if t.z <= plane + 1e-5 { face = 4u + u32(d.z > 0.0); }
    return RoomExit(max(plane, 0.0), face);
}

// Entry distance into a room's box along the ray, or 1e6 on a miss. Used
// from the enclosing hall, where the rooms are solid boxes seen from outside.
fn room_entry(o: vec3f, d: vec3f, room: u32) -> f32 {
    let c = room_center(room);
    let h = room_half(room);
    let inv = 1.0/select(d,vec3f(1e-12),abs(d)>vec3f(1e-12));
    let a = (c-h-o)*inv;
    let b = (c+h-o)*inv;
    let tmin = max(max(min(a.x,b.x),min(a.y,b.y)),min(a.z,b.z));
    let tmax = min(min(max(a.x,b.x),max(a.y,b.y)),max(a.z,b.z));
    if tmax < max(tmin,0.0) { return 1e6; }
    return max(tmin,0.0);
}

fn point_face(p: vec3f, room: u32) -> u32 {
    let local = room_local(p, room);
    let edge = room_half(room) - abs(local);
    if edge.x <= edge.y && edge.x <= edge.z { return u32(local.x > 0.0); }
    if edge.y <= edge.z { return 2u + u32(local.y > 0.0); }
    return 4u + u32(local.z > 0.0);
}

// Follow open portals until the first solid face. Distances remain measured
// from the original origin, so media and opaque hits share one segment.
fn boundary(origin: vec3f, direction: vec3f) -> Boundary {
    var o = origin;
    var travel = 0.0;
    var room = room_index(o);
    let xray = game.bounds.x > 0.5;
    for (var i = 0u; i < 8u; i++) {
        if room == HUGE_ROOM {
            // Inside the enclosing hall: the rooms ahead are solid boxes seen
            // from outside; otherwise the ray reaches the hall's mirrored wall.
            let exit = room_exit(o, direction, room);
            var best = exit.t;
            var best_room = HUGE_ROOM;
            for (var r = 0u; r < 4u; r++) {
                let t = room_entry(o, direction, r);
                if t < best {
                    best = t;
                    best_room = r;
                }
            }
            if best_room != HUGE_ROOM {
                let hit = o + direction * best;
                let face = point_face(hit, best_room);
                return Boundary(travel + best, face_flip(face), false, best_room, face, false);
            }
            return Boundary(travel + exit.t, face_flip(exit.face), true, room, exit.face, false);
        }
        let exit = room_exit(o, direction, room);
        let p = o + direction * exit.t;
        // X-ray: the left room's walls and ceiling are invisible. The shared
        // door wall opens into the court from both sides; its other walls and
        // its ceiling let the ray continue into the enclosing mirrored hall.
        // The floor stays solid.
        if xray && room == DOME_ROOM && exit.face == 1u {
            let advance = exit.t + 0.0002;
            travel += advance;
            o += direction * advance;
            room = COURT_ROOM;
            continue;
        }
        if xray && room == COURT_ROOM && exit.face == 0u {
            let advance = exit.t + 0.0002;
            travel += advance;
            o += direction * advance;
            room = DOME_ROOM;
            continue;
        }
        if xray && room == DOME_ROOM && exit.face != 2u {
            let advance = exit.t + 0.0002;
            travel += advance;
            o += direction * advance;
            room = HUGE_ROOM;
            continue;
        }
        let next = connection(room, exit.face);
        if next != NO_ROOM && door_open(room, exit.face, p) {
            let advance = exit.t + 0.0002;
            travel += advance;
            o += direction * advance;
            room = next;
            continue;
        }
        let rear = room == MIRROR_ROOM || room == GALLERY_ROOM;
        return Boundary(travel + exit.t, face_flip(exit.face), rear, room, exit.face, next != NO_ROOM);
    }
    return Boundary(1e5, vec3f(1.0), false, room, 0u, false);
}

fn segment_blocked(p: vec3f, end: vec3f) -> bool {
    let delta = end - p;
    let distance = length(delta);
    if distance < 1e-6 { return false; }
    let hit = boundary(p, delta / distance);
    return hit.t < distance - 0.0002;
}
