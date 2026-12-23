// Four rooms around the opening court. Rays, balls and the camera share the
// generated room dimensions and the three open portals.
struct Path {
    p: vec3f,
    d: vec3f,
    hit: Hit,
    distance: f32,
    gain: vec3f,
    emission: vec3f,
    // The geometric room of a wall hit, carried from boundary() so shading
    // never re-derives it from the hit point's rounded coordinates.
    room: u32,
}

// Repeated luminous frames give each reflected room a visible boundary.
fn trim(p: vec3f, flip: vec3f, room: u32, face: u32, door: bool, aa: f32) -> vec3f {
    let half = room_half(room);
    let local = room_local(p, room);
    let gallery = room == GALLERY_ROOM;
    let edge = half - abs(local);
    let q = select(edge, vec3f(1e4), flip < vec3f(0.0));
    let border = min(q.x, min(q.y, q.z));
    let pink = vec3f(1.0, 0.045, 0.28);
    let mint = vec3f(0.13, 1.0, 0.57);
    let accent = select(select(AQUA, pink, local.x + 0.48 * local.z > 0.0), select(mint, AMBER, local.x < 0.0), gallery);
    let stripe = abs(border - 0.16);
    var light = accent * (1.95 * line(stripe, 0.026, aa) + 0.19 * exp(-stripe * 9.0));
    if door {
        let axis = face / 2u;
        let along = select(local.x, local.z, axis == 0u);
        let frame_edge = max(abs(along) - DOOR_HALF_WIDTH, p.y - DOOR_HEIGHT);
        light += select(AQUA, mint, room == MIRROR_ROOM) * (2.8 * line(frame_edge, 0.063, aa) + 0.36 * exp(-abs(frame_edge) * 6.0));
    }
    if flip.y < 0.0 {
        let r = length(local.xz);
        light += LAMP * line(r - 3.6, 0.023, aa) * 0.84;
        if p.y > 1.0 {
            light += LAMP * (2.8 * line(abs(local.x) - 4.8, 0.065, aa) * line(local.z, 6.2, aa));
        } else if game.look.w >= 0.0 {
            let ball = game.balls[u32(game.look.w)].centre;
            light += AQUA * line(length(p.xz - ball.xz) - ball.w - 0.1, 0.021, aa);
        }
    }
    return light;
}

// A dim luminous grid on the enclosing hall's mirrored walls, so the
// reflections read as a huge box rather than empty space.
fn huge_frame(p: vec3f, face: u32, aa: f32) -> vec3f {
    let axis = face / 2u;
    let along = select(p.x, p.z, axis == 0u);
    let grid = min(repeat_dist(along,8.0),repeat_dist(p.y,8.0));
    return vec3f(0.10,0.16,0.26)*(1.6*line(grid,0.05,aa)+0.10*exp(-grid*3.0));
}

fn trace_room(origin: vec3f, direction: vec3f, skip: u32, depth: u32) -> Path {
    var o = origin;
    var d = direction;
    var gain = vec3f(1.0);
    var emission = vec3f(0.0);
    var distance = 0.0;
    let miss = Hit(1e5, MAX_BALLS);
    for (var j = 0u; j <= depth; j++) {
        let wall = boundary(o, d);
        if wall.t > 1e4 {
            // The ray escaped through an invisible wall: residual sky only.
            emission += gain * mix(vec3f(0.033, 0.049, 0.082), vec3f(0.14, 0.18, 0.29), 0.5 + 0.5 * d.y);
            return Path(o, d, miss, distance, vec3f(0.0), emission, 0u);
        }
        let p = o + d * wall.t;
        var h = miss;
        if min(o.y, p.y) <= game.mirrors.y {
            // The first reflection can see the sphere it came from.
            h = nearest(o, d, p, select(MAX_BALLS, skip, j == 0u));
        }
        if max(o.x, p.x) > GALLERY_DOOR {
            h = gallery_hit(o, d, h, wall.t);
        }
        let medium = media(o, d, min(h.t, wall.t));
        emission += gain * medium.rgb;
        gain *= medium.w;
        if h.t < wall.t {
            return Path(o + h.t * d, d, h, distance + h.t, gain, emission, room_index(o));
        }
        distance += wall.t;
        let goal = wall.room == COURT_ROOM && wall.face == 4u && p.z < 0.0 && abs(p.x) < DOOR_HALF_WIDTH + 0.1 && p.y < DOOR_HEIGHT + 0.1;
        let mirror = wall.rear || (game.mirrors.x > 0.0 && wall.flip.y > 0.0 && !goal);
        if !mirror { return Path(p, d, miss, distance, gain, emission, wall.room); }
        let aa = clamp(distance * 0.85 / game.eye.w, 0.002, 0.09);
        let light = select(trim(p, wall.flip, wall.room, wall.face, wall.door, aa), huge_frame(p, wall.face, aa), wall.room == HUGE_ROOM);
        emission += gain * (light + vec3f(0.006, 0.011, 0.021));
        gain *= vec3f(0.82, 0.87, 0.91);
        d *= wall.flip;
        o = p + d * 0.0001;
    }
    // Residual sky illumination after the finite specular path budget.
    emission += gain * mix(vec3f(0.033, 0.049, 0.082), vec3f(0.14, 0.18, 0.29), 0.5 + 0.5 * d.y);
    return Path(o, d, miss, distance, vec3f(0.0), emission, 0u);
}
