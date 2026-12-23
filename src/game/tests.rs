use super::*;

#[test]
fn storm_phase_preserves_mean_energy() {
    let n = 4096;
    let mean = (0..n).map(|i| clouds::phase((2. * i as f32 + 1.) / n as f32 - 1.)).sum::<f32>() / n as f32;
    assert!((mean - 1.).abs() < 0.0001);
    assert!(clouds::phase(1.) > clouds::phase(0.));
    assert!(clouds::phase(0.) > clouds::phase(-1.));
}

#[test]
fn arena_shader_is_valid_wgsl() {
    use wgpu::naga::{front::wgsl, valid::{Capabilities, ValidationFlags, Validator}};
    let source = format!("{}\n{}", include_str!("../gpu/screen.wgsl"), frame::shader());
    let module = wgsl::parse_str(&source).unwrap();
    Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&module).unwrap();
}

#[test]
fn players_can_cross_cloud_centres() {
    for cloud in &clouds::CLOUDS {
        let mut game = Game::with_balls(3);
        let room = arena::room_index(cloud.centre);
        let (direction, yaw) = match room {
            arena::COURT | arena::MIRRORS => (Vec3::Z, std::f32::consts::PI),
            arena::GALLERY => (Vec3::X, std::f32::consts::FRAC_PI_2),
            arena::DOME => (Vec3::NEG_X, -std::f32::consts::FRAC_PI_2),
            _ => unreachable!(),
        };
        game.player.eye = cloud.centre - direction * (cloud.size * 0.5 + 0.75);
        game.player.eye.y = 1.58;
        game.player.turn(yaw, 0.);
        game.key(KeyCode::KeyW, true);
        for _ in 0..600 {
            game.step();
            if (game.player.eye - cloud.centre).dot(direction) >= cloud.size * 0.5 {
                break;
            }
        }
        assert!(
            (game.player.eye - cloud.centre).dot(direction) >= cloud.size * 0.5,
            "blocked at {:?} in room {room}",
            cloud.centre
        );
    }
}

#[test]
fn kick_goal_and_reset() {
    let mut game = Game::default();
    game.key(KeyCode::Space, true);
    assert!(game.balls[0].v.y > 0.);
    for _ in 0..120 {
        game.advance(STEP);
    }
    assert_eq!(game.score(), 1);
    game.key(KeyCode::KeyR, true);
    assert_eq!(game.score(), 0);
    game.key(KeyCode::KeyD, true);
    for _ in 0..240 {
        game.advance(STEP);
    }
    assert!((game.player.eye.x - (BOUNDS.x - Player::RADIUS)).abs() < 0.001);
}

#[test]
fn crowded_layouts_leave_the_opening_shot_clear() {
    let mut game = Game::with_balls(arena::MAX);
    for _ in 0..4 {
        game.kick();
        for _ in 0..120 {
            game.advance(STEP);
        }
        assert_eq!(game.score(), 1);
        game.key(KeyCode::KeyN, true);
    }
}

#[test]
fn balls_bounce_off_rails_and_transfer_momentum() {
    let mut g = Game::default();
    let r = g.balls[0].radius;
    g.balls[0].p = Vec3::new(4., r, r - BOUNDS.z);
    g.balls[0].v = Vec3::NEG_Z;
    g.step();
    assert!(g.balls[0].v.z > 0.);
    assert_eq!(g.score(), 0);
    let mut a = Ball::new(0., 0., 0.07, Finish::Gold);
    let mut b = Ball::new(0.13, 0., 0.07, Finish::Gold);
    a.v = Vec3::X;
    a.collide(&mut b);
    assert!(b.v.x > 0.8);
    assert!((a.v.x + b.v.x - 1.).abs() < 0.001);
}

#[test]
fn movement_follows_yaw_and_input_releases() {
    let mut game = Game::default();
    game.look((std::f64::consts::FRAC_PI_2 / 0.0025, -1e5));
    assert!(game.player.forward().y < 1.);
    assert_eq!(game.target(), None);
    game.key(KeyCode::KeyW, true);
    game.advance(0.1);
    assert!(game.player.eye.x > 0.1);
    let pos = game.player.eye;
    game.release();
    game.advance(0.1);
    assert_eq!(game.player.eye, pos);
}

#[test]
fn kick_keeps_the_rest_of_the_court_in_bounds() {
    let mut game = Game::default();
    game.kick();
    for _ in 0..600 {
        game.step();
        for b in game.balls.iter().filter(|b| b.radius > 0.) {
            assert!(
                b.p.y >= b.radius && inside_room(b),
                "ball at {:?}, room {}, radius {}",
                b.p,
                arena::room_index(b.p),
                b.radius
            );
        }
    }
}

#[test]
fn slider_respects_scale_targets_and_drag_release() {
    let mut g = Game::default();
    g.panel.open = true;
    g.cursor(416., 1268., 1536);
    g.click(true);
    assert_eq!(g.balls.len(), arena::MIN);
    assert!(g.balls.iter().all(|b| matches!(b.finish, Finish::Gold)));
    g.cursor(1490., 1330., 1536);
    assert_eq!(g.balls.len(), arena::MAX);
    g.click(false);
    g.cursor(416., 1268., 1536);
    assert_eq!(g.balls.len(), arena::MAX);
    let original = g.balls[4].p;
    g.key(KeyCode::KeyN, true);
    assert_ne!(g.balls[4].p, original);
    for (i, b) in g.balls.iter().enumerate() {
        assert!(inside_room(b));
        for other in &g.balls[..i] {
            assert!(other.p.distance(b.p) >= other.radius + b.radius);
        }
    }
    let shuffled = g.balls[4].p;
    g.key(KeyCode::KeyR, true);
    assert_eq!(g.balls[4].p, shuffled);
    assert_eq!(g.balls.len(), arena::MAX);
}

fn inside_room(b: &Ball) -> bool {
    arena::inside_room(b.p, b.radius)
}

#[test]
fn mirror_room_door_passes_players_and_balls_but_the_wall_stops_both() {
    for (x, pass) in [(0., true), (GOAL + 0.2, false)] {
        let mut game = Game::default();
        game.player.eye.x = x;
        game.key(KeyCode::KeyS, true);
        for _ in 0..120 {
            game.step();
        }
        assert_eq!(game.player.eye.z > BOUNDS.z, pass);
        let mut b = Ball::new(x, BOUNDS.z - 0.5, 0.42, Finish::Gold);
        b.v = Vec3::Z * 8.;
        for _ in 0..30 {
            let old = b.p;
            b.integrate(STEP);
            b.contain(STEP, old, &gallery::STATUES);
        }
        assert_eq!(b.p.z > BOUNDS.z, pass);
        assert_eq!(b.v.z > 0., pass);
    }
}

#[test]
fn side_portals_are_open_and_the_old_rear_gallery_door_is_sealed() {
    let radius = Player::RADIUS;
    let eye = |x, z| Vec3::new(x, 1.58, z);
    let right = arena::constrain(eye(8.2, 0.), eye(7.5, 0.), radius);
    assert_eq!(arena::room_index(right), arena::GALLERY);
    let left = arena::constrain(eye(-8.2, 0.), eye(-7.5, 0.), radius);
    assert_eq!(arena::room_index(left), arena::DOME);
    let solid = arena::constrain(eye(8.2, 4.), eye(7.5, 4.), radius);
    assert!((solid.x - (BOUNDS.x - radius)).abs() < 0.0001);
    let lintel = arena::constrain(Vec3::new(8.2, 3., 0.), Vec3::new(7.5, 3., 0.), radius);
    assert!((lintel.x - (BOUNDS.x - radius)).abs() < 0.0001);
    let sealed = arena::constrain(Vec3::new(0., 1.58, 27.2), Vec3::new(0., 1.58, 26.5), radius);
    assert!((sealed.z - (arena::MIRROR_BACK - radius)).abs() < 0.0001);
    assert_eq!(arena::room_index(sealed), arena::MIRRORS);
    assert!(!arena::can_interact(eye(7.5, 4.), eye(8.5, 4.)));
    assert!(arena::can_interact(eye(7.5, 0.), eye(8.5, 0.)));
    assert!(!arena::can_interact(eye(17., 0.), eye(-17., 0.)));
    assert!(gallery::STATUES.iter().all(|statue| arena::room_index(statue.centre) == arena::GALLERY));
    assert_eq!(clouds::CLOUDS.len(), 2, "bunny clouds live only in the court");
    assert_eq!(arena::room_index(clouds::CLOUDS[0].centre), arena::COURT);
    assert_eq!(clouds::CLOUDS[0].layer, 0.);
    assert_eq!(arena::room_index(clouds::CLOUDS[1].centre), arena::DOME);
    assert_eq!(clouds::CLOUDS[1].layer, 1.);
}

#[test]
fn empty_and_corner_fields_have_conservative_bounds() {
    let n = gallery::SIZE;
    let mut field = vec![255; gallery::BYTES];
    let empty = gallery::Bounds::scan(&field);
    assert!(empty.radius < 0.02);
    for i in [0, n - 1, gallery::BYTES - 1] {
        field[i] = 129;
    }
    let bounds = gallery::Bounds::scan(&field);
    assert!(bounds.radius > 3f32.sqrt() * 0.5);
    assert!(bounds.bands[0][0] < -64. && bounds.bands[1][0] > 64.);
    assert!(bounds.bands[3][3] > 64.);
    assert!(bounds.bands[0][1] > 64. && bounds.bands[0][2] > 64.);
}

#[test]
fn statue_bound_includes_the_trilinear_surface() {
    gallery::FIELD.with_borrow(|bytes| {
        let n = gallery::SIZE;
        for (field, model) in bytes.chunks_exact(gallery::BYTES).zip(gallery::bounds()) {
            let bands = model.bands;
            for (i, &d) in field.iter().enumerate() {
                // The 0.00065 threshold is below R8 code 129. Pad the
                // bands by one code and include the full filter footprint.
                if d <= 129 {
                    let band = (i / n % n) * 4 / n;
                    let x = (i % n) as f32 - (n / 2) as f32;
                    let z = (i / n / n) as f32 - (n / 2) as f32;
                    assert!(bands[0][band] <= x - 1. && bands[1][band] >= x + 2.);
                    assert!(bands[2][band] <= z - 1. && bands[3][band] >= z + 2.);
                }
                if d <= 128 {
                    let v = Vec3::new((i % n) as f32, (i / n % n) as f32, (i / n / n) as f32);
                    let r = (v - Vec3::splat((n - 1) as f32 * 0.5)).length();
                    assert!(r + 3f32.sqrt() < model.radius * n as f32);
                }
            }
        }
    });
}

#[test]
fn gallery_door_and_statues_block_players_and_balls() {
    let mut game = Game::with_balls(3);
    game.player.eye.x = gallery::DOOR - 1.;
    game.player.eye.z = 0.;
    game.key(KeyCode::KeyD, true);
    for _ in 0..60 {
        game.step();
    }
    assert!(game.player.eye.x > gallery::DOOR);
    for (z, passes) in [(0., true), (GOAL + 0.5, false)] {
        let mut ball = Ball::new(gallery::DOOR - 0.55, z, 0.42, Finish::Gold);
        ball.v = Vec3::X * 8.;
        for _ in 0..24 {
            let old = ball.p;
            ball.integrate(STEP);
            ball.contain(STEP, old, &gallery::STATUES);
        }
        assert_eq!(ball.p.x > gallery::DOOR, passes, "z {z}, ball {:?}, velocity {:?}", ball.p, ball.v);
        assert_eq!(ball.v.x > 0., passes, "z {z}, ball {:?}, velocity {:?}", ball.p, ball.v);
    }
    let mut ball = Ball::new(gallery::DOOR + 4., 0., 0.42, Finish::Gold);
    ball.v = Vec3::X * 16.;
    for _ in 0..60 {
        let old = ball.p;
        ball.integrate(STEP);
        ball.contain(STEP, old, &gallery::STATUES);
    }
    assert!(ball.v.x < 0., "ball should rebound off the centre statue");
    for _ in 0..210 {
        game.step();
    }
    assert!(game.player.eye.x < gallery::DOOR + 10.);
    game.key(KeyCode::KeyJ, true);
    assert_eq!(game.player.eye, Player::default().eye);
    game.key(KeyCode::KeyJ, true);
    assert!(game.player.eye.x > gallery::DOOR);
}

#[test]
fn changing_the_centrepiece_changes_its_collision_surface() {
    let mut game = Game::default();
    let mut profiles = Vec::new();
    for model in 0..gallery::MODELS {
        let statues = game.statues();
        let centre = statues[3];
        assert_eq!(centre.model, model);
        // Probe the first contact from the entrance at several heights.
        let profile: Vec<_> = (1..10)
            .map(|row| {
                (0..100).find(|&step| {
                    let p =
                        centre.centre + Vec3::new(0., row as f32 * 0.1 - 0.5, step as f32 * 0.01 - 0.5) * centre.size;
                    gallery::contact(p, 0.12, false, statues) != Vec3::ZERO
                })
            })
            .collect();
        assert!(profile.iter().any(Option::is_some));
        assert!(!profiles.contains(&profile));
        profiles.push(profile);
        game.key(KeyCode::KeyV, true);
        game.key(KeyCode::KeyV, false);
    }
    assert_eq!(game.statues()[3].model, 0);
}

#[test]
fn mirror_slider_tracks_its_own_drag_and_preserves_the_scene() {
    let mut g = Game::default();
    g.panel.open = true;
    let eye = g.player.eye;
    let positions: Vec<_> = g.balls.iter().map(|b| b.p).collect();
    assert_eq!(g.bounces, 6);
    g.cursor(416., 1080., 1536);
    g.click(true);
    assert_eq!(g.bounces, 1);
    g.cursor(1200., 1268., 1536);
    g.click(false);
    g.cursor(416., 1080., 1536);
    g.key(KeyCode::ArrowRight, true);
    assert_eq!(g.bounces, MAX_BOUNCES);
    g.key(KeyCode::ArrowLeft, true);
    assert_eq!(g.bounces, MAX_BOUNCES - 1);
    assert_eq!(g.player.eye, eye);
    assert!(g.balls.iter().map(|b| b.p).eq(positions));
    g.key(KeyCode::ArrowDown, true);
    g.key(KeyCode::ArrowLeft, true);
    assert_eq!(g.balls.len(), DEFAULT - 1);
    g.key(KeyCode::KeyN, true);
    assert_eq!(g.bounces, MAX_BOUNCES - 1);
    g.key(KeyCode::ArrowUp, true);
    g.key(KeyCode::ArrowRight, true);
    assert_eq!(g.bounces, MAX_BOUNCES);
}

fn offscreen(device: &wgpu::Device, queue: &wgpu::Queue, size: u32) -> (Court, wgpu::TextureView) {
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    (Court::new(device, queue, format), texture.create_view(&Default::default()))
}

fn paired_draws(control: &str) -> impl Fn(&Game, &str) {
    paired_courts(|device, queue, format| Court::with_shader(device, queue, format, control))
}

#[test]
#[ignore = "requires a GPU, measures the storm's incremental draw cost"]
fn storm_cost() {
    // An optional previous shader must use the same uniform layout.
    let reference = std::env::var_os("RAYLOOM_FIXED_BAND_WGSL").map(|p| std::fs::read_to_string(p).unwrap());
    let comparing_shaders = reference.is_some();
    let compare = paired_courts(|device, queue, format| {
        if let Some(source) = reference {
            return Court::fixed_band_reference(device, queue, format, &source);
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/models/stanford-bunny.cloud");
        Court::with_volume(device, queue, format, &std::fs::read(path).unwrap())
    });
    if comparing_shaders {
        compare(&Game::default(), "court");
    }
    for (name, x) in [("door", -8.5), ("inside", -17.)] {
        let mut game = Game::with_balls(DEFAULT);
        game.player.eye = Vec3::new(x, 1.58, 0.);
        game.player.turn(-std::f32::consts::FRAC_PI_2, -0.18);
        compare(&game, name);
    }
}

fn paired_courts(
    control: impl FnOnce(&wgpu::Device, &wgpu::Queue, wgpu::TextureFormat) -> Court,
) -> impl Fn(&Game, &str) {
    let timer = crate::gpu::Timer::new().unwrap();
    let (device, queue) = (&timer.device, &timer.queue);
    let size = 1536;
    let (on, target) = offscreen(device, queue, size);
    let off = control(device, queue, wgpu::TextureFormat::Rgba8UnormSrgb);
    let courts = [off, on];
    move |game, name| {
        let (device, queue) = (&timer.device, &timer.queue);
        let mut samples = [[0.; 48]; 3];
        for round in 0..52 {
            let mut pair = [0.; 2];
            for j in 0..2 {
                let i = (round + j) % 2;
                let start = std::time::Instant::now();
                courts[i].draw(device, queue, &target, size, game);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                pair[i] = start.elapsed().as_secs_f64() * 1e3;
            }
            if round >= 4 {
                for (row, ms) in samples.iter_mut().zip([pair[0], pair[1], pair[1] - pair[0]]) {
                    row[round - 4] = ms;
                }
            }
        }
        for (label, mut times) in ["off", "on", "paired delta"].iter().zip(samples) {
            println!("{name} {label} samples {times:.3?}");
            times.sort_by(f64::total_cmp);
            println!("{name} {label} median {:.3} ms, p95 {:.3} ms", (times[23] + times[24]) / 2., times[45]);
        }
    }
}

#[test]
#[ignore = "requires a GPU, compares bounded and full distance-field marches"]
fn band_cost() {
    let options = frame::shader_options(true, false);
    let compare = paired_draws(&options);
    let mut game = Game::default();
    game.textured = false;
    for pose in ["court", "gallery", "glass"] {
        match pose {
            "gallery" => {
                game.key(KeyCode::KeyJ, true);
            }
            "glass" => game.look((-525., 0.)),
            _ => {}
        }
        for limit in [2, 6] {
            game.secondary_limit = limit;
            compare(&game, &format!("{pose} {limit} secondary"));
        }
    }
}

#[test]
#[ignore = "requires a GPU, compares shadow shading with identical uniform preparation"]
fn shadow_cost() {
    let options = frame::shader_options(false, true);
    let compare = paired_draws(&options);
    for count in [96, 256] {
        let mut game = Game::with_balls(count);
        game.bounces = 6;
        game.secondary_limit = 2;
        for (pose, kick) in [("opening", false), ("after kick", true)] {
            if kick {
                game.kick();
                for _ in 0..5 {
                    game.advance(0.1);
                }
            }
            compare(&game, &format!("{count} balls {pose}"));
        }
    }
}

#[test]
#[ignore = "times the same gallery camera with and without pigment"]
fn texture_cost() {
    let timer = crate::gpu::Timer::new().unwrap();
    let (device, queue) = (&timer.device, &timer.queue);
    let size = 1536;
    let (court, target) = offscreen(device, queue, size);
    let mut game = Game::default();
    game.key(KeyCode::KeyJ, true);
    for (index, subject) in ["rabbit", "roman", "bust"].into_iter().enumerate() {
        game.subject = index;
        for limit in [2, 6] {
            game.secondary_limit = limit;
            let mut samples = [[0.; 18]; 2];
            for round in 0..21 {
                for j in 0..2 {
                    let i = (round + j) % 2;
                    game.textured = i == 1;
                    let start = std::time::Instant::now();
                    court.draw(device, queue, &target, size, &game);
                    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if round >= 3 {
                        samples[i][round - 3] = start.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
            for (label, mut times) in ["jade", "painted"].iter().zip(samples) {
                println!("{subject} {limit} secondary {label} samples {times:.3?}");
                times.sort_by(f64::total_cmp);
                println!("{label} median {:.3} ms", (times[8] + times[9]) / 2.);
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU, times a fixed pose without presentation"]
fn gallery_cost() {
    let timer = crate::gpu::Timer::new().unwrap();
    let (device, queue) = (&timer.device, &timer.queue);
    let size = 1536;
    let (court, target) = offscreen(device, queue, size);
    let mut games = [Game::default(), Game::default(), Game::default()];
    games[1].key(KeyCode::KeyJ, true);
    games[2].key(KeyCode::KeyJ, true);
    games[2].look((-525., 0.));
    for limit in [2, 4, 6] {
        for game in &mut games {
            game.textured = false;
            game.secondary_limit = limit;
        }
        let mut times = [[0.; 11]; 3];
        for round in 0..11 {
            for j in 0..games.len() {
                let i = (round + j) % games.len();
                let start = std::time::Instant::now();
                court.draw(device, queue, &target, size, &games[i]);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                times[i][round] = start.elapsed().as_secs_f64() * 1e3;
            }
        }
        for (name, t) in ["court", "gallery", "glass"].iter().zip(times.iter_mut()) {
            t[2..].sort_by(f64::total_cmp);
            println!(
                "{name} {size} square, 96 balls, 6 bounces, {limit} secondary, median {:.3} ms, samples {:.3?}",
                t[6],
                &t[2..]
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU, times a fixed pose without presentation"]
fn mirror_cost() {
    let timer = crate::gpu::Timer::new().unwrap();
    let (device, queue) = (&timer.device, &timer.queue);
    let size = 1536;
    let (court, target) = offscreen(device, queue, size);
    let mut g = Game::with_balls(24);
    g.look((std::f64::consts::PI / 0.0025, -60.));
    g.key(KeyCode::KeyW, true);
    for _ in 0..12 {
        g.advance(0.1);
    }
    g.release();
    assert!(g.player.eye.z > BOUNDS.z);
    // Keep the same pose, lights and starting 24 balls. Zero balls is a
    // measurement control, outside the playable range of the slider.
    let original = g.balls.clone();
    let mut crowded = original.clone();
    arena::resize(&mut crowded, 96, g.player.eye, g.seed);
    let scenes = [Vec::new(), original, crowded];
    let depths = [1, 6, 12, 24, MAX_BOUNCES];
    let mut times = [[[0.; 11]; 3]; 5];
    // Rotate order between rounds so no setting always has a cold start.
    for round in 0..11 {
        for d in 0..depths.len() {
            let i = (round + d) % depths.len();
            g.bounces = depths[i];
            for j in 0..scenes.len() {
                let k = (round + j) % scenes.len();
                g.balls.clone_from(&scenes[k]);
                let start = std::time::Instant::now();
                court.draw(device, queue, &target, size, &g);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                times[i][k][round] = start.elapsed().as_secs_f64() * 1e3;
            }
        }
    }
    for (d, depth) in depths.iter().enumerate() {
        for (k, scene) in scenes.iter().enumerate() {
            let mut samples = times[d][k][2..].to_vec();
            samples.sort_by(f64::total_cmp);
            println!(
                "{size} square, {} balls, {depth} bounces, median {:.3} ms, samples {:.3?}",
                scene.len(),
                samples[4],
                &times[d][k][2..]
            );
        }
    }
}

#[test]
fn floating_lights_move_with_play_and_replay_from_the_seed() {
    let mut game = Game::default();
    let initial = lights::sample(game.seed, game.ticks);
    game.advance(0.1);
    let moved = lights::sample(game.seed, game.ticks);
    assert_ne!(initial, moved);
    game.panel.open = true;
    game.advance(0.1);
    assert_eq!(moved, lights::sample(game.seed, game.ticks));
    game.key(KeyCode::KeyR, true);
    assert_eq!(initial, lights::sample(game.seed, game.ticks));
    game.key(KeyCode::KeyN, true);
    assert_ne!(initial, lights::sample(game.seed, game.ticks));
    for seed in 0..8 {
        for t in (0..7200).step_by(41) {
            for (i, (p, r, _)) in lights::sample(seed, t).into_iter().enumerate() {
                let room = arena::ROOMS[i / (lights::COUNT / 3)];
                assert!((p - room.centre).abs().cmple(room.half - Vec3::splat(r)).all());
            }
        }
    }
}

#[test]
fn opening_has_jade_and_multiple_clear_indices() {
    let balls = arena::balls(DEFAULT, 0);
    let mut indices = Vec::new();
    for b in &balls {
        if let Finish::Glass(tint, index) = b.finish {
            assert!((1.0..2.0).contains(&index));
            if tint == Vec3::ONE && !indices.contains(&index) {
                indices.push(index);
            }
        }
    }
    assert!(indices.len() >= 3);
    assert!(balls.iter().any(|b| matches!(b.finish, Finish::Jade(_))));
}

/// Frame-to-frame stability probe: render the same view from eye positions a
/// millimetre and a centimetre apart and count pixels that change. A stable
/// renderer changes only at geometric edges; flicker shows as speckle.
#[test]
#[ignore = "requires a GPU, probes temporal stability of the cloud-room walls"]
fn cloud_room_wall_flicker_probe() {
    let timer = crate::gpu::Timer::new().unwrap();
    let (device, queue) = (&timer.device, &timer.queue);
    let size = 768u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/rayloom");
    std::fs::create_dir_all(&out).unwrap();
    let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4 * u64::from(size).pow(2),
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let shoot = |court: &Court, game: &Game| -> Vec<[u8; 4]> {
        court.draw(device, queue, &target, size, game);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: None,
                },
            },
            extent,
        );
        queue.submit([encoder.finish()]);
        timer.read::<[u8; 4]>(&buffer)
    };
    let report = |name: &str, a: &[[u8; 4]], b: &[[u8; 4]]| {
        let mut counts = [0usize; 3];
        let mut max = 0u8;
        let mut amp = Vec::with_capacity(a.len() * 3);
        let mut base = Vec::with_capacity(a.len() * 3);
        for (pa, pb) in a.iter().zip(b.iter()) {
            let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap();
            max = max.max(d);
            for (i, t) in [2u8, 8, 24].iter().enumerate() {
                if d > *t {
                    counts[i] += 1;
                }
            }
            let v = d.saturating_mul(6);
            amp.extend_from_slice(&[v, v, v]);
            base.extend_from_slice(&pa[..3]);
        }
        println!(
            "{name}: changed>2 {} >8 {} >24 {} max {max} of {} pixels",
            counts[0], counts[1], counts[2], a.len()
        );
        crate::benchmarks::write_png(&out.join(format!("flicker-{name}-diff.png")), size, size, &amp).unwrap();
        crate::benchmarks::write_png(&out.join(format!("flicker-{name}-a.png")), size, size, &base).unwrap();
    };
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/models");
    let bunny = std::fs::read(models.join("stanford-bunny.cloud")).unwrap();
    let old_dome = std::fs::read(out.join("synthetic-dome-old.cloud")).unwrap();
    let no_clouds = vec![0u8; gallery::BYTES / 8];
    let courts = [
        ("new", Court::new(device, queue, format)),
        ("empty", Court::with_volume(device, queue, format, &bunny)),
        ("old", Court::with_dome(device, queue, format, &bunny, &old_dome)),
        ("none", Court::with_volume(device, queue, format, &no_clouds)),
    ];
    let views = [
        ("dome-back", Vec3::new(-11., 1.58, 0.), -std::f32::consts::FRAC_PI_2),
        ("dome-left", Vec3::new(-17., 1.58, 0.), 0.),
        ("dome-right", Vec3::new(-17., 1.58, 0.), std::f32::consts::PI),
        ("dome-doorwall", Vec3::new(-12., 1.58, 4.), std::f32::consts::FRAC_PI_2),
        ("court-through-door", Vec3::new(-6., 1.58, 0.), -std::f32::consts::FRAC_PI_2),
        ("court-control", Vec3::new(0., 1.58, 6.6), 0.),
    ];
    for (court_name, court) in &courts {
        for (view_name, eye, yaw) in &views {
            let mut game = Game::with_balls(3);
            game.player.eye = *eye;
            game.player.turn(*yaw, -0.31);
            let a = shoot(court, &game);
            game.player.eye = *eye + Vec3::new(0.001, 0., 0.);
            let b = shoot(court, &game);
            game.player.eye = *eye + Vec3::new(0.01, 0., 0.);
            let c = shoot(court, &game);
            report(&format!("{court_name}-{view_name}-1mm"), &a, &b);
            report(&format!("{court_name}-{view_name}-1cm"), &a, &c);
        }
    }
    // Subsystem isolation variants were used to attribute the speckle; the
    // wall shader has since been prefiltered, so they are no longer run.
}

#[test]
fn c_toggles_the_clouds_out_of_the_uniforms() {
    let mut game = Game::with_balls(3);
    let on = game.uniforms(64, 64, &clouds::FULL);
    game.key(KeyCode::KeyC, true);
    let off = game.uniforms(64, 64, &clouds::FULL);
    let changed = on.iter().zip(&off).filter(|(a, b)| a != b).count();
    assert_eq!(changed, clouds::CLOUDS.len(), "only the cloud size slots change");
    game.key(KeyCode::KeyC, true);
    assert_eq!(on, game.uniforms(64, 64, &clouds::FULL));
}

/// Render the cloud room's door wall from several distances, clouds on and
/// off, to reproduce the owner's "two boxes overlaid" report.
#[test]
#[ignore = "requires a GPU, renders reproduction views for the owner"]
fn dome_room_door_wall_views() {
    let timer = crate::gpu::Timer::new().unwrap();
    let (device, queue) = (&timer.device, &timer.queue);
    let size = 768u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("target/rayloom/room-{}", std::process::id()));
    println!("room previews {}", out.display());
    std::fs::create_dir_all(&out).unwrap();
    let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4 * u64::from(size).pow(2),
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let court = Court::new(device, queue, format);
    let reference = std::env::var_os("RAYLOOM_FIXED_BAND_WGSL").map(|p| {
        Court::fixed_band_reference(device, queue, format, &std::fs::read_to_string(p).unwrap())
    });
    let shoot = |court: &Court, game: &Game| {
        court.draw(device, queue, &target, size, game);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: None,
                },
            },
            extent,
        );
        queue.submit([encoder.finish()]);
        let rgba = timer.read::<[u8; 4]>(&buffer);
        let rgb: Vec<u8> = rgba.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
        rgb
    };
    let views = [
        ("court", Vec3::new(0., 1.58, 5.), 0., 0.),
        ("bunny", clouds::CLOUDS[0].centre, 0.7, 0.),
        ("entrance", Vec3::new(-8.5, 1.58, 0.), -std::f32::consts::FRAC_PI_2, 0.14),
        ("far-centre", Vec3::new(-24., 1.58, 0.), std::f32::consts::FRAC_PI_2, 0.),
        ("far-left", Vec3::new(-24., 1.58, 4.), std::f32::consts::FRAC_PI_2, 0.),
        ("far-up", Vec3::new(-24., 1.58, 0.), std::f32::consts::FRAC_PI_2, 0.3),
        ("mid-centre", Vec3::new(-17., 1.58, 0.), std::f32::consts::FRAC_PI_2, 0.),
        ("near-left", Vec3::new(-12., 1.58, 4.), std::f32::consts::FRAC_PI_2, 0.),
        ("far-back", Vec3::new(-24., 1.58, 0.), -std::f32::consts::FRAC_PI_2, 0.),
    ];
    for (name, eye, yaw, pitch) in &views {
        for clouds in [true, false] {
            let mut game = Game::with_balls(3);
            game.player.eye = *eye;
            game.player.turn(*yaw, -0.31 - pitch);
            if !clouds {
                game.key(KeyCode::KeyC, true);
            }
            let rgb = shoot(&court, &game);
            if let Some(other) = &reference {
                let control = shoot(other, &game);
                let changed = rgb.iter().zip(&control).filter(|(x,y)| x != y).count();
                assert_eq!(changed, 0, "{name}, clouds {clouds}");
            }
            let state = if clouds { "clouds" } else { "noclouds" };
            crate::benchmarks::write_png(&out.join(format!("doorwall-{name}-{state}.png")), size, size, &rgb).unwrap();
        }
    }
}

/// The back wall from the door end (16 m away), clouds off: the view where
/// the owner saw the "second box". Rendered before and after the wall
/// prefiltering fix for visual comparison.
#[test]
#[ignore = "requires a GPU, renders the back wall for before/after comparison"]
fn back_wall_zigzag_check() {
    let timer = crate::gpu::Timer::new().unwrap();
    let (device, queue) = (&timer.device, &timer.queue);
    let size = 768u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/rayloom");
    let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4 * u64::from(size).pow(2),
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let shoot = |court: &Court, game: &Game, name: &str| {
        court.draw(device, queue, &target, size, game);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: None,
                },
            },
            extent,
        );
        queue.submit([encoder.finish()]);
        let rgba = timer.read::<[u8; 4]>(&buffer);
        let rgb: Vec<u8> = rgba.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
        crate::benchmarks::write_png(&out.join(format!("zigzag-{name}.png")), size, size, &rgb).unwrap();
    };
    let court = Court::new(device, queue, format);
    for (view, eye, yaw) in [
        ("back-far", Vec3::new(-9.5, 1.58, 0.), -std::f32::consts::FRAC_PI_2),
        ("back-far-z4", Vec3::new(-9.5, 1.58, 4.), -std::f32::consts::FRAC_PI_2),
        ("side-far", Vec3::new(-17., 1.58, 8.), 0.),
    ] {
        let mut game = Game::with_balls(3);
        game.player.eye = eye;
        game.player.turn(yaw, -0.31);
        game.key(KeyCode::KeyC, true);
        shoot(&court, &game, &format!("after-{view}"));
    }
}

#[test]
fn x_toggles_the_left_room_xray_flag() {
    let mut game = Game::with_balls(3);
    let off = game.uniforms(64, 64, &clouds::FULL);
    game.key(KeyCode::KeyX, true);
    let on = game.uniforms(64, 64, &clouds::FULL);
    let changed = off.iter().zip(&on).filter(|(a, b)| a != b).count();
    assert_eq!(changed, 1, "only the x-ray flag slot changes");
    game.key(KeyCode::KeyX, true);
    assert_eq!(off, game.uniforms(64, 64, &clouds::FULL));
}

/// X-ray views of the left room: door wall see-through to the court, back
/// wall see-through to sky, each against the normal render.
#[test]
#[ignore = "requires a GPU, renders x-ray comparison views"]
fn xray_views() {
    let timer = crate::gpu::Timer::new().unwrap();
    let (device, queue) = (&timer.device, &timer.queue);
    let size = 768u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/rayloom");
    let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4 * u64::from(size).pow(2),
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let court = Court::new(device, queue, format);
    let shoot = |game: &Game, name: &str| {
        court.draw(device, queue, &target, size, game);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: None,
                },
            },
            extent,
        );
        queue.submit([encoder.finish()]);
        let rgba = timer.read::<[u8; 4]>(&buffer);
        let rgb: Vec<u8> = rgba.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
        crate::benchmarks::write_png(&out.join(format!("xray-{name}.png")), size, size, &rgb).unwrap();
    };
    for (name, eye, yaw) in [
        ("door", Vec3::new(-17., 1.58, 0.), std::f32::consts::FRAC_PI_2),
        ("back", Vec3::new(-17., 1.58, 0.), -std::f32::consts::FRAC_PI_2),
        ("side", Vec3::new(-17., 1.58, 0.), 0.),
    ] {
        for xray in [false, true] {
            let mut game = Game::with_balls(3);
            game.player.eye = eye;
            game.player.turn(yaw, -0.31);
            if xray {
                game.key(KeyCode::KeyX, true);
            }
            shoot(&game, &format!("{name}-{}", if xray { "on" } else { "off" }));
        }
    }
}
