// Static, non-overlapping media. Each ray integrates only the part between
// its origin and the next opaque hit, including when the eye is inside.
@group(0) @binding(5) var clouds: texture_3d<f32>;

fn cloud_local(cs: vec2f, p: vec3f) -> vec3f {
    return vec3f(cs.x*p.x-cs.y*p.z, p.y, cs.y*p.x+cs.x*p.z);
}

// Four horizontal slabs conservatively cover the texture's nonzero
// texels including filtering support. Intersect all four in parallel.
fn support(p: vec3f, v: vec3f, length_voxels: f32, layer: u32) -> vec2f {
    let inv = 1.0/select(v,vec3f(1e-12),abs(v)<vec3f(1e-12));
    let y = vec4f(0.0,0.25,0.5,0.75);
    let s = 5u*layer;
    let x0 = (game.support[s]-p.x)*inv.x;
    let x1 = (game.support[s+1u]-p.x)*inv.x;
    let y0 = (y-game.support[s+4u]-p.y)*inv.y;
    let y1 = (y+0.25+game.support[s+4u]-p.y)*inv.y;
    let z0 = (game.support[s+2u]-p.z)*inv.z;
    let z1 = (game.support[s+3u]-p.z)*inv.z;
    let lo = max(max(min(x0,x1),min(y0,y1)),min(z0,z1));
    let hi = min(min(max(x0,x1),max(y0,y1)),max(z0,z1));
    let a = select(vec4f(length_voxels+2.0),lo,lo<=hi);
    let b = select(vec4f(-2.0),hi,lo<=hi);
    let first = min(min(a.x,a.y),min(a.z,a.w));
    let last = max(max(b.x,b.y),max(b.z,b.w));
    return clamp(vec2f(floor(first)-1.0,ceil(last)+1.0),vec2f(0.0),vec2f(length_voxels));
}

fn cloud_sample(p: vec3f, layer: f32) -> vec4f {
    // Keep the trilinear footprint inside the selected half of the atlas.
    let edge = 0.5/f32(textureDimensions(clouds,0).x);
    let z = clamp(p.z,edge,1.0-edge);
    return textureSampleLevel(clouds,filtering,vec3f(p.xy,0.5*(z+layer)),0.0);
}

// RGB contains premultiplied scattered light. W is per-sample opacity.
fn media(o: vec3f, d: vec3f, limit: f32) -> vec4f {
    if !(limit > 0.0 && dot(d,d) > 0.0) { return vec4f(0.0,0.0,0.0,1.0); }
    var light = vec3f(0.0);
    var gain = 1.0;
    var candidates = 0u;
    for (var i = 0u; i < CLOUD_COUNT; i++) {
        let s = game.clouds[i].centre;
        let v = s.xyz-o;
        let delta = v-d*clamp(dot(v,d),0.0,limit);
        if dot(delta,delta) <= 0.75*s.w*s.w { candidates |= 1u<<i; }
    }
    for (var pass_index = 0u; pass_index < CLOUD_COUNT && candidates != 0u; pass_index++) {
        // Select by ray entry, independent of instance or room order.
        var first = limit;
        var last = 0.0;
        var index = 0u;
        var remaining = candidates;
        for (var j = 0u; j < CLOUD_COUNT && remaining != 0u; j++) {
            let i = firstTrailingBit(remaining);
            remaining &= remaining-1u;
            let s = game.clouds[i];
            let q = cloud_local(s.pose.xy, o-s.centre.xyz);
            let ray = cloud_local(s.pose.xy, d);
            let parallel = ray == vec3f(0.0);
            if any(parallel & (abs(q)>vec3f(0.5*s.centre.w))) {
                candidates &= ~(1u<<i);
                continue;
            }
            let inv = 1.0/select(ray,vec3f(1.0),parallel);
            let a = (-0.5*s.centre.w-q)*inv;
            let b = (0.5*s.centre.w-q)*inv;
            let lo = select(min(a,b),vec3f(0.0),parallel);
            let hi = select(max(a,b),vec3f(limit),parallel);
            let start = max(0.0,max(lo.x,max(lo.y,lo.z)));
            let end = min(limit,min(hi.x,min(hi.y,hi.z)));
            if end <= start {
                candidates &= ~(1u<<i);
            } else if start < first {
                index = i;
                first = start;
                last = end;
            }
        }
        if last <= first { break; }
        candidates &= ~(1u<<index);
        let s = game.clouds[index];
        let side = f32(textureDimensions(clouds,0).x);
        let origin = cloud_local(s.pose.xy, o+d*first-s.centre.xyz)/s.centre.w+0.5;
        let step = cloud_local(s.pose.xy,d)/side;
        // A normalized ray can travel at most one cube diagonal. Bound
        // work geometrically even for a degenerate secondary direction.
        let diagonal = sqrt(3.0)*side;
        let length_voxels = min(diagonal,(last-first)*side/s.centre.w);
        var integral = rayloom_volume_empty();
        var moment = 0.0;
        let span = support(origin,step,length_voxels,u32(s.pose.w));
        let end = u32(ceil(span.y));
        // Keep the old integer sample lattice even when a clamped bound is fractional.
        var cursor = rayloom_segment_with_coverage(origin,step,f32(u32(span.x)),ceil(span.y),1.0,length_voxels);
        // Issue independent texture reads together, then integrate each
        // sample in its original order. The cursor owns the fractional tail.
        var j = u32(span.x);
        for (; j + 4u <= u32(span.y); j += 4u) {
            let a_next = rayloom_segment_next(cursor);
            let b_next = rayloom_segment_next(a_next.segment);
            let c_next = rayloom_segment_next(b_next.segment);
            let e_next = rayloom_segment_next(c_next.segment);
            cursor = e_next.segment;
            let ar = a_next.request;
            let br = b_next.request;
            let cr = c_next.request;
            let er = e_next.request;
            let a = cloud_sample(ar.position,s.pose.w);
            let b = cloud_sample(br.position,s.pose.w);
            let c = cloud_sample(cr.position,s.pose.w);
            let e = cloud_sample(er.position,s.pose.w);
            moment += integral.w*(a.w*ar.coverage)*ar.distance;
            integral = rayloom_volume_accumulate_weighted(integral,a,ar.coverage);
            moment += integral.w*(b.w*br.coverage)*br.distance;
            integral = rayloom_volume_accumulate_weighted(integral,b,br.coverage);
            moment += integral.w*(c.w*cr.coverage)*cr.distance;
            integral = rayloom_volume_accumulate_weighted(integral,c,cr.coverage);
            moment += integral.w*(e.w*er.coverage)*er.distance;
            integral = rayloom_volume_accumulate_weighted(integral,e,er.coverage);
        }
        for (; j < end; j++) {
            let next = rayloom_segment_next(cursor);
            cursor = next.segment;
            let request = next.request;
            let sample = cloud_sample(request.position,s.pose.w);
            moment += integral.w*(sample.w*request.coverage)*request.distance;
            integral = rayloom_volume_accumulate_weighted(integral,sample,request.coverage);
        }
        let response = integral.xyz;
        let through = integral.w;
        let opacity = 1.0-through;
        if opacity > 0.0 {
            // Split the analytic glow integral at the mean absorption
            // depth. Glows in front remain visible, those behind are dimmed.
            let split = clamp(first+(moment/opacity)*s.centre.w/side,first,last);
            let dusk = s.pose.z;
            let sky = mix(vec3f(0.31,0.52,0.98),vec3f(0.38,0.21,0.58),dusk);
            let key = vec3f(11.0,12.0,14.0)*(1.0-dusk);
            let rim = vec3f(19.0,8.0,3.5)*dusk;
            let color = sky*response.x+key*response.y+rim*response.z;
            light += gain*(color+opacity*volume(o,d,split));
            gain *= through;
        }
    }
    return vec4f(light + gain*volume(o,d,limit), gain);
}
