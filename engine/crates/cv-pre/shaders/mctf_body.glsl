// The MCTF pass (see mctf.comp); REJ is `pc.rej` unless the including shader defines it (mctf_state.comp).

#include "common.glsl"

layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0, rgba16f) uniform readonly image2D input_rgb;
layout(binding = 1, r32f) uniform readonly image2D y;
layout(binding = 2) uniform sampler2D prev_out;
layout(binding = 3) uniform sampler2D flow;
layout(binding = 4, r16f) uniform readonly image2D d;
layout(binding = 5, rgba16f) uniform writeonly image2D blend;

layout(push_constant) uniform P {
    float rej[8];
    uint w;
    uint h;
    float a_max;
} pc;

#include "remap.glsl"

#ifndef REJ
#define REJ pc.rej
#endif

void main() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    if (q.x >= int(pc.w) || q.y >= int(pc.h)) return;
    float yd = imageLoad(y, q).r;
    float e = imageLoad(d, q).r / (4.0 * interp8(yd, REJ));
    float wt = pc.a_max * exp(-(e * e));
    vec3 xv = deblock_x(imageLoad(input_rgb, q).rgb, yd).rgb;
    imageStore(blend, q, rn16(vec4(xv + wt * (textureLod(prev_out, remap_uv(q), 0.0).rgb - xv), wt)));
}
