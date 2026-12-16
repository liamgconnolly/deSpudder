// Maf's scene tone: the linear highlight anchor (exposure), white-balance gains (the look's warmth), then sRGB chroma
// scaling.
//
// The input is the SVDLUT output (tone.comp), or with FROM_PRE (tone_pre.comp, the chain's pass) the pre-chain output
// with the SVDLUT applied here (svdlut.glsl, the colour its image would hold); that pass also counts ShadowToe's
// black-point histogram of its output, the samples and bins of LumaPercentile (luma_pct.comp): the luma at stride 8.
// With FROM_STATE as well (tone_state.comp), the exposure comes from post_state.comp earlier in the same submission.

#include "common.glsl"

layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0, rgba16f) uniform readonly image2D src;
layout(binding = 1, rgba16f) uniform writeonly image2D dst;
#ifdef FROM_PRE
#define SVDLUT_TABLES 2
#include "svdlut.glsl"
layout(binding = 3, std430) buffer ToeHist { uint toe_hist[HIST_BINS]; };
#endif
#ifdef FROM_STATE
#define POST_STATE_BIND 4
#include "post_state.glsl"
#define EXPOSURE st.exposure
#else
#define EXPOSURE pc.exposure
#endif

layout(push_constant) uniform P {
    uint w;
    uint h;
    float exposure;
    // YCrCb -> RGB with the chroma scale folded in: 1.403 * 0.713 * saturation, 0.714 * 0.713 * saturation,
    // 0.344 * 0.564 * saturation, 1.773 * 0.564 * saturation. The driver folds the same products when the scale is
    // a constant, so the default look stays bit-identical to the unparameterized shader.
    float k_r;
    float k_gr;
    float k_gb;
    float k_b;
    // Linear white-balance gains (1, 1, 1 = off); floats, as a vec3 would be aligned.
    float warm_r;
    float warm_g;
    float warm_b;
} pc;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= int(pc.w) || p.y >= int(pc.h)) return;

#ifdef FROM_PRE
    vec3 lin = to_lin(svdlut(p, imageLoad(src, p).rgb, pc.w, pc.h)) * EXPOSURE;
#else
    vec3 lin = to_lin(imageLoad(src, p).rgb) * EXPOSURE;
#endif
    vec3 rgb = to_srgb(clamp(lin, 0.0, 1.0) * vec3(pc.warm_r, pc.warm_g, pc.warm_b));
    float y = dot(rgb, vec3(0.299, 0.587, 0.114));
    float dr = rgb.r - y;
    float db = rgb.b - y;
    rgb = vec3(y + dr * pc.k_r, y - dr * pc.k_gr - db * pc.k_gb, y + db * pc.k_b);
    vec4 o = px16(clamp(rgb, 0.0, 1.0));
    imageStore(dst, p, o);
#ifdef FROM_PRE
    if (((p.x | p.y) & 7) == 0) atomicAdd(toe_hist[hist_bin(dot(o.rgb, LUMA))], 1u);
#endif
}
