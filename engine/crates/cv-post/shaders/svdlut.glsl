// SvdlutApply: enhance_lut.SVDLUT._transform with its _sample (grid_sample, bilinear, border, align_corners=True),
// then relu and the clamp to [0, 1]. Per output colour c, with the input mapped to [-1, 1]:
//   gtab[c][0](x, y) + gtab[c][1](x, ch_c) + gtab[c][2](y, ch_c) + ltab[c][rg] + ltab[c][rb] + ltab[c][gb] + bias[c]
// where a table lookup (first, second) reads [second][first]. The grid coordinates keep upstream's integer division:
// x is 1 on the last column and -1 elsewhere (y likewise), so the x/y axes of gtab are only read at index 0 or 16.
//
// Pointwise, so the passes that only read the SVDLUT output apply it to the pre-chain output themselves instead of
// reading an image of it (`svdlut` gives the colour that image would hold). Needs common.glsl; the including shader
// defines SVDLUT_TABLES, the binding of the tables.

const int LV = 33;   // ltab vertices
const int GV = 17;   // gtab vertices

// Written by SvdlutTables::set (src/svdlut.rs).
layout(binding = SVDLUT_TABLES, std430) readonly buffer Tables {
    vec4 bias;                      // (b0, b1, b2, 0)
    vec4 mixp;                      // (neutral gain r, g, b, strength): (1, 1, 1, 1) is the plain net
    vec4 chp;                       // chroma keep (amount, exponent, 0, 0): amount 0 is the plain net
    vec4 lt[3 * LV * LV];           // ltab as [pair][v][u] -> (c0, c1, c2, 0)
    float gt[3 * 3 * GV * GV];      // gtab as [c][k][v][u], torch's layout
} t;

// grid_sample's unnormalize (align_corners=True) and border clip, then the lower tap and its weight. A position on
// the last vertex gives i0 = n - 2 with weight 1 on the upper tap: the same value torch reads.
void tap(float v, int n, out int i0, out float f) {
    float p = clamp((v + 1.0) * 0.5 * float(n - 1), 0.0, float(n - 1));
    i0 = min(int(p), n - 2);
    f = p - float(i0);
}

vec3 lut_pair(int pair, float first, float second) {
    int i, j;
    float fx, fy;
    tap(first, LV, i, fx);
    tap(second, LV, j, fy);
    int o = (pair * LV + j) * LV + i;
    return (t.lt[o].xyz * (1.0 - fx) + t.lt[o + 1].xyz * fx) * (1.0 - fy)
         + (t.lt[o + LV].xyz * (1.0 - fx) + t.lt[o + LV + 1].xyz * fx) * fy;
}

// gtab[c][k] at (first = the grid vertex u, second = the channel value v).
float grid_line(int c, int k, int u, float v) {
    int j;
    float f;
    tap(v, GV, j, f);
    int o = ((c * 3 + k) * GV + j) * GV + u;
    return t.gt[o] * (1.0 - f) + t.gt[o + GV] * f;
}

// The SVDLUT output of the input colour x at p in a w x h frame, rounded to fp16 as SvdlutApply's image stores it.
vec3 svdlut(ivec2 p, vec3 x, uint w, uint h) {
    vec3 img = x * 2.0 - 1.0;
    int xi = p.x == int(w) - 1 ? GV - 1 : 0;
    int yi = p.y == int(h) - 1 ? GV - 1 : 0;

    vec3 g0 = vec3(t.gt[(0 * GV + yi) * GV + xi], t.gt[(3 * GV + yi) * GV + xi], t.gt[(6 * GV + yi) * GV + xi]);
    vec3 gx = vec3(grid_line(0, 1, xi, img.r), grid_line(1, 1, xi, img.g), grid_line(2, 1, xi, img.b));
    vec3 gy = vec3(grid_line(0, 2, yi, img.r), grid_line(1, 2, yi, img.g), grid_line(2, 2, yi, img.b));
    vec3 lut = lut_pair(0, img.r, img.g) + lut_pair(1, img.r, img.b) + lut_pair(2, img.g, img.b);

    vec3 o = g0 + (gx + gy) + lut + t.bias.xyz;
    // Gains of exactly 1 and a strength of exactly 1 leave the plain net's value bit for bit.
    vec3 y = clamp(clamp(o, 0.0, 1.0) * t.mixp.rgb, 0.0, 1.0);
    if (t.mixp.w != 1.0) y = clamp(x + t.mixp.w * (y - x), 0.0, 1.0);
    // Chroma keep: towards the input's colour at the net's luma, its chroma scaled by the luma ratio ^ exponent
    // (exponent 1: x * ratio, the net as a brightness change only; 0: the input's absolute chroma).
    if (t.chp.x != 0.0) {
        float yx = dot(x, LUMA);
        float yy = dot(y, LUMA);
        float r = yy / max(yx, 1e-4);
        vec3 keep = clamp(vec3(yy) + (x - vec3(yx)) * pow(r, t.chp.y), 0.0, 1.0);
        y = mix(y, keep, t.chp.x);
    }
    return px16(y).rgb;
}
