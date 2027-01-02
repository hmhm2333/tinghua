#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// Oriented boundaries. An inner ring runs opposite the surrounding ring.
__kernel void paint(__global double *out, __global const double2 *points,
                    __global const double2 *edges, __global const int *frame,
                    __global const int *offset, int4 dims) {
    int i = get_global_id(0), j = frame[i], winding = 0;
    double2 p = points[i];
    double m = INFINITY;
    for (int k = offset[j]; k < offset[j+1]; ++k) {
        double2 a = edges[2*k] - p, b = edges[2*k+1] - p, v = b - a;
        double s = a.x*b.y - a.y*b.x;
        if (a.y <= 0 && b.y > 0 && s > 0) ++winding;
        if (b.y <= 0 && a.y > 0 && s < 0) --winding;
        double d = dot(v,v);
        double2 r = a + (d > 0. ? clamp(-dot(a,v)/d, 0., 1.) : 0.)*v;
        m = fmin(m, dot(r,r));
    }
    out[i] = (winding ? 1. : -1.) * sqrt(m);
}
