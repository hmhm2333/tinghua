// Sample material coordinates on a moving carrier. Each sample writes one child knot.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void paint(__global double2 *out, __global const double2 *points,
                    __global const double2 *section, __global const int *left,
                    __global const double4 *chart, int4 dims) {
    int i=get_global_id(0)+dims.x*get_global_id(1);
    int j=left[i]+dims.z*get_global_id(1);
    double4 c=chart[i];
    double2 centre=mix(points[j],points[j+1],c.x);
    double2 r=mix(section[j],section[j+1],c.x);
    double2 normal=normalize(r);
    double2 tangent=(double2)(normal.y,-normal.x);
    out[i]=centre+c.y*r+c.z*tangent+c.w*normal;
}
