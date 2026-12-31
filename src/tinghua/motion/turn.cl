#pragma OPENCL EXTENSION cl_khr_fp64 : enable
// Directed distances and unwrapped turns are distinct scalar fields.
// The removed gross rotation is reapplied once the graph is integrated.
__kernel void paint(__global double2 *out, __global const double *rad,
 __global const double *angle, __global const double *wr,
 __global const double *wa, int4 dims) {
  const int e=get_global_id(0), f=get_global_id(1);
  double a=0.0, r=0.0;
  for (int k=0;k<dims.z;k++) {
    a+=wa[f*dims.z+k]*angle[k*dims.x+e];
    r+=wr[f*dims.z+k]*rad[k*dims.x+e];
  }
  out[f*dims.x+e]=r*(double2)(cos(a),sin(a));
}
