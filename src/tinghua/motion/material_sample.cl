#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void paint(__global double *out, __global const double *p,
 __global const int *tri, __global const double *weights,int4 dims){
 int i=get_global_id(0),f=get_global_id(1);
 int3 ids=vload3(i,tri)+f*dims.z;
 double3 w=vload3(i,weights);
 vstore3(w.x*vload3(ids.x,p)+w.y*vload3(ids.y,p)+w.z*vload3(ids.z,p),f*dims.x+i,out);
}
