// Parallel projection. Larger camera z is nearer. Caller supplies all occluders.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void paint(__global int *visible, __global const double *marks,
 __global const double *triangles, int4 dims){
 int i=get_global_id(0)+get_global_id(1)*dims.x;
 double3 q=vload3(i,marks);
 visible[i]=1;
 for(int j=0;j<dims.z;j++){
  int t=(get_global_id(1)*dims.z+j)*3;
  double3 a=vload3(t,triangles),b=vload3(t+1,triangles),c=vload3(t+2,triangles);
  if(q.x<min(a.x,min(b.x,c.x))||q.x>max(a.x,max(b.x,c.x))||
     q.y<min(a.y,min(b.y,c.y))||q.y>max(a.y,max(b.y,c.y)))continue;
  b-=a;c-=a;
  double d=b.x*c.y-c.x*b.y;
  if(fabs(d)<1e-16)continue;
  double3 r=q-a;
  double u=(r.x*c.y-r.y*c.x)/d,v=(b.x*r.y-b.y*r.x)/d;
  if(u>=0 && v>=0 && u+v<=1. && u*b.z+v*c.z>r.z+1.e-7){
   visible[i]=0;break;
  }
 }
}
