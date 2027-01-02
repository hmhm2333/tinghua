#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void paint(__global double4 *out,__global const double4 *cam,
 __global const double2 *samples,__global const double4 *prev,__global const double *args,int4 size){
 int i=get_global_id(0),j=get_global_id(1), n=size.x, nv=size.z, idx=j*n+i;
 double3 a=(double3)(1e-7,0,0),b=(double3)(0,1e-7,0),c=(double3)(0,0,1e-7),v=0;
 double3 p=prev[idx].xyz;
 for(int k=0;k<nv;k++){
    double3 u=cam[k*2].xyz,w=cam[k*2+1].xyz;
    double2 s=samples[idx*nv+k];
    double f=1./sqrt(1.+dot((double2)(dot(p,u),dot(p,w))-s,(double2)(dot(p,u),dot(p,w))-s)*args[0]);
    a+=f*(u.x*u+w.x*w);b+=f*(u.y*u+w.y*w);c+=f*(u.z*u+w.z*w);
    v+=f*(s.x*u+s.y*w);
 }
 double h=0;
 if(i>0){h+=args[1];v+=args[1]*prev[idx-1].xyz;}
 if(i<n-1){h+=args[1];v+=args[1]*prev[idx+1].xyz;}
 a.x+=h;b.y+=h;c.z+=h;
 double3 bc=cross(b,c);
 out[idx]=(double4)((double3)(dot(v,bc),dot(v,cross(c,a)),dot(v,cross(a,b)))/dot(a,bc),0.);
}
