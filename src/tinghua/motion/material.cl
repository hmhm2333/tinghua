#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#ifdef SMALL_SHEET
#define SYNC barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE)
#define COLOR_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SYNC barrier(CLK_GLOBAL_MEM_FENCE)
#define COLOR_SYNC SYNC
#endif
#define EACH(i,count) for(int i=id;i<(count);i+=stride)
__kernel void paint(__global double4 *state, __global const int *layout,
 __global const double4 *control, __global const int2 *edges,
 __global const double *alpha,__global const double *rest,__global const int *span,
 __global const double *k,__global const int *ring,__global const double *wind,int4 dims){
 int id=get_local_id(0),stride=get_local_size(0);
 int n=layout[0],m=n/2,e=layout[1],groups=layout[2],sub=layout[3],cycles=layout[4];
 __global double4 *vel=state+n,*last=state+2*n,*frames=state+3*n+e;
#ifdef SMALL_SHEET
 __local double4 p[448];
 __local double lag[2688];
 EACH(i,n) p[i]=state[i];
 SYNC;
#else
 __global double4 *p=state;
 __global double *lag=(__global double *)(state+3*n);
#endif
 double h=k[0];
 for(int t=dims.z*sub;t<dims.w*sub;t++){
  __global const double4 *ctl=control+t*n;
  EACH(i,n){
   last[i]=p[i];
   if(ctl[i].w==0)p[i]=ctl[i];
   p[i].w=ctl[i].w;
  }
  SYNC;
  // Gather incident face drag without concurrent updates of neighbor velocities.
  EACH(i,n){
   int a=i%m,off=a*13;
   double3 impulse=0;
   for(int j=0;j<ring[off];j++){
    int b=ring[off+1+2*j],c=ring[off+2+2*j];
    double3 x=cross(p[b].xyz-p[a].xyz,p[c].xyz-p[a].xyz);
    double l=length(x)+1e-15;
    double3 normal=x/l,rel=vload3(t,wind)-(vel[a].xyz+vel[b].xyz+vel[c].xyz)/3.;
    double vn=dot(normal,rel);
    impulse+=h*l/12.*(k[7]*fabs(vn)*vn*normal+k[8]*rel);
   }
   // Store prediction in separate scratch until all incident faces have been read.
   frames[(t/sub)*n+i]=(double4)(impulse,0.);
  }
  SYNC;
  EACH(i,n){
   if(ctl[i].w>0)p[i].xyz+=h*((vel[i].xyz+frames[(t/sub)*n+i].xyz*ctl[i].w)*k[1]+h*vload3(0,k+2));
  }
  EACH(i,e)lag[i]=0.;
  SYNC;
  for(int pass=0;pass<cycles;pass++){
   for(int g=0;g<groups;g++){
    int z=(pass&1)?groups-1-g:g;
    for(int i=span[z]+id;i<span[z+1];i+=stride){
     int a=edges[i].x,b=edges[i].y;
     double wa=p[a].w,wb=p[b].w;
     double3 d=p[a].xyz-p[b].xyz;
     double l=length(d);
     if(wa+wb>0 && l>1e-6){
      double dl=(rest[t*layout[5]*e+i]-l-alpha[i]*lag[i])/(wa+wb+alpha[i]);
      lag[i]+=dl;
      double3 shift=d*(dl/l);
      p[a].xyz+=wa*shift;p[b].xyz-=wb*shift;
     }
    }
    COLOR_SYNC;
   }
   if(k[6]>=0){
    EACH(i,n){
     if(ctl[i].w>0 && p[i].y<k[5]){
      double2 d=p[i].xz-last[i].xz;
      p[i].xz-=d*fmin(1.,k[6]*(k[5]-p[i].y)/(length(d)+1e-13));
      p[i].y=k[5];
     }
    }
    SYNC;
   }
  }
  EACH(i,n){
   vel[i].xyz=(p[i].xyz-last[i].xyz)/h;
   if((t+1)%sub==0)frames[(t/sub)*n+i]=p[i];
  }
  SYNC;
 }
#ifdef SMALL_SHEET
 EACH(i,n) state[i]=p[i];
#endif
}
