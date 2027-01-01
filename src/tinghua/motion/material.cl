#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#ifdef SMALL_SHEET
#define SYNC barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE)
#define COLOR_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SYNC barrier(CLK_GLOBAL_MEM_FENCE)
#define COLOR_SYNC SYNC
#endif
#define EACH(i,count) for(int i=id;i<(count);i+=stride)
#ifdef MOVING
inline double segment_t(double3 v,double3 e){
 double l=dot(e,e);
 return l>0.?clamp(dot(v,e)/l,0.,1.):0.;
}
// Closest point in barycentric coordinates, including all three edge regions.
inline double3 weights(double3 p,double3 a,double3 b,double3 c){
 double3 u=b-a,v=c-a,w=p-a,n=cross(u,v);
 double d=dot(n,n),s=dot(cross(w,v),n),t=dot(cross(u,w),n);
 if(d>0. && s>=0. && t>=0. && s+t<=d)return (double3)(1.-(s+t)/d,s/d,t/d);
 double x=segment_t(w,u),y=segment_t(w,v),z=segment_t(p-b,c-b);
 double3 dx=w-x*u,dy=w-y*v,dz=p-b-z*(c-b);
 double xx=dot(dx,dx),yy=dot(dy,dy),zz=dot(dz,dz);
 if(zz<fmin(xx,yy))return (double3)(0.,1.-z,z);
 if(xx<yy)return (double3)(1.-x,x,0.);
 return (double3)(1.-y,0.,y);
}
#endif

#ifdef MESH_CONTACT
inline double3 blend3(double3 *p,double3 w){
 return w.x*p[0]+w.y*p[1]+w.z*p[2];
}
// Two disjoint triangles attain their minimum on a vertex/face or edge/edge pair.
inline void closest_pair(double3 *a,double3 *b,double3 *u,double3 *v){
 double best=INFINITY;
 for(int i=0;i<3;i++){
  double3 e=0.;e[i]=1.;
  double3 r=weights(a[i],b[0],b[1],b[2]);
  double3 s=weights(b[i],a[0],a[1],a[2]);
  double3 x=a[i]-blend3(b,r),y=b[i]-blend3(a,s);
  if(dot(x,x)<best){best=dot(x,x);*u=e;*v=r;}
  if(dot(y,y)<best){best=dot(y,y);*u=s;*v=e;}
 }
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){
  int ii=(i+1)%3,jj=(j+1)%3;
  double3 x=a[ii]-a[i],y=b[jj]-b[j],z=b[j]-a[i],n=cross(x,y);
  double det=dot(n,n);
  double s=dot(cross(z,y),n),t=dot(cross(z,x),n);
  if(s<=0. || t<=0. || s>=det || t>=det)continue;
  s/=det;t/=det;
  double3 delta=s*x-t*y-z;
  if(dot(delta,delta)<best){
   best=dot(delta,delta);
   double3 r=0.,q=0.;
   r[i]=1.-s;r[ii]=s;q[j]=1.-t;q[jj]=t;
   *u=r;*v=q;
  }
 }
}
#endif

#ifdef GAP_AUDIT
// A fixed separating axis at the middle bounds the separation for a linear step.
// Any inconclusive interval is flagged, never assumed collision-free.
__kernel void paint(__global double *out,__global const double *points,
 __global const int *faces,__global const double4 *spheres,int4 dims){
 int f=get_global_id(0),t=get_global_id(1),t1=min(t+1,dims.y-1);
 int3 ids=vload3(f,faces);
 __global const double *x=points+3*t*dims.z,*y=points+3*t1*dims.z;
 double3 a=vload3(ids.x,x),b=vload3(ids.y,x),c=vload3(ids.z,x);
 double3 u=vload3(ids.x,y),v=vload3(ids.y,y),w=vload3(ids.z,y);
 double best=INFINITY,lower=INFINITY;int hit=-1;
 for(int i=0;i<dims.w;i++){
  double4 p=spheres[t*dims.w+i],q=spheres[t1*dims.w+i];
  double3 A=a-p.xyz,B=b-p.xyz,C=c-p.xyz,U=u-q.xyz,V=v-q.xyz,W=w-q.xyz;
  double3 lo=fmin(fmin(A,B),fmin(C,fmin(U,fmin(V,W))));
  double3 hi=fmax(fmax(A,B),fmax(C,fmax(U,fmax(V,W))));
  double bound=length(fmax(fmax(lo,-hi),0.))-p.w;
  if(bound>=best && bound>=lower)continue;
  double3 r=weights((double3)0.,A,B,C);
  double dist=length(r.x*A+r.y*B+r.z*C)-p.w;
  if(dist<best){best=dist;hit=i;}
  if(bound<lower){
   double3 m=(A+U)*.5,n=(B+V)*.5,l=(C+W)*.5;
   r=weights((double3)0.,m,n,l);
   double3 h=normalize(r.x*m+r.y*n+r.z*l);
   double start=fmin(dot(A,h),fmin(dot(B,h),dot(C,h)));
   double end=fmin(dot(U,h),fmin(dot(V,h),dot(W,h)));
   lower=fmin(lower,fmax(bound,fmin(start,end)-p.w));
  }
 }
 int off=3*(t*dims.x+f);
 out[off]=best;out[off+1]=hit;out[off+2]=lower;
}
#else

__kernel void paint(__global double4 *state, __global const int *layout,
 __global const double4 *control, __global const int2 *edges,
 __global const double *alpha,__global const double *rest,__global const int *span,
 __global const double *k,__global const int *ring,__global const double *wind,
#ifdef MOVING
 __global const int *triangles,__global const int *offsets,__global const double4 *objects,
#endif
 int4 dims){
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
#ifdef MOVING
   // Inelastic normal projection, with relative tangential motion limited by Coulomb friction.
   // Revisit contacts after the final structural sweep. Corrections enter the next velocity.
   if(pass==cycles-1){
    int count=(int)k[12];
#ifndef MESH_CONTACT
    __global const double4 *now=objects+(t+1)*count;
#endif
    for(int g=0;g<(int)k[11];g++){
     for(int i=offsets[g]+id;i<offsets[g+1];i+=stride){
      int3 f=vload3(i,triangles);
      double4 a=p[f.x],b=p[f.y],c=p[f.z];
      double3 inv=(double3)(a.w,b.w,c.w);
      if(!any(inv>0.))continue;
      double3 lo=fmin(a.xyz,fmin(b.xyz,c.xyz)),hi=fmax(a.xyz,fmax(b.xyz,c.xyz));
      for(int j=0;j<count;j++){
#ifdef MESH_CONTACT
       __global const double4 *obj=objects+3*((t+1)*count+j);
       double3 y[3]={obj[0].xyz,obj[1].xyz,obj[2].xyz};
       double3 lower=fmin(y[0],fmin(y[1],y[2])),upper=fmax(y[0],fmax(y[1],y[2]));
       double3 box=fmax(fmax(lo-upper,lower-hi),0.);
       double radius=k[9];
       if(dot(box,box)>=radius*radius)continue;
       double3 x[3]={a.xyz,b.xyz,c.xyz};
       double3 u=0.,v=0.;
       closest_pair(x,y,&u,&v);
       double3 gap=blend3(x,u)-blend3(y,v);
       obj-=3*count;
       double3 prior=v.x*obj[0].xyz+v.y*obj[1].xyz+v.z*obj[2].xyz;
#else
       double4 q=now[j];
       double radius=q.w+k[9];
       double3 box=fmax(fmax(lo-q.xyz,q.xyz-hi),0.);
       if(dot(box,box)>=radius*radius)continue;
       double3 u=weights(q.xyz,a.xyz,b.xyz,c.xyz);
       double3 gap=u.x*a.xyz+u.y*b.xyz+u.z*c.xyz-q.xyz;
       double3 prior=now[j-count].xyz;
#endif
       double d=length(gap),mass=dot(u*u,inv);
       if(d>=radius || mass==0.)continue;
       double3 old=u.x*last[f.x].xyz+u.y*last[f.y].xyz+u.z*last[f.z].xyz-prior;
       double3 normal=d>0.?gap/d:normalize(old);
       double3 slip=gap-old;
       slip-=dot(slip,normal)*normal;
       double3 shift=((radius-d)*normal-slip*fmin(1.,k[10]*(radius-d)/(length(slip)+1.e-16)))/mass;
       a.xyz+=u.x*inv.x*shift;b.xyz+=u.y*inv.y*shift;c.xyz+=u.z*inv.z*shift;
       lo=fmin(a.xyz,fmin(b.xyz,c.xyz));hi=fmax(a.xyz,fmax(b.xyz,c.xyz));
      }
      p[f.x]=a;p[f.y]=b;p[f.z]=c;
     }
     SYNC;
    }
   }
#endif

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
#endif
