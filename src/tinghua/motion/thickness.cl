#pragma OPENCL EXTENSION cl_khr_fp64 : enable
inline double3 unit3(double3 n){return n/fmax(length(n),1.e-20);}
inline double cost(double3 a,double3 ns[4]){
 double score=1.;
 for(int i=0;i<4;i++)score=fmin(score,dot(a,ns[i]));
 return score;
}
inline void candidate(double3 a,double3 ns[4],double *score,double3 *axis){
 a=unit3(a);double s=cost(a,ns);
 if(s>*score){*score=s;*axis=a;}
}
inline double3 segment(double3 x,double3 d){
 return x-clamp(dot(x,d)/fmax(1.e-28,dot(d,d)),0.,1.)*d;
}
inline double3 closer(double3 a, double3 b){
 return dot(a,a)<dot(b,b)?a:b;
}
inline double3 separation(double3 p,double3 a,double3 b,double3 c){
 double3 e=b-a,f=c-a,t=p-a,n=cross(e,f);
 double det=dot(n,n),s=dot(cross(t,f),n),u=dot(cross(e,t),n);
 if(det>1.e-24 && s>=0. && u>=0. && s+u<=det)
   return n*(dot(t,n)/det);
 return closer(closer(segment(t,e),segment(t,f)),segment(p-b,c-b));
}
// Four one-sided tangent pairs, each regular grid cell contributes one normal.
__kernel void paint(__global double *out,__global const double *mid,
 __global const double *axis,__global const int *tri,__global const double *params,int4 dims){
 int i=get_global_id(0),t=get_global_id(1),m=dims.x,c=dims.z,nt=dims.w;
 int id=t*m+i, j=i%c;
 __global const double *p=mid+t*m*3;
 double3 v=vload3(i,p),d=vload3(id,axis);
 double3 h[2],k[2],ns[4];
 h[0]=vload3(i-j+(j+1)%c,p)-v;
 h[1]=v-vload3(i-j+(j+c-1)%c,p);
 // A cut edge has only one adjacent cell. Never join opposite rims by proximity.
 if(params[1]==0.){
   if(j==0)h[1]=h[0];
   if(j==c-1)h[0]=h[1];
 }
 k[0]=(i+c<m)?vload3(i+c,p)-v:v-vload3(i-c,p);
 k[1]=(i>=c)?v-vload3(i-c,p):k[0];
 double3 nsum=0.;
 for(int a=0;a<4;a++){
  ns[a]=params[2]*unit3(cross(h[a/2],k[a%2]));
  nsum+=ns[a];
 }
 double3 best=unit3(nsum);
 double score=cost(best,ns);
 for(int a=0;a<4;a++)for(int b=0;b<a;b++){
  candidate(ns[a]+ns[b],ns,&score,&best);
  for(int l=0;l<b;l++){
   double3 tmp=cross(ns[a]-ns[b],ns[a]-ns[l]);
   candidate(tmp,ns,&score,&best);candidate(-tmp,ns,&score,&best);
  }
 }
 double len=length(d);
 double3 init=unit3(d);
 double raw=cost(init,ns);
 // Local clearance proxy. Excluding incident triangles is essential.
 double dist2=INFINITY;
 for(int a=0;a<nt;a++){
  int3 ids=vload3(a,tri);
  if(any(ids==i))continue;
  double3 x=vload3(ids.x,p),y=vload3(ids.y,p),z=vload3(ids.z,p);
  double3 delta=fmax(fmax(fmin(fmin(x,y),z)-v,v-fmax(fmax(x,y),z)),(double3)0.);
  if(dot(delta,delta)>=dist2)continue;
  double3 sep=separation(v,x,y,z);
  double q=dot(sep,sep);
  // On a smooth patch proximity in its tangent plane is not a thickness
  // limit. Measure the normal reach of the nearest point (|s|^2 / |s.n|).
  // Blend back to Euclidean clearance when the normal cone is wide.
  if(q>0. && score>M_SQRT1_2){
    double normal=fabs(dot(sep,best));
    double reach=fmax(normal,sqrt(q)*sqrt(fmax(0.,2.*(1.-score*score))));
    q=reach>0.? q*(q/(reach*reach)):INFINITY;
  }
  dist2=fmin(dist2,q);
 }
 double dist=sqrt(dist2), cap=params[0];
 double s=fmin(1.,cap*dist/len);
 double weight=1.-smoothstep(.2,.85,raw/fmax(score,1.e-16));
 // A tilted director and a narrow feasible cone are independent risks.
 weight*=1.-smoothstep(0.,M_SQRT1_2,fmin(dot(init,best),raw*M_SQRT2));

 double3 result=unit3(mix(init,best,weight));
 vstore3(weight==0. && s==1. ? d : result*(s*len),0,out+id*8);
 out[id*8+3]=s;out[id*8+4]=dist;out[id*8+5]=score;out[id*8+6]=raw;out[id*8+7]=weight;
}
