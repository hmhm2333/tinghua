#pragma OPENCL EXTENSION cl_khr_fp64 : enable
// All admissible breakpoints of a single fitted piecewise ballistic path.
// One work item per path. Coefficients are shared for common exposure times.
__kernel void paint(__global double *out, __global const double *k,
      __global const double *series, __global const double *basis,
      __global const double2 *bounds, int4 dims){
  int i=get_global_id(0),K=dims.z;
  double best=INFINITY;
  int place=7*i;
  for(int j=0;j<dims.w;j++){
      double b[5]={0.,0.,0.,0.,0.};
      for(int a=0;a<5;a++)
          for(int h=0;h<K;h++) b[a]+=basis[(j*5+a)*K+h]*series[i*K+h];
      if(b[0]<=0.||b[4]>=0.)continue;
      double t=-b[3]/b[4];
      double2 box=bounds[j];
      if(t<box.x-1e-10||t>box.y+1e-10)continue;
      double v=2*b[0]*t+b[1];
      if(v<=0.||v+b[4]>=0.)continue;
      double err=0.;
      for(int h=0;h<K;h++){
         double u=k[h],diff=(b[0]*u+b[1])*u+b[2]+b[4]*fmax(0.,u-t)-series[i*K+h];
         err+=diff*diff;
      }
      if(err<best){
         best=err;
         out[place]=t;
         for(int a=0;a<5;a++)out[place+1+a]=b[a];
      }
  }
  out[place+6]=best;
}
