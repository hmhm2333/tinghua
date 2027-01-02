// Native acceleration for the 2D production benchmark. Windows x86-64 AVX2.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <atomic>
#define API extern "C" __declspec(dllexport)
using i64=long long;
using u8=unsigned char;
struct V {double x,y;
  V operator+(V b)const{return {x+b.x,y+b.y};}
  V operator-(V b)const{return {x-b.x,y-b.y};}
  V operator*(double x1)const{return {x*x1,y*x1};}
  V operator*(V b)const{return {x*b.x-y*b.y,x*b.y+y*b.x};}
  double sq()const{return x*x+y*y;}
  V conj()const{return {x,-y};}
  V unit()const{return *this*(1./std::max(std::sqrt(sq()),1.e-10));}
};
template<class F> struct Batch {
 int n; F& f; std::atomic<int> counter{0};
 static void CALLBACK run(PTP_CALLBACK_INSTANCE,void* ctx,PTP_WORK){
    auto& b=*static_cast<Batch*>(ctx);
    for(;;){int ix=b.counter.fetch_add(1,std::memory_order_relaxed);if(ix>=b.n)return;b.f(ix);}
 }
};
template<class F> int batch(int n,F f){
 Batch<F> b{n,f};
 auto proc=Batch<F>::run;
 auto work=CreateThreadpoolWork(proc,&b,nullptr);
 if(!work)return -1;
 for(int i=0;i<std::min(8,n-1);++i)SubmitThreadpoolWork(work);
 proc(nullptr,&b,nullptr);
 WaitForThreadpoolWorkCallbacks(work,FALSE);
 CloseThreadpoolWork(work);
 return 0;
}
using D=__m256d;
static inline D load(const double* x){return _mm256_loadu_pd(x);}
static inline D splat(double a){return _mm256_set1_pd(a);}
static inline D abs4(D x){return _mm256_andnot_pd(splat(-0.),x);}
static inline D range4(int i,int j,const double* x,const double* y){
 D a=load(x+j)-splat(x[i]),b=load(y+j)-splat(y[i]);
 return _mm256_sqrt_pd(a*a+b*b);
}
API int compat(int k,int n,const double* x,const double* y,u8* out,double tol){
 // The two tests use the original strict thresholds. Each worker owns a
 // row block; only the upper triangle is computed. The Welford statistic
 // is monotone, so subsequent poses cannot revive eliminated candidates.
 double lim=k*(tol*1.6)*(tol*1.6);
 return batch((n+7)/8,[=](int block){
  for(int i=block*8;i<std::min(block*8+8,n);++i){
   u8* line=out+i*n;int j=i+1;
   for(;j+4<=n;j+=4){
    D d0=range4(i,j,x,y);
    int bits=15;
    if(tol==0){
     bits=_mm256_movemask_pd(_mm256_cmp_pd(d0,splat(1e-6),_CMP_GT_OQ));
     for(int a=1;a<k && bits;++a){
       D d=range4(i,j,x+a*n,y+a*n);
       bits&=_mm256_movemask_pd(_mm256_cmp_pd(abs4(d-d0),splat(2e-7),_CMP_LT_OQ));
     }
    }else{
     D m=d0,q=splat(0.);
     for(int a=1;a<k;++a){
       D d=range4(i,j,x+a*n,y+a*n);
       D diff=d-m;m=m+diff/splat(a+1.);q=q+diff*(d-m);
       bits=_mm256_movemask_pd(_mm256_cmp_pd(q,splat(lim),_CMP_LT_OQ));
       if(!bits)break;
     }
    }
    for(int t=0;t<4;t++)if(bits&(1<<t))line[j+t]=out[(j+t)*n+i]=1;
   }
   for(;j<n;++j){
    double d0=0,q=0,m=0;bool pass=true;
    for(int a=0;a<k;++a){
      int p=i+a*n,v=j+a*n;double dx=x[p]-x[v],dy=y[p]-y[v],d=std::sqrt(dx*dx+dy*dy);
      if(tol==0){
       if(!a)d0=d;
       if(d0<=1.e-6||std::abs(d-d0)>=2.e-7){pass=false;break;}
      }else{
       double dif=d-m;m+=dif/(a+1);q+=dif*(d-m);
       if(q>=lim){pass=false;break;}
      }
    }
    if(pass)line[j]=out[j*n+i]=1;
   }
  }
 });
}
API int refine(int k,int n,const V* z,const u8* alive,i64* idx,int count,V* r,double tol){
 if(k>32)return -1;
 V c[32],local[32];
 // Local alignment of the accepted indices, followed by testing the
 // complete cloud in the aligned frame. Preserve all five iterations.
 for(int loop=0;loop<5;++loop){
  for(int a=0;a<k;++a){
   V sum{};for(int j=0;j<count;++j)sum=sum+z[a*n+idx[j]];
   c[a]=sum*(1./count);
  }
  V rot[32]{};
  for(int j=0;j<count;++j){
   int b=idx[j];V sum{};
   for(int a=0;a<k;++a)sum=sum+(z[a*n+b]-c[a])*r[a].conj();
   V s=sum.conj()*(1./k);
   for(int a=0;a<k;++a)rot[a]=rot[a]+(z[a*n+b]-c[a])*s;
  }
  for(int a=0;a<k;++a)r[a]=rot[a].unit();
  count=0;
  for(int b=0;b<n;++b)if(alive[b]){
   V mean{};
   V first=(z[b]-c[0])*r[0].conj();
   V other=(z[n+b]-c[1])*r[1].conj();
   if((first-other).sq()>2.01*k*tol*tol)continue;
   for(int a=0;a<k;++a){local[a]=(z[a*n+b]-c[a])*r[a].conj();mean=mean+local[a];}
   mean=mean*(1./k);
   double q=0;
   for(int a=0;a<k;++a)q+=(local[a]-mean).sq();
   if(q<k*tol*tol)idx[count++]=b;
  }
  if(count<5)break;
 }
 return count;
}
API int remove_points(int n,u8* m,i64* degree,int count,const i64* parts){
 for(int p=0;p<count;p++){
   int i=parts[p];
   for(int j=0;j<n;j++)if(m[i*n+j]){
    --degree[j];m[i*n+j]=m[j*n+i]=0;
   }
   degree[i]=0;
 }
 return 0;
}
API int lift(int n,int count,const int* order,const int* parent,const u8* known,double* a){
 constexpr double tau=6.2831853071795864769;
 for(int t=1;t<count;t++){
   int v=order[t],p=parent[v];
   if(v<0||p<0||v>=n||p>=n)return -1;
   if(!known[v])a[v]+=tau*std::nearbyint((a[p]-a[v])/tau);
 }
 return 0;
}

static inline D madd(D a,D b,D c){return _mm256_fmadd_pd(a,b,c);}
static inline void trig(D x,D& c,D& s){
 // Nearest multiple of pi, split into its double and residual. Taylor
 // series on [-pi/2,pi/2] with final terms below floating point precision.
 D h=_mm256_round_pd(x*splat(.31830988618379067154),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
 D sign=_mm256_castsi256_pd(_mm256_slli_epi64(_mm256_castpd_si256(h+splat(6755399441055744.)),63));
 x=madd(h,splat(-3.14159265358979323846),x);
 x=madd(h,splat(-1.2246467991473532e-16),x);
 D t=x*x;
 c=splat(-1./1124000727777607680000.);
 s=splat(1./51090942171709440000.);
 c=madd(c,t,splat(1./2432902008176640000.));s=madd(s,t,splat(-1./121645100408832000.));
 c=madd(c,t,splat(-1./6402373705728000.));s=madd(s,t,splat(1./355687428096000.));
 c=madd(c,t,splat(1./20922789888000.));s=madd(s,t,splat(-1./1307674368000.));
 c=madd(c,t,splat(-1./87178291200.));s=madd(s,t,splat(1./6227020800.));
 c=madd(c,t,splat(1./479001600.));s=madd(s,t,splat(-1./39916800.));
 c=madd(c,t,splat(-1./3628800.));s=madd(s,t,splat(1./362880.));
 c=madd(c,t,splat(1./40320.));s=madd(s,t,splat(-1./5040.));
 c=madd(c,t,splat(-1./720.));s=madd(s,t,splat(1./120.));
 c=madd(c,t,splat(1./24.));s=madd(s,t,splat(-1./6.));
 c=madd(c,t,splat(-.5));s=madd(s,t,splat(1.));
 c=_mm256_xor_pd(madd(c,t,splat(1.)),sign);s=_mm256_xor_pd(x*s,sign);
}
API int transport(int n,int m,int intervals,const int* i,const int* j,const u8* pen,
 const V* d,const double* mag,const double* strength,const double* rot,const double* ratio,
 const int* cut,const double* ease,V* rhs,V* grad){
 constexpr double tau=6.2831853071795864769;
 return batch(intervals,[=](int r){
  const auto* z=d+r*m;const auto* theta=rot+n*r;
  for(int e=0;e<m;e+=4){
   double a[4],b[4],da[4],db[4],arc[4],angle[4],mid[4],spread[4],u[4],v[4],mix[4];
   for(int h=0;h<4;++h){
    int t=std::min(e+h,m-1);
    double aa=theta[i[t]],bb=theta[j[t]];
    mid[h]=.5*(aa+bb);
    double w=std::min(std::abs(aa-bb),1.6);
    spread[h]=w*w;
    auto p=z[t],q=z[m+t];
    a[h]=p.x;b[h]=p.y;da[h]=q.x;db[h]=q.y;
    auto turn=q*p.conj();
    double dd=std::atan2(turn.y,turn.x);
    arc[h]=dd+tau*std::nearbyint((mid[h]-dd)/tau);
    angle[h]=std::atan2(p.y,p.x);
    u[h]=mag[r*m+t];v[h]=mag[r*m+t+m];mix[h]=std::min(1.,ratio[t]/.075);
   }
   D c,s;trig(load(mid),c,s);
   D tx=load(da)*c+load(db)*s,ty=load(db)*c-load(da)*s;
   for(int ix=cut[r];ix<cut[r+1];++ix){
    D g=splat(ease[ix]),f=splat(1.)-g;
    D len=load(u)*f+load(v)*g,curve=splat(1.)+(g*f*load(spread))/splat(24.);
    D c1,s1,c2,s2;
    trig(load(angle)+g*load(arc),c1,s1);
    trig(g*load(mid),c2,s2);
    D x=c1*len*curve,y=s1*len*curve;
    D vx=f*load(a)+g*tx,vy=f*load(b)+g*ty;
    D lx=c2*vx-s2*vy,ly=c2*vy+s2*vx;
    double xx[4],yy[4];
    _mm256_storeu_pd(xx,x+load(mix)*(lx-x));_mm256_storeu_pd(yy,y+load(mix)*(ly-y));
    V* row=rhs+n*ix;
    for(int h=0;h<4 && e+h<m;++h){
     int t=e+h;V goal{xx[h],yy[h]};
     V contribution=goal*strength[t];
     row[i[t]]=row[i[t]]-contribution;
     row[j[t]]=row[j[t]]+contribution;
     if(pen[t])grad[ix*n+j[t]]=goal;
    }
   }
  }
 });
}

API int clouds(int k,int n,const V* z,double tol,u8* m,u8* alive,i64* degree,
               i64* work,i64* indices,i64* cuts,V* spins,const double* pw){
 V r[32];
 if(k>32)return -1;
 int ng=0,total=0;cuts[0]=0;
 for(;;){
  int i=0;
  for(int b=1;b<n;b++)if(degree[b]>degree[i])i=b;
  if(degree[i]<6)break;
  double best=0;int j=0;
  for(int b=0;b<n;b++)if(m[i*n+b]){
   auto d=z[b]-z[i];
   double v=pw[degree[b]]*std::sqrt(d.sq());
   if(v>best){j=b;best=v;}
  }

  work[0]=i;work[1]=j;int num=2;
  for(int b=0;b<n;b++)if(m[i*n+b]&&m[j*n+b])work[num++]=b;
  for(int a=0;a<k;a++)r[a]=(z[a*n+i]-z[a*n+j]).unit();
  num=refine(k,n,z,alive,work,num,r,tol*1.20);
  if(num>=6){
   if(total+num>n)return -1;
   for(int a=0;a<k;a++)spins[ng*k+a]=r[a]*r[0].conj();
   for(int b=0;b<num;++b)indices[total++]=work[b];
   cuts[++ng]=total;
  }else{
   work[0]=i;num=1;
  }
  remove_points(n,m,degree,num,work);
  for(int b=0;b<num;b++)alive[work[b]]=0;
 }
 return ng;
}
// Multi-RHS forward/backward substitution with SuperLU's CSC factors.
// Parallelism is across groups of full, independent right hand sides.
API int solve_many(int n,int cols,const int* pr,const int* pc,const int* lp,const int* li,const double* lv,
 const int* up,const int* ui,const double* uv,const double* b,double* out,double* mem){
 constexpr int block=16;
 return batch((cols+block-1)/block,[=](int id){
    double* x=mem+block*n*id;
    int offset=block*id,w=std::min(block,cols-offset);
    for(int i=0;i<n;i++){
       auto dst=x+pr[i]*block;
       for(int t=0;t<w;t++)dst[t]=b[i*cols+offset+t];
       for(int t=w;t<block;t++)dst[t]=0;
    }
    for(int i=0;i<n;i++){
       auto row=x+i*block;
       for(int q=lp[i]+1;q<lp[i+1];q++){
          double* __restrict dest=x+li[q]*block;
          for(int a=0;a<block;a++)dest[a]-=lv[q]*row[a];
       }
    }
    for(int i=n;i-->0;){
       auto row=x+i*block;
       int diag=up[i+1]-1;
       for(int a=0;a<block;a++)row[a]/=uv[diag];
       for(int q=up[i];q<diag;q++){
          double* __restrict dest=x+ui[q]*block;
          for(int a=0;a<block;a++)dest[a]-=uv[q]*row[a];
       }
    }
    for(int i=0;i<n;i++)for(int a=0;a<w;a++)out[i*cols+offset+a]=x[pc[i]*block+a];
 });
}

static int head(int* p,int a){
 while(a!=p[a]){p[a]=p[p[a]];a=p[a];}
 return a;
}
// Costs arrive in lexicographic CSR order. Break exact ties as stable
// argsort does. An existing root->fixed edge absorbs the extra COO vote.
API int tree_angles(int n,int m,int count,int root,const int* i,const int* j,
 const u8* fixed,double* costs,double* angles,int* mem){
 std::atomic<int> error{0};
 int ret=batch(count,[=,&error](int it){
  int* list=mem+(m+10*n)*it;
  int* p=list+m;int* first=p+n;int* adj=first+n;int* link=adj+2*n;
  int* parent=link+2*n;int* queue=parent+n;int* merged=queue+n;
  double* cost=costs+it*m;
  double* phi=angles+it*n;
  for(int a=0;a<n;a++){p[a]=a;first[a]=-1;merged[a]=0;}
  int edges=0;
  auto add=[&](int a,int b){
    int aa=head(p,a),bb=head(p,b);
    if(aa==bb)return;
    p[aa]=bb;
    adj[edges]=b;link[edges]=first[a];first[a]=edges++;
    adj[edges]=a;link[edges]=first[b];first[b]=edges++;
  };
  for(int e=0;e<m;++e){
   list[e]=e;
   if(i[e]==root && fixed[j[e]]){cost[e]+=1.e-12;merged[j[e]]=1;}
  }
  for(int a=0;a<n;a++)if(fixed[a]&&!merged[a])add(root,a);
  std::sort(list,list+m,[=](int a,int b){
    return cost[a]<cost[b] || (cost[a]==cost[b] && a<b);
  });
  for(int e=0;e<m&&edges<2*n-2;e++)add(i[list[e]],j[list[e]]);
  if(edges!=2*n-2){error=-1;return;}
  int used=1;queue[0]=root;parent[root]=-1;
  for(int t=0;t<used;t++){
   int a=queue[t];
   for(int k=first[a];k!=-1;k=link[k]){
     int b=adj[k];if(b==parent[a])continue;
     queue[used++]=b;parent[b]=a;
   }
  }
  if(lift(n,used,queue,parent,fixed,phi)<0)error=-1;
 });
 return ret?ret:error.load();
}

API int select_rigid(int n,int k,int i,const V* z,const V* u,i64* ids){
 int count=0;
 for(int b=0;b<n;++b){
   auto ref=z[b]-z[i];
   bool ok=true;
   for(int a=0;a<k;++a)if((z[a*n+b]-z[a*n+i]-u[a]*ref).sq()>=4.e-7*4.e-7){ok=false;break;}
   if(ok)ids[count++]=b;
 }
 return count;
}

// Sorted endpoints guarantee lower row IDs first, then upper row IDs.
// Reserve one position for the diagonal between the two ranges.
API int laplace(int n,int m,const int* i,const int* j,const double* w,
 const double* pin,int* start,int* col,double* val,int* next){
 for(int t=0;t<n;t++)start[t+1]=1;
 for(int e=0;e<m;e++){++start[i[e]+1];++start[j[e]+1];}
 start[0]=0;
 for(int t=0;t<n;t++){start[t+1]+=start[t];next[t]=start[t];}
 for(int e=0;e<m;e++){
  int a=i[e],b=j[e];
  int slot=next[b]++;
  col[slot]=a;val[slot]=-w[e];
 }
 for(int t=0;t<n;t++)col[next[t]++]=t;
 for(int e=0;e<m;e++){
  int a=i[e],b=j[e];
  int slot=next[a]++;
  col[slot]=b;val[slot]=-w[e];
 }
 for(int t=0;t<n;t++){
  double d=0;int diag=-1;
  for(int p=start[t];p<start[t+1];p++){
   if(col[p]==t)diag=p;
   else d-=val[p];
  }
  if(diag<0)return -1;
  val[diag]=d+pin[t];
 }
 return 0;
}

API int guides(int n,int intervals,const V* z,const V* center,const double* angle,
 const double* swing,const double* radius,const double* theta,const double* trust,
 const double* anchor,const int* cut,const double* ease,V* rhs){
 return batch(intervals,[=](int r){
  for(int b=0;b<n;b+=4){
   double x[4],y[4],X[4],Y[4],t[4],a[4],g[4],m[4],M[4],w[4];
   for(int h=0;h<4;h++){
      int j=std::min(n-1,b+h),p=j+n*r;
      x[h]=z[p].x;y[h]=z[p].y;X[h]=z[p+n].x;Y[h]=z[p+n].y;
      t[h]=theta[p];a[h]=angle[p];g[h]=swing[p];
      m[h]=radius[p];M[h]=radius[p+n];w[h]=trust[j];
   }
   D c,s;trig(load(t),c,s);
   D tx=load(X)*c+load(Y)*s,ty=load(Y)*c-load(X)*s;
   for(int ix=cut[r];ix<cut[r+1];ix++){
    D f=splat(ease[ix]),p=splat(1.)-f;
    D c1,s1,c2,s2;trig(f*load(t),c1,s1);trig(load(a)+f*load(g),c2,s2);
    D dist=p*load(m)+f*load(M);
    D vx=p*load(x)+f*tx,vy=p*load(y)+f*ty;
    D cx=splat(center[ix].x),cy=splat(center[ix].y);
    D lx=cx+(c1*vx-s1*vy),ly=cy+(c1*vy+s1*vx);
    double xx[4],yy[4];
    _mm256_storeu_pd(xx,lx+load(w)*((cx+c2*dist)-lx));
    _mm256_storeu_pd(yy,ly+load(w)*((cy+s2*dist)-ly));
    for(int h=0;h<4&&b+h<n;h++){
     auto& dest=rhs[ix*n+b+h];dest=dest+V{xx[h],yy[h]}*anchor[b+h];
    }
   }
  }
 });
}
