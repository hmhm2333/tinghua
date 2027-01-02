// Span-parallel, 4 points per AVX2 packet, two real accumulators.
// ABI uses raw C-order host buffers. No input-dependent cache.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <new>

#define API extern "C" __declspec(dllexport)
using D = __m256d;
using I = __m256i;
static inline D bcast(double x) { return _mm256_set1_pd(x); }
static inline I vec64(int64_t x) { return _mm256_set1_epi64x(x); }
static inline D mad(D a, D b, D c) { return _mm256_fmadd_pd(a,b,c); }

// d >= 1e-28, finite. m = d * 2^-e near 1; q=(m-1)/(m+1).
// Half of ln(m) is atanh(q). The polynomial is derived by reducing
// sum_i X^i/(2i+3), i=0..28, mod shifted Chebyshev T7 on [0,.029438].
static inline D half_log(D d) {
    I u=_mm256_add_epi64(_mm256_castpd_si256(d),vec64(0x95f619980c433LL));
    I mi=_mm256_add_epi64(_mm256_and_si256(u,vec64(0xfffffffffffffLL)),
                          vec64(0x3fe6a09e667f3bcdLL));
    D m=_mm256_castsi256_pd(mi);
    I ei=_mm256_or_si256(_mm256_srli_epi64(u,52),vec64(0x4330000000000000LL));
    D e=_mm256_castsi256_pd(ei)-bcast(4503599627371519.0);
    D q=(m-bcast(1.))/(m+bcast(1.));
    D x=q*q;
    D p=mad(x,bcast(0.07308242099183301),bcast(0.07665859404140035));
    p=mad(x,p,bcast(0.09091444604633298));
    p=mad(x,p,bcast(0.11111105566821042));
    p=mad(x,p,bcast(0.14285714312991274));
    p=mad(x,p,bcast(0.19999999999949744));
    p=mad(x,p,bcast(0.3333333333333335));
    return mad(e,bcast(0x1.62e42fefa39efp-2),mad(x*q,p,q));
}

// Exposed for independent synthetic validation of the approximation.
API void checklog(const double* in, double* out, int n) {
    for (int i=0; i+4<=n; i+=4)
        _mm256_storeu_pd(out+i,half_log(_mm256_loadu_pd(in+i)));
}

struct Batch {
    const double* xy;
    const int32_t* labels;
    const double* weights;
    const double* params;
    double* out;
    int n,count,grain;
    alignas(64) volatile LONG ticket;
};

static inline void packet(const double* in, double* out, const double* p,
                          const double* w, int k) {
    D a=_mm256_loadu_pd(in);
    D b=_mm256_loadu_pd(in+4);
    D x=(_mm256_unpacklo_pd(a,b)-bcast(p[0]))/bcast(p[6]);
    D y=(_mm256_unpackhi_pd(a,b)-bcast(p[1]))/bcast(p[6]);
    const double* affine=w+4LL*k;
    D vx=mad(y,bcast(affine[8+2]),mad(x,bcast(affine[4+2]),bcast(affine[2])));
    D vy=mad(y,bcast(affine[8+3]),mad(x,bcast(affine[4+3]),bcast(affine[3])));
    #pragma clang loop unroll(disable)
    for (int j=0;j<k;++j,w+=4) {
        D dx=x-bcast(w[0]),dy=y-bcast(w[1]);
        D d=dx*dx+dy*dy;
        D a=d*half_log(_mm256_max_pd(d,bcast(1.e-28)));
        vx=mad(a,bcast(w[2]),vx);
        vy=mad(a,bcast(w[3]),vy);
    }
    D tx=(bcast(p[4])*x-bcast(p[5])*y)+bcast(p[2])+vx;
    D ty=(bcast(p[5])*x+bcast(p[4])*y)+bcast(p[3])+vy;
    D u=mad(bcast(p[6]),tx,bcast(p[0]));
    D v=mad(bcast(p[6]),ty,bcast(p[1]));
    _mm256_storeu_pd(out,_mm256_unpacklo_pd(u,v));
    _mm256_storeu_pd(out+4,_mm256_unpackhi_pd(u,v));
}

static inline void span(const Batch& q,int i,int stop,int f) {
    auto* w=q.weights+4LL*(q.count+3)*f;
    auto* p=q.params+8LL*f;
    for (;i+4<=stop;i+=4) packet(q.xy+2LL*i,q.out+2LL*i,p,w,q.count);
    if(i<stop) {
        alignas(32) double in[8],out[8];
        for(int h=0;h<4;++h) {
            int j=(i+h<stop)?i+h:i;
            in[2*h]=q.xy[2LL*j];
            in[2*h+1]=q.xy[2LL*j+1];
        }
        packet(in,out,p,w,q.count);
        for(int j=0;j<2*(stop-i);++j) q.out[2LL*i+j]=out[j];
    }
}

static void compute(Batch& q) {
    for (;;) {
        int i=InterlockedExchangeAdd(&q.ticket,q.grain);
        if(i>=q.n) return;
        int stop=(q.n-i<q.grain)?q.n:i+q.grain;
        while(i<stop) {
            int f=q.labels[i];
            int e=stop;
            if(q.labels[stop-1]!=f) {
                e=i+1;
                while(e<stop && q.labels[e]==f) ++e;
            }
            span(q,i,e,f);
            i=e;
        }
    }
}

struct Workers {
    PTP_POOL pool;
    PTP_WORK task;
    Batch q;
};
static VOID CALLBACK work(PTP_CALLBACK_INSTANCE, void* ptr, PTP_WORK) {
    compute(static_cast<Workers*>(ptr)->q);
}
API void dispose(Workers* w) {
    if(w->task) CloseThreadpoolWork(w->task);
    if(w->pool) CloseThreadpool(w->pool);
    w->~Workers();
    _aligned_free(w);
}
API Workers* create(int n) {
    void* memory=_aligned_malloc(sizeof(Workers),64);
    if(!memory) return nullptr;
    Workers* w=::new(memory) Workers;
    w->task=nullptr;
    w->pool=CreateThreadpool(nullptr);
    if(!w->pool) { dispose(w); return nullptr; }
    SetThreadpoolThreadMaximum(w->pool,n);
    if(!SetThreadpoolThreadMinimum(w->pool,n)) { dispose(w); return nullptr; }
    TP_CALLBACK_ENVIRON env;
    InitializeThreadpoolEnvironment(&env);
    SetThreadpoolCallbackPool(&env,w->pool);
    w->task=CreateThreadpoolWork(work,w,&env);
    DestroyThreadpoolEnvironment(&env);
    if(!w->task) { dispose(w); return nullptr; }
    return w;
}
API void evaluate(Workers* w,const double* xy,const int32_t* slot,const double* nodes,
                  const double* params,double* output,int n,int count,int threads,int grain) {
    Batch& q=w->q;
    q.xy=xy; q.labels=slot; q.weights=nodes; q.params=params;
    q.out=output; q.n=n; q.count=count; q.grain=grain;
    q.ticket=0;
    for(int j=1;j<threads;++j) SubmitThreadpoolWork(w->task);
    compute(q);
    if(threads>1) WaitForThreadpoolWorkCallbacks(w->task,FALSE);
    q.xy=q.params=q.weights=nullptr;
    q.labels=nullptr; q.out=nullptr;
}
