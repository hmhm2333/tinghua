#pragma OPENCL EXTENSION cl_khr_fp64 : enable

inline double det(double2 a, double2 b) { return a.x*b.y - a.y*b.x; }

// Linear motion in a shared chart. Keep both roots in case a moving
// boundary crosses the same point twice within a single exposure.
__kernel void paint(__global double4 *out, __global const double2 *point,
                    __global const double2 *edge, int4 dims) {
    int i = get_global_id(0), j = get_global_id(1);
    int k = j*dims.z + i/dims.w, m = j*dims.w + i%dims.w;
    out += 2*(j*dims.x + i);
    double2 p = point[k], q = point[k+dims.z];
    double2 a = edge[2*m] - p, b = edge[2*m+1] - p;
    double2 u = edge[2*(m+dims.w)] - q - a, v = edge[2*(m+dims.w)+1] - q - b;
    double2 h = b-a, s = v-u;
    double t = clamp(-dot(h,s)/fmax(dot(s,s),1e-28), 0., 1.);
    if (length(h+s*t) < 1e-9) {
        out[0] = (double4)(t,0.,0.,-2.);
        return;
    }
    if (any(fmin(fmin(a,b),fmin(a+u,b+v)) > 1e-10) ||
        any(fmax(fmax(a,b),fmax(a+u,b+v)) < -1e-10)) return;

    double A = det(u,v), B = det(a,v)+det(u,b), C = det(a,b);
    double tol = 1e-12*(fabs(A)+fabs(B)+fabs(C)+1.);
    double roots[2];
    int n = 0, tangent = 0;
    if (fabs(A) <= tol) {
        if (fabs(B) > tol) roots[n++] = -C/B;
        else if (fabs(C) <= tol) out[0] = (double4)(0.,0.,0.,-1.);
    } else {
        double D = B*B-4*A*C, eps = 1e-13*(B*B+fabs(4*A*C)+1.);
        if (D < -eps) return;
        if (D <= eps) {
            tangent = 1;
            roots[n++] = -.5*B/A;
        } else {
            double x = -.5*(B+copysign(sqrt(D),B));
            roots[n++] = x/A;
            roots[n++] = C/x;
        }
    }
    for (int l=0; l<n; ++l) {
        double z = roots[l];
        if (z < -1e-10 || z > 1.+1e-10) continue;
        z = clamp(z, 0., 1.);
        double2 e = h+z*s;
        double r = -dot(a+z*u,e)/dot(e,e);
        if (r < -1e-9 || r > 1.+1e-9) continue;
        double slope = 2*A*z+B;
        int uncertain = tangent || fabs(slope)<tol*10 || z<1e-10 ||
                        z>1.-1e-10 || r<1e-9 || r>1.-1e-9;
        out[l] = (double4)(z,r,length(e),uncertain ? -1. : (slope>0 ? 1. : 2.));
    }
}
