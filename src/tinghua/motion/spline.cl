// One contiguous array of layers. The array index, not ink order, selects the transport.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void paint(__global double2 *out,
                    __global const double2 *inputXY,
                    __global const int *slot,
                    __global const double4 *support,
                    __global const double2 *param,
                    int4 dims) {
    int i=get_global_id(0), f=slot[i], n=dims.z, start=f*(n+3);
    double2 c=param[4*f], shift=param[4*f+1], spin=param[4*f+2];
    double s=param[4*f+3].x;
    double2 point=inputXY[i], z=(point-c)/s;
    double2 value=support[start+n].zw+support[start+n+1].zw*z.x+support[start+n+2].zw*z.y;
    for(int j=0;j<n;++j) {
        double4 node=support[start+j];
        double2 delta=z-node.xy;
        double d=dot(delta,delta);
        value+=.5*d*log(fmax(1.e-28,d))*node.zw;
    }
    double2 turn=(double2)(spin.x*z.x-spin.y*z.y,spin.x*z.y+spin.y*z.x);
    out[i]=c+s*(shift+turn+value);
}
