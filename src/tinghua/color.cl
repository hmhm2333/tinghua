// One work item owns one pixel. Candidates are in original pen and path order.
// Keep the reference brush's double geometry and single-precision contact mask.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

inline double texture(int pen, float4 sample, float2 paper, global const float *fibers) {
    float r = sample.y, pressure = sample.z, track = sample.w;
    float tooth = paper.x, drift = paper.y;
    // OpenCL float division may be approximate. Round once after double division.
    if (pen == 1) {
        volatile double loss = (double)(.08f*track)/r;
        return clamp(.72f + .28f*pressure + .13f*tooth - (float)loss, 0.f, 1.f);
    }
    volatile double strand = (double)track/(.47f + .026f*r);
    float f = (float)strand + .85f*tooth + 1.9f*drift;
    f = clamp(f, 0.f, 63.f);
    int i = min((int)f, 62);
    double load = (double)fibers[i] + (f-i)*((double)fibers[i+1] - fibers[i]);
    return clamp((double)(.17f + .61f*pressure) + 1.09*(load-.4)
                        + (double)(.83f*tooth) + (double)(.38f*drift), 0., 1.);
}

kernel void paint(global ushort *paper, global const double4 *ends,
                  global const int *owner, global const uint4 *paints,
                  global const float *opacity, global const int *ranges,
                  global const int *order, global const float2 *grain,
                  global const float *fibers, int4 box) {
    int x = get_global_id(0), y = get_global_id(1);
    int idx = y*box.x + x;
    int tile = (y/16)*((box.x+15)/16) + x/16;
    int end = ranges[tile+1], j = ranges[tile];
    if (j == end) return;
    double px = x+box.z+.5, py = y+box.w+.5;
    uint3 old = convert_uint3(vload3(idx, paper));
    while (j < end) {
        int id = owner[order[j]];
        uint4 color = paints[id];
        int pen = color.w;
        float best = pen ? -.5f : 0.f;
        float4 sample = (float4)(0.f);
        do {
            int n = order[j++];
            double4 a = ends[2*n], b = ends[2*n+1];
            double reach = fmax(a.z,b.z)+.5;
            // Rank side-nib contacts even when a better candidate has zero
            // edge coverage. Match the CPU's integer segment bounds.
            if (px+.5 <= a.x-reach || px-.5 >= b.x+reach ||
                py+.5 <= fmin(a.y,b.y)-reach || py-.5 >= fmax(a.y,b.y)+reach) continue;
            double u=px-a.x, v=py-a.y, dx=b.x-a.x, dy=b.y-a.y, dr=b.z-a.z;
            if (pen == 1) {
                double uu=.8*u-.6*v, dd=.8*dx-.6*dy;
                v=2.4*(.6*u+.8*v); dy=2.4*(.6*dx+.8*dy); u=uu; dx=dd;
            }
            double k=dx*dx+dy*dy-dr*dr;
            double t=k<=0 ? (double)(dr>0) : clamp((u*dx+v*dy+a.z*dr)/k,0.,1.);
            double radius=a.z+t*dr, ex=u-t*dx, ey=v-t*dy;
            double dist=sqrt(ex*ex+ey*ey), depth=radius-dist;
            double edge=fmin(depth+.5,1.)-fmax(depth+.5-2.*radius,0.);
            if (pen == 1) {
                double q=ey/fmax(dist,.001), scale=sqrt(1.+4.76*(q*q));
                edge=clamp(depth/scale+.5,0.,1.)-fmax(.5-(dist+radius)/scale,0.);
                depth/=2.4;
            }
            double weight=pen ? depth : edge;
            if (weight>best) {
                best=(float)weight;
                if (pen) {
                    double track=fabs(u*dy-v*dx)/fmax(sqrt(dx*dx+dy*dy),1.e-9);
                    sample=convert_float4((double4)(edge,radius,a.w+t*(b.w-a.w),track));
                }
            }
        } while (j<end && owner[order[j]]==id);
        if (pen && best<=-.5f) continue;
        float alpha=pen ? sample.x*texture(pen,sample,grain[idx],fibers) : best;
        uint amount=convert_uint_rte(alpha*opacity[id]);
        old=(old*(255u-amount) + color.xyz*amount+127u)/255u;
    }
    vstore3(convert_ushort3(old),idx,paper);
}
