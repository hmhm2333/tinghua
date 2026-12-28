// A local wash retains a contact core. Only the mobile fraction spreads.
// Q16 wash deposits and the sum of sixteen taps fit in a uint.
kernel void paint(global uint *out, global const uint *src, int4 dims) {
    int x=get_global_id(0), y=get_global_id(1);
    int w=dims.x, h=dims.y, step=dims.z;
    uint sum=0;
    for(int v=-1; v<=1; ++v) {
        int j=y+v*step;
        if(j<0 || j>=h) continue;
        for(int u=-1; u<=1; ++u) {
            int i=x+u*step;
            if(i>=0 && i<w) sum+=src[j*w+i]*(uint)((u?1:2)*(v?1:2));
        }
    }
    out[y*w+x]=(sum+8)/16;
}
