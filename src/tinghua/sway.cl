// One short chain per launch. Fixed point radians, angular speed per second.
// The solver updates all speeds before advancing any angle.
__kernel void paint(__global long *state, __global const long *events, int4 shape) {
    const int n = (int)events[0], steps = (int)events[1], merge = (int)events[2];
    long q[32], v[32];
    for (int i=0;i<n;i++) { q[i]=state[i]; v[i]=state[n+i]; }
    int k=4;
    for (int t=0;t<=steps;t++) {
        if (t>0) {
            for (int i=0;i<n;i++) {
                long lap=q[max(0,i-1)]+q[min(n-1,i+1)]-2*q[i];
                v[i]+=(-1150*q[i]-63*v[i]+400*lap)/19200;
            }
            for (int i=0;i<n;i++) q[i]+=v[i]/192;
        }
        while (k<events[3] && events[k]==t) {
            v[events[k+1]]+=events[k+2];
            k+=3;
        }
        if (t==merge) {
            long x=0,y=0;
            for (int i=0;i<n;i++) { x+=q[i]; y+=v[i]; }
            for (int i=0;i<n;i++) { q[i]=x/n; v[i]=y/n; }
        }
    }
    for (int i=0;i<n;i++) {state[i]=q[i];state[n+i]=v[i];}
}
