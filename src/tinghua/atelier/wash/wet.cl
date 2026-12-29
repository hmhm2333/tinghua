// Liquid steps apply to deposited pigment on the new sheet, before the next stroke.
kernel void fibres(global float *tooth,global float4 *f){
 int i=get_global_id(0);float x=i%W,y=i/W;
 float u=lobe(x*.009f,y*.012f,90003)+.65f*lobe(x*.046f,y*.032f,7112)+.31f*lobe(x*.142f,y*.181f,128);
 float v=lobe(x*.012f,y*.009f,51233)+.73f*lobe(x*.034f,y*.05f,714)+.41f*lobe(x*.21f,y*.119f,5924);
 float g=lobe(x*.054f,y*.052f,212)+.6f*lobe(x*.187f,y*.18f,7662)+.22f*tooth[i];
 f[i]=(float4)(u,v,g,tooth[i]);
}
kernel void blank(global float4 *C,global float4 *f){
 int i=get_global_id(0);
 float4 a=f[i];float p=2.65f*a.w+3.1f*a.z+3.5f*a.x;
 C[i]=(float4)(248.f+p,244.f+p,232.f+p,0.f);
}
inline float at(global float *A,int x,int y){
 return A[clamp(y,0,H-1)*W+clamp(x,0,W-1)];
}
kernel void spread(global float *src,global float *out,global float4 *fib,global float4 *sheet,int l,int top,int wide,int step,int radius){
 int j=get_global_id(0),x=l+j%wide,y=top+j/wide,i=y*W+x;
 float4 a=fib[i];float wet=sheet[i].w;
 float d=.001f*radius*(.76f+.46f*wet);
 float g=clamp(1.f+.43f*a.z+.2f*a.w,.46f,1.53f);
 int r=max(1,(int)(step*g+.45f));
 int k=max(1,(int)(r*.78f+.5f));
 int u=x+(int)rint(a.x*r*.86f),v=y+(int)rint(a.y*r*.89f);
 float q=at(src,u,v)*.2f;
 q+=.126f*(at(src,u-r,v)+at(src,u+r,v)+at(src,u,v-k)+at(src,u,v+k));
 q+=.074f*(at(src,u-r,v-k)+at(src,u+r,v+k)+at(src,u+r,v-k)+at(src,u-r,v+k));
 out[i]=mix(src[i],q,clamp(d*1.07f,.02f,1.f));
}
kernel void applyink(global float4 *sheet,global float4 *fib,global float *raw,global float *wetmask,int l,int top,int wide,int rgb,int opacity,int radius,
                     global uchar *display,int commit){
 int j=get_global_id(0),i=(j/wide+top)*W+l+j%wide;
 float4 p=sheet[i],a=fib[i];
 float w=clamp(radius*.00165f,0.f,1.f);
 float b=raw[i],z=radius==0?b:wetmask[i];
 float mass=mix(b,z,.94f*w);
 if(mass<.0003f)return;
 float edge=exp(-fabs(z-.18f)*14.f);
 float g=clamp(1.f+(.09f+.12f*w)*a.z+.038f*a.w,.42f,1.65f);
 float val=opacity*.001f*mass*g*(1.f+.29f*edge*w+.12f*a.x*w);
 float amount=1.f-exp(-val);
 float3 color=convert_float3((int3)((rgb>>16)&255,(rgb>>8)&255,rgb&255));
 color*=1.f-.17f*edge*w;
 color+=a.w*1.66f+a.z*3.6f;
 float3 dst=mix(p.xyz,color,amount);
 // A trial mark changes only the RGB view. The next wash still sees the original moisture.
 if(commit) sheet[i]=(float4)(dst,clamp(p.w+w*mass*.63f,0.f,1.f));
 else vstore3(convert_uchar3_sat_rte(dst),i,display);
}
kernel void prep(global uint *q,global float *A,int l,int top,int wide){
 int j=get_global_id(0),i=(j/wide+top)*W+l+j%wide;
 A[i]=fmin(2.f,convert_float(q[i])*(1.f/262144.f));q[i]=0;
}
kernel void clearall(global float *a,global float *b,global float *c,int l,int top,int wide){
 int j=get_global_id(0),i=(j/wide+top)*W+l+j%wide;
 a[i]=0;b[i]=0;c[i]=0;
}
kernel void view(global float4 *sheet,global uchar *result){
 int i=get_global_id(0);vstore3(convert_uchar3_sat_rte(sheet[i].xyz),i,result);
}
