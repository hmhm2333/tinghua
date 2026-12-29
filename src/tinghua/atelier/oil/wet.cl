// 每一笔紧跟原生 deposit。在设备上保留未干颜色和等效膏层高度，依次换色、压刀和取光。
inline int address(int x,int y){return clamp(y,0,H-1)*W+clamp(x,0,W-1);}
kernel void begin_sheet(global const float *base, global float4 *oil){
 int i=get_global_id(0);float3 c=vload3(i,base);oil[i]=(float4)(c,0.f);
}
kernel void carry(global const int *q,global float4 *oil,int left,int top,int width,int cr,int cg,int cb,int depth,int thickness,int squeeze,int fill,int wipe){
 int j=get_global_id(0);
 if(!q[j])return;
 int x=left+j%width,y=top+j/width,i=y*W+x;
 float m=convert_float(q[j])/65536.f;
 float4 u=oil[i];
 float3 rgb=(float3)(cr,cg,cb)/1000000.f;
 float alpha=1.f-exp(-m*(float)depth*.0001f);
 float press=(float)squeeze*.0001f;
 float take=fill?clamp(.335f-.22f*m,.018f,.32f):0.f;
 float3 col=mix(u.xyz,rgb,alpha*(1.f-take));
 if(fill)col+=rgb*(clamp(m-1.28f,-.78f,1.28f)*alpha)*(float3)(.137f,.115f,.079f);
 // 刀腹再过会削低旧峰。宽笔铺底有色，窄笔折向有脊。
 float carry=(float)thickness*.001f*(1.25f-.42f*press)*log(1.f+1.4f*m);
 float bed=u.w*(1.f-alpha*(float)wipe*.0001f);
 oil[i]=(float4)(clamp(col,0.f,1.f),bed+carry);
}
inline float ztap(global const float4 *oil,int x,int y){return oil[address(x,y)].w;}
inline float smooth_z(global const float4 *oil,int x,int y){
 return (.4f*ztap(oil,x,y)+.15f*(ztap(oil,x-1,y)+ztap(oil,x+1,y)+ztap(oil,x,y-1)+ztap(oil,x,y+1)));
}
kernel void raking(global const int *q,global const float4 *oil,global float *wet,int left,int top,int width,int fill){
 int j=get_global_id(0),px=j%width,py=j/width;
 int x=left+px,y=top+py,i=y*W+x;
 if(!q[j] && (!fill||px<7||py<10||!(q[j-2*width-1]||q[j-4*width-3]||q[j-7*width-5]||q[j-10*width-7])))return;
 float dx=.39f*(smooth_z(oil,x+1,y)-smooth_z(oil,x-1,y))+.055f*(smooth_z(oil,x+2,y)-smooth_z(oil,x-2,y));
 float dy=.39f*(smooth_z(oil,x,y+1)-smooth_z(oil,x,y-1))+.055f*(smooth_z(oil,x,y+2)-smooth_z(oil,x,y-2));
 float inv=rsqrt(1.f+dx*dx+dy*dy),tilt=.56f*dx+.74f*dy;
 float d=fmax(0.f,(.46f+tilt)*inv);
 float sheen=pown(clamp((.85f+.568f*tilt)*inv,0.f,1.f),28);
 float here=smooth_z(oil,x,y);
 float shadow=fmax(fmax(smooth_z(oil,x-1,y-2)-1.1f,smooth_z(oil,x-3,y-4)-2.48f),
                   fmax(smooth_z(oil,x-5,y-7)-4.35f,smooth_z(oil,x-7,y-10)-6.35f));
 float lit=1.f-clamp((shadow-here)*.168f,0.f,.61f);
 float3 rgb=oil[i].xyz*(.365f+1.38f*d)+fmax(0.f,sheen-.011f)*.092f*(float3)(1.f,.866f,.62f);
 vstore3(clamp(rgb*lit,0.f,1.f),i,wet);
}

// A partial stroke is a trial on the exact pre-stroke paint and lit image.
kernel void save_region(global const float4 *oil,global const float *wet,
                        global float4 *before,global float *patch,int left,int top,int width){
 int j=get_global_id(0),i=(top+j/width)*W+left+j%width;
 before[j]=oil[i];
 vstore3(vload3(i,wet),j,patch);
}
// The table stores inclusive lower bounds. No device pow() or rounding.
inline uchar srgb8(float x,global const float *thresholds){
 int code=0;
 for(int bit=128;bit;bit>>=1){
   int candidate=code+bit;
   if(x>=thresholds[candidate-1])code=candidate;
 }
 return (uchar)code;
}
kernel void read_region(global float4 *oil,global float *wet,global const float4 *before,
                        global const float *saved,global const float *thresholds,global uchar *out,
                        int left,int top,int width,int restore){
 int j=get_global_id(0),i=(top+j/width)*W+left+j%width;
 float3 shown=vload3(i,wet);
 if(restore){
   oil[i]=before[j];
   vstore3(vload3(j,saved),i,wet);
 }
 vstore3((uchar3)(srgb8(shown.x,thresholds),srgb8(shown.y,thresholds),
                  srgb8(shown.z,thresholds)),j,out);
}
