    if (tool==19) {
        // Xuan. Follow the normal of each moving contact, even through a return.
        // tips = two radii, ink charge, separation. strength = pressure, roll,
        // tool, seeded travel. Keep the longitudinal integral stable as the
        // underlying path is sampled more closely.
        float4 face=tips[at];
        float press=pq.x, roll=pq.y, charge=face.z, split=face.w;
        float2 axis=ab/len, center=.5f*(line.xy+line.zw);
        float2 normal=(float2)(axis.y,-axis.x);
        float2 radii=max((float2)(.45f),face.xy*(.74f+.31f*press));
        float reach=fmax(radii.x,radii.y)*1.32f;
        float depth=1.05f+(.128f-.083f*split)*reach;
        float2 pad=reach*fabs(normal)+(.5f*len+depth+.18f*reach)*fabs(axis)+1.f;
        int x0=max(left,(int)floor(center.x-pad.x)), x1=min(left+width-1,(int)ceil(center.x+pad.x));
        int y0=max(top,(int)floor(center.y-pad.y)), y1=min(top+height-1,(int)ceil(center.y+pad.y));
        for(int y=y0;y<=y1;y++) for(int x=x0+lane;x<=x1;x+=LANES){
            float2 offset=(float2)(x+.5f,y+.5f)-center;
            float v=dot(offset,normal), u=dot(offset,axis)-.18f*roll*v;
            if(fabs(u)>depth+.5f*len) continue;
            float t=v/(v>0.f?radii.y:radii.x);
            if(fabs(t)>1.3f) continue;
            float footprint=smoothstep(-depth,depth,u+.5f*len)-smoothstep(-depth,depth,u-.5f*len);
            float travel=pq.w+u;
            float h=tooth[y*W+x];
            // The belly follows the paper. The bundles travel with the brush,
            // fanning out under pressure and coming together when lifted.
            float drift=lobe(travel*.018f,t*2.1f,3311);
            float hair=t+.13f*drift+.09f*roll;
            float bundle=lobe(hair*9.f,travel*.009f,1327)
                        +.57f*lobe(hair*24.f,travel*.023f,5189);
            float facing=t*roll;
            float edge=1.f-fabs(t)+.055f*h+.16f*drift+.13f*split*bundle;
            float rim=smoothstep(-.04f,clamp(.29f-.24f*facing,.05f,.54f),edge);
            float contact=.5f+.26f*press-.78f*split+.14f*facing+bundle+.12f*h;
            float skip=mix(1.f,smoothstep(-.11f,.11f,contact),smoothstep(0.f,.82f,split));
            float load=clamp(1.f+.92f*facing-.25f*fabs(roll)-.19f*t*t,.075f,1.8f);
            float toothLoad=clamp(1.f+.15f*h+.32f*bundle,.22f,1.57f);
            float mass=4.1f*press*press*charge*footprint*rim*skip*load*toothLoad;
            if(mass>.00000762f)
                atomic_add(&plane[(x-left)+(y-top)*width],convert_uint_rte(mass*65536.f));
        }
        return;
    }
