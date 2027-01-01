// Seoraksan winter study. Reimplementation of the depth-based camera and effects.
// g++ -O3 -std=c++17 -fopenmp src/render.cpp -o build/render
// Inputs: 1920x1080 RGB24, 216x122 normalized inverse depth (little-endian f32).
// Output: raw RGB24 on stdout. Audio, fade, text and watermark are added later.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr int SW=1920, SH=1080, NX=216, NY=122, FPS=60, LENGTH=450, BAND=16;
constexpr float PI=3.141592654f, FOCAL=0.84f*SW;
struct RGB { uint8_t r,g,b; };
static_assert(sizeof(RGB)==3 && sizeof(float)==4);
struct Point { float x,y,z; };
struct Vertex { float x,y,iz,uiz,viz; }; // screen x,y, reciprocal z and attributes / z
struct Triangle { int a,b,c; };
struct Particle { float x,y,z,vx,vy,phase,radius,alpha; };
struct Highlight { Point p; float time, duration, size; };

float clip(float q){ return std::clamp(q,0.f,1.f); }
float mix(float a,float b,float k){ return a+(b-a)*k; }
float square(float a){ return a*a; }
float smooth(float a,float b,float x){
    float k=clip((x-a)/(b-a));
    return k*k*(3.f-2.f*k);
}
uint8_t channel(float x){ return uint8_t(std::clamp(x+0.5f,0.f,255.f)); }
RGB tint(RGB a,float k,RGB b){
    return {channel(mix(a.r,b.r,k)),channel(mix(a.g,b.g,k)),channel(mix(a.b,b.b,k))};
}

template<class T> std::vector<T> load(const char* path,int n){
    std::ifstream input(path,std::ios::binary);
    std::vector<T> data(n);
    if(!input.read(reinterpret_cast<char*>(data.data()),n*sizeof(T)) || input.peek()!=EOF)
        throw std::runtime_error(std::string("Missing or incorrectly sized input: ")+path);
    return data;
}

// The image plane is at a fixed focal length. In walk mode the only varying
// extrinsic is the Z coordinate. A scenic pan rotates about the nodal point.
struct Camera {
    int w,h;
    float c,s,cp,sp,forward,f;
    Camera(int w,int h,float distance,float yaw,float pitch,float phase) : w(w),h(h),
        c(std::cos(yaw*phase)),s(std::sin(yaw*phase)),cp(std::cos(pitch*phase)),
        sp(std::sin(pitch*phase)),forward(distance) {
        // Keep the field of view constant throughout a shot, including both ends.
        float ax=std::abs(yaw),ay=std::abs(pitch);
        float overscan=1.012f+std::max(1.22f*ax+.23f*ay,1.90f*ay+.35f*ax);
        f=FOCAL*overscan*w/SW;
    }
    Vertex project(Point p,float u=0,float v=0) const {
        float z=p.z-forward;
        // Screen Y increases downwards. Positive yaw looks right, positive pitch up.
        float rz=s*p.x+c*z;
        float iz=1.f/(cp*rz-sp*p.y);
        return {(w-1)*.5f+f*(c*p.x-s*z)*iz,(h-1)*.5f+f*(cp*p.y+sp*rz)*iz,iz,u*iz,v*iz};
    }
};
Point world(float u,float v,float z){
    return {(u-(SW-1)*.5f)*z/FOCAL,(v-(SH-1)*.5f)*z/FOCAL,z};
}

// Small, seeded noise tile. Sampling in advected coordinates keeps motion
// continuous across frames and makes random-access decoding deterministic.
struct Noise {
    std::array<float,256*256> field;
    Noise(){
        std::mt19937 rng(3313);
        for(float& v:field) v=2.f*(rng()/4294967296.f)-1.f;
    }
    float operator()(float x,float y) const {
        int i=int(std::floor(x)),j=int(std::floor(y));
        float a=x-i,b=y-j;
        auto at=[&](int u,int v){return field[(u&255)+256*(v&255)];};
        return mix(mix(at(i,j),at(i+1,j),a),mix(at(i,j+1),at(i+1,j+1),a),b);
    }
};

struct Renderer {
    const int shot,w,h;
    const float wind;
    std::vector<RGB> source,output;
    std::vector<float> depth,zbuf;
    std::vector<Point> points;
    std::vector<Vertex> screen;
    std::vector<std::vector<Triangle>> bands;
    std::vector<Particle> snow;
    std::vector<Highlight> glints;
    Noise noise;
    std::mt19937 rng;
    float random(){return rng()/4294967296.f;}

    Renderer(const char* image,const char* map,int id,int width,int height,float amount,float wind)
        : shot(id),w(width),h(height),wind(wind),source(load<RGB>(image,SW*SH)),output(w*h),
          depth(load<float>(map,NX*NY)),zbuf(w*h),points(NX*NY),screen(NX*NY),
          bands((h+BAND-1)/BAND),rng(7919+id) {
        for(auto& band:bands) band.reserve(2400);
        for(int i=0;i<NX*NY;++i){
            if(!std::isfinite(depth[i])) throw std::runtime_error("Non-finite depth");
            depth[i]=.03f+.97f*clip(depth[i]);
            points[i]=world((i%NX)*float(SW-1)/(NX-1),(i/NX)*float(SH-1)/(NY-1),1.f/depth[i]);
        }
        if(shot==20) {
            // Highlight a few sunlit crystal tips, never the blue mountain behind.
            for(int trial=0;trial<5000 && glints.size()<65;++trial){
                int u=int(random()*(SW-1)),v=int(random()*(SH-1));
                auto col=source[u+v*SW];
                if(col.r<221 || col.g<204 || col.r<col.b) continue;
                float x=u*float(NX-1)/(SW-1), y=v*float(NY-1)/(SH-1);
                int j=int(x)+int(y)*NX;
                float d=mix(mix(depth[j],depth[j+1],x-int(x)),
                            mix(depth[j+NX],depth[j+NX+1],x-int(x)),y-int(y));
                glints.push_back({world(u,v,1.f/d),7.5f*random(),.13f+.23f*random(),3.f+5.f*random()});
            }
        }
        for(int i=0;i<int(800*amount);++i){
            float z=.55f+6.5f*square(random());
            snow.push_back({random()-.5f,random()-.5f,z,wind*(.045f+.069f*random()),
                .085f+.102f*random(),2.f*PI*random(),.00055f+.0012f*random(),.24f+.44f*random()});
        }
    }

    RGB sample(float u,float v) const {
        u=std::clamp(u,0.f,SW-1.001f); v=std::clamp(v,0.f,SH-1.001f);
        int x=int(u),y=int(v);
        const auto *p=source.data()+y*SW+x;
        float a=u-x,b=v-y;
        const auto q=[&](float l,float r,float l2,float r2) {
            return uint8_t(mix(mix(l,r,a),mix(l2,r2,a),b)+.5f);
        };
        return {q(p->r,p[1].r,p[SW].r,p[SW+1].r),q(p->g,p[1].g,p[SW].g,p[SW+1].g),
                q(p->b,p[1].b,p[SW].b,p[SW+1].b)};
    }

    // Masks are expressed on the plate, not on the output frame, so the banks
    // and ice stay fixed in the world as the camera advances or rotates.
    RGB water(float u,float v,float t) const {
        RGB col=sample(u,v);
        if(shot==4 && v>830.f && u>1160.f){
            float left=v<920 ? 1180.f+(v-830.f)*1.65f :
                        (v<987 ? 1329.f-(v-920.f)*1.3f : 1377.f);
            float right=v<870 ? 1295.f+(v-830.f)*5.5f :
                        (v<925 ? 1495.f : 1560.f+2.8f*(v-925.f));
            float m=smooth(830,857,v)*smooth(left,left+30,u)*smooth(right,right-34,u)
                    *smooth(13,47,float(col.g)-col.r)*smooth(194,135,col.r);
            if(m>0){
                float n=noise((u-105*t)*.023f,(v-49*t)*.132f);
                float fine=noise((u-70*t)*.057f,(v-36*t)*.29f);
                RGB moving=sample(u+4.3f*n,v+1.4f*fine);
                return tint(col,.92f*m,tint(moving,clip(.086f*n+.058f*fine),{213,251,254}));
            }
        }
        if(shot==6 && std::abs(u-962.f)<158.f && v<1050.f){
            float m=smooth(153,39,std::abs(u-962.f))*smooth(1050,1008,v);
            // Falling streaks with two speeds and different turbulence scales.
            float travel=v-655.f*t;
            float n=noise(u*.048f,travel*.022f);
            float fine=noise(u*.23f,(v-889.f*t)*.054f);
            float foam=clip(.29f+.44f*n+.26f*fine);
            RGB moving=sample(u+6.f*n+2.f*fine,v+13.f*n+5.f*fine);
            col=tint(col,.83f*m,tint(moving,foam*.32f,{246,250,255}));
        }
        if(shot==6 && v>967.f && std::abs(u-968.f)<553.f){
            float d=std::abs(u-968.f);
            float m=smooth(967.f+.18f*d,1040.f+.039f*d,v)*smooth(550,138,d);
            float n=noise((u-968.f)*.018f,(v-85*t+d*.14f)*.06f);
            float r=noise((d-122*t)*.026f,(v-62*t)*.25f);
            RGB ring=sample(u+n*4.f,v+2.9f*r);
            col=tint(col,m,tint(ring,clip(.26f*n+.16f*r+.14f),{246,250,255}));
        }
        return col;
    }

    // One tile owns each scanline. Binning triangles into horizontal bands
    // permits parallel rasterization with no z-buffer races or atomic writes.
    void bin(int a,int b,int c){
        float y1=screen[a].y,y2=screen[b].y,y3=screen[c].y;
        int first=std::max(0,int(std::ceil(std::min({y1,y2,y3})-.001f)));
        int last=std::min(h-1,int(std::floor(std::max({y1,y2,y3})+.001f)));
        if(first>last) return;
        for(int j=first/BAND;j<=last/BAND;++j) bands[j].push_back({a,b,c});
    }
    template<bool movingWater>
    void raster(Triangle indices,int y0,int y1,float t){
        const auto &a=screen[indices.a], &b=screen[indices.b], &c=screen[indices.c];
        float dx1=b.x-a.x, dy1=b.y-a.y, dx2=c.x-a.x, dy2=c.y-a.y;
        float det=dx1*dy2-dx2*dy1;
        if(std::abs(det)<1.e-7f) return;
        int x0=std::max(0,int(std::ceil(std::min({a.x,b.x,c.x})-.001f)));
        int x1=std::min(w-1,int(std::floor(std::max({a.x,b.x,c.x})+.001f)));
        y0=std::max(y0,int(std::ceil(std::min({a.y,b.y,c.y})-.001f)));
        y1=std::min(y1,int(std::floor(std::max({a.y,b.y,c.y})+.001f)));
        float inv=1.f/det, bs=dy2*inv, cs=-dy1*inv;
        for(int y=y0;y<=y1;++y){
            float by=-(y-a.y)*dx2*inv,cy=(y-a.y)*dx1*inv;
            for(int x=x0;x<=x1;++x){
                float wb=bs*(x-a.x)+by,wc=cs*(x-a.x)+cy,wa=1.f-wb-wc;
                if(wb<-.00001f || wc<-.00001f || wa<-.00001f) continue;
                float iz=wa*a.iz+wb*b.iz+wc*c.iz;
                int k=y*w+x;
                if(iz<=zbuf[k]) continue;
                zbuf[k]=iz;
                float z=1.f/iz;
                float u=(wa*a.uiz+wb*b.uiz+wc*c.uiz)*z;
                float v=(wa*a.viz+wb*b.viz+wc*c.viz)*z;
                output[k]=movingWater ? water(u,v,t) : sample(u,v);
            }
        }
    }

    // A soft elliptical footprint models defocus and the motion of a flake
    // during exposure. Test every covered pixel against the terrain depth.
    void atmosphere(const Camera &camera,float t) {
        for(const auto &p:snow){
            float sx=1.64f*p.z, sy=1.02f*p.z;
            float x=std::remainder(p.x*sx+t*p.vx+.016f*std::sin(p.phase+t*1.9f),sx);
            float y=std::remainder(p.y*sy+t*p.vy,sy);
            auto q=camera.project({x,y,p.z});
            float r=std::max(.72f,camera.f*q.iz*p.radius);
            float tail=.0048f*camera.f*q.iz;
            float rx=r+std::abs(p.vx)*tail, ry=r+p.vy*tail;
            int x0=std::max(0,int(std::ceil(q.x-rx))),x1=std::min(w-1,int(q.x+rx));
            int y0=std::max(0,int(std::ceil(q.y-ry))),y1=std::min(h-1,int(q.y+ry));
            float alpha=p.alpha*(.79f+.16f*std::sin(p.phase+2.f*t))*std::min(1.f,1.5f*q.iz);
            for(int j=y0;j<=y1;++j) for(int i=x0;i<=x1;++i){
                int k=j*w+i;
                if(zbuf[k]>=q.iz) continue;
                float d=square((i-q.x)/rx)+square((j-q.y)/ry);
                if(d<1) output[k]=tint(output[k],alpha*square(1-d),{246,250,255});
            }
        }
        for(auto &g:glints){
            float a=1.f-square((t-g.time)/g.duration);
            if(a<=0) continue;
            auto q=camera.project(g.p);
            float r=std::max(1.f,g.size*w/SW);
            for(int j=std::max(0,int(q.y-r));j<=std::min(h-1,int(q.y+r));++j)
            for(int i=std::max(0,int(q.x-r));i<=std::min(w-1,int(q.x+r));++i){
                int k=j*w+i;
                if(zbuf[k]>q.iz*1.012f) continue;
                float d=square((i-q.x)/r)+square((j-q.y)/r);
                if(d<1) output[k]=tint(output[k],.72f*a*a*std::exp(-4*d),{255,252,234});
            }
        }
    }

    void frame(int frameIndex,float travel,float yaw,float pitch){
        float u=frameIndex/float(LENGTH-1), t=frameIndex/float(FPS);
        Camera cam(w,h,travel*u,yaw,pitch,u-.5f);
        for(auto& band:bands) band.clear();
        for(int i=0;i<NX*NY;++i)
            screen[i]=cam.project(points[i],(i%NX)*float(SW-1)/(NX-1),(i/NX)*float(SH-1)/(NY-1));
        for(int y=0;y<NY-1;++y) for(int x=0;x<NX-1;++x){
            int a=y*NX+x;
            bin(a,a+1,a+NX); bin(a+1,a+NX+1,a+NX);
        }
        #pragma omp parallel for schedule(static)
        for(int j=0;j<int(bands.size());++j){
            int y0=j*BAND,y1=std::min(h,(j+1)*BAND)-1;
            std::fill(zbuf.begin()+y0*w,zbuf.begin()+(y1+1)*w,0.f);
            if(shot==4 || shot==6) for(auto tri:bands[j]) raster<true>(tri,y0,y1,t);
            else for(auto tri:bands[j]) raster<false>(tri,y0,y1,t);
            // Numerical fallback for a point lying exactly on a degenerate edge.
            for(int y=y0;y<=y1;++y) for(int x=0;x<w;++x){
                if(zbuf[y*w+x]==0) output[y*w+x]=sample((x+.5f)*SW/w-.5f,(y+.5f)*SH/h-.5f);
            }
        }
        atmosphere(cam,t);
        if(std::fwrite(output.data(),sizeof(RGB),output.size(),stdout)!=output.size())
            throw std::runtime_error("Could not write RGB24 frame");
    }
};
}

int main(int argc,char** argv){
    try {
        if(argc<12 || argc>14)
            throw std::runtime_error("Usage: render plate.rgb depth.f32 shot walk|pan travel yaw_deg snow wind width height frames [start_frame [pitch_deg]]");
        int id=std::stoi(argv[3]),w=std::stoi(argv[9]),h=std::stoi(argv[10]);
        int frames=std::stoi(argv[11]),start=argc>=13?std::stoi(argv[12]):0;
        float pitch=argc==14?std::stof(argv[13]):0.f;
        std::string kind=argv[4];
        float travel=std::stof(argv[5]), yaw=std::stof(argv[6]);
        float snow=std::stof(argv[7]), wind=std::stof(argv[8]);
        if((kind!="walk" && kind!="pan") || id<0 || id>=24 || w<16 || h<9 || w>7680 || h>4320 ||
           frames<1 || start<0 || start>=LENGTH || frames>LENGTH-start ||
           !(travel>=0 && travel<=.35f && std::abs(yaw)<=10 && std::abs(pitch)<=10 && snow>=0 && snow<=10 && std::abs(wind)<=5))
            throw std::runtime_error("Invalid scene, camera, resolution or frame range");
        #ifdef _OPENMP
        omp_set_num_threads(std::min(omp_get_max_threads(),8));
        #endif
        #ifdef _WIN32
        _setmode(_fileno(stdout),_O_BINARY);
        #endif
        Renderer renderer(argv[1],argv[2],id,w,h,snow,wind);
        for(int n=start;n<start+frames;++n)
            renderer.frame(n,kind=="walk"?travel:0.f,kind=="pan"?yaw*PI/180.f:0.f,kind=="pan"?pitch*PI/180.f:0.f);
        if(std::fflush(stdout)) throw std::runtime_error("Output stream flush failed");
        return 0;
    } catch(const std::exception &error){
        std::cerr<<"render: "<<error.what()<<'\n';
        return 1;
    }
}
