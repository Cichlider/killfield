#pragma once
#include "round.hpp"
#include "directions.hpp"

namespace tt::detail {
inline double norm(double d) {
    if constexpr (TT_OPT_LEVEL==0) d=std::fmod(d,360.0);
    // 离散控制下所有调用实参均在 [-360,360]。
    if (d>180.0) d-=360.0;
    else if (d<=-180.0) d+=360.0;
    return d;
}
inline constexpr Point probes[] = {
    {-30.5,-40.5},{-61.0/4,-40.5},{61.0/4,-40.5},{30.5,-40.5},
    {-7.5,(-77.5/16)*11},{7.5,(-77.5/16)*11},
    {-30.5,40.5},{-61.0/4,40.5},{0,40.5},{61.0/4,40.5},{30.5,40.5},
    {-30.5,-27},{-30.5,-13.5},{-30.5,0},{-30.5,13.5},{-30.5,27},
    {30.5,-27},{30.5,-13.5},{30.5,0},{30.5,13.5},{30.5,27}
};
enum Side { all, front, rear };
inline constexpr int first[]={0,0,6}, last[]={21,6,11};
inline Point sincos_pair(double rad) { return {std::cos(rad),std::sin(rad)}; }
struct Angle { Point hull, motion; };
inline int angle_index(double rotation) { return int(rotation*4.0)+720; }
inline Angle angle(double rotation) {
    const int idx=angle_index(rotation);
    return {directions[idx+360],directions[idx]};
}
inline Point motion(double r) {
    if constexpr (TT_OPT_LEVEL>=1) return angle(r).motion;
    return sincos_pair((r-90.0)*deg);
}
inline Point hull(double r) {
    if constexpr (TT_OPT_LEVEL>=1) return angle(r).hull;
    return sincos_pair(r*deg);
}
struct FiveSteps {
    Point sum[1441][3];
    FiveSteps() {
        for(int i=0;i<=1440;++i) for(int turn=-1;turn<=1;++turn) {
            double r=(i-720)*0.25;
            Point total{};
            for(int j=0;j<5;++j) {
                r=norm(r+2.0*turn);
                auto p=motion(r);
                total.x+=p.x; total.y+=p.y;
            }
            sum[i][turn+1]=total;
        }
    }
};
inline Point net_motion(double rot,double turn) {
    static const FiveSteps table;
    return table.sum[angle_index(rot)][int(turn/2.0)+1];
}
struct Footprint {
    Rect bounds[3];
    Point offset[21];
};
struct Footprints {
    Footprint data[16][1441];
    Footprints() {
        for(int id=0;id<16;++id) {
            double scale=id<7 ? 400.0/(id+4.125) : 692.0/(id-7+4.125);
            double s=(0.55/100.0)*scale;
            for(int i=0;i<=1440;++i) {
                auto& f=data[id][i];
                auto [c,sn]=angle((i-720)*0.25).hull;
                for(int j=0;j<21;++j) {
                    auto [lx,ly]=probes[j];
                    f.offset[j]={s*(lx*c-ly*sn),s*(lx*sn+ly*c)};
                }
                for(int side=0;side<3;++side) {
                    auto [x,y]=f.offset[first[side]];
                    Rect b{x,y,x,y};
                    for(int j=first[side]+1;j<last[side];++j) {
                        auto p=f.offset[j];
                        b={std::min(b.x0,p.x),std::min(b.y0,p.y),
                           std::max(b.x1,p.x),std::max(b.y1,p.y)};
                    }
                    f.bounds[side]=b;
                }
            }
        }
    }
};
inline const Footprint& footprint(const Round& r,double rotation) {
    static const Footprints tables;
    return tables.data[r.scale_id][angle_index(rotation)];
}
inline bool intersects(const Rect& a,const Rect& b) {
    return a.x0<=b.x1 && b.x0<=a.x1 && a.y0<=b.y1 && b.y0<=a.y1;
}
template<Side side>
inline bool touches(const Round& r,double x,double y,double rotation) {
    if constexpr (TT_OPT_LEVEL<2) {
        auto [c,sn]=hull(rotation);
        for(int j=first[side];j<last[side];++j) {
            auto [lx,ly]=probes[j];
            if(r.hit(x+r.display_scale*(lx*c-ly*sn),y+r.display_scale*(lx*sn+ly*c))) return true;
        }
    } else {
        const auto& near=r.nearby(x,y);
        if(!near.size) return false;
        const auto& f=footprint(r,rotation);
        const auto& b=f.bounds[side];
        Rect box{x+b.x0,y+b.y0,x+b.x1,y+b.y1};
        for(unsigned k=0;k<near.size;++k) {
            const Rect& wall=r.rects[near.ids[k]];
            if(!intersects(box,wall)) continue;
            // 矩形沿一轴完全覆盖探针，另一轴至少一个极值在墙内。
            if ((wall.y0<=box.y0 && box.y1<=wall.y1 && (box.x0>=wall.x0 || box.x1<=wall.x1)) ||
                (wall.x0<=box.x0 && box.x1<=wall.x1 && (box.y0>=wall.y0 || box.y1<=wall.y1))) return true;
            for(int j=first[side];j<last[side];++j) {
                const double px=x+f.offset[j].x, py=y+f.offset[j].y;
                if(wall.x0<=px && px<=wall.x1 && wall.y0<=py && py<=wall.y1) return true;
            }
        }
    }
    return false;
}
} // namespace tt::detail
