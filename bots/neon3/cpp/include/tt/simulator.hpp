#pragma once
#include "geometry.hpp"
#include <cstring>
#include <span>
#include <type_traits>

#ifdef TT_V6_DET_MATH
#include "det_hypot.hpp"
#endif

#ifndef TT_FAST_MOTION
#define TT_FAST_MOTION 1
#endif

namespace tt {
enum class Mode { exact, fast };
enum InputBit : std::uint8_t { forward=1, backup=2, turn_left=4, turn_right=8, fire=16 };
using Input = std::uint8_t;
struct Tank {
    double x, y, rotation;
    Input input;
    std::int8_t bullets_fired;
    bool alive, trigger_released, hit_something, wall_sliding, pose_clear;
};
struct Bullet {
    // 这些参考字段在双人离散对战的帧边界恒为以下值。
    static constexpr int deadly=0;
    static constexpr bool removed=false, just_created=false, injected=false;
    double x, y, x_speed, y_speed;
    std::uint32_t id;
    std::int16_t lifetime;
    std::uint8_t owner;
    bool has_bounced;
};
struct State {
    Tank tanks[2];
    Bullet bullets[10];
    std::int64_t tank_fields[2][2];
    std::uint64_t frame, round_start_frame;
    double crate_timer, shake;
    std::uint32_t seed, round_key, round_number, bullet_depth, scores[2], round_shots_fired[2];
    Rng rng;
    std::int16_t end_count, reset_count;
    std::uint8_t bullet_count, alive_count;
    bool frozen;
};
static_assert(std::is_trivial_v<State> && std::is_standard_layout_v<State>);
static_assert(sizeof(Bullet)==40);

enum class Phase { playing, settling, frozen, resetting };
inline Phase phase(const State& s) {
    if(s.frozen) return s.reset_count>0?Phase::resetting:Phase::frozen;
    return s.alive_count<2?Phase::settling:Phase::playing;
}
inline std::span<const Bullet> active_bullets(const State& s) { return {s.bullets,s.bullet_count}; }

enum class Kind : std::uint8_t { new_round, fire, bounce, hit, destroy, expire, round_end };
struct Event {
    std::uint32_t id; // 子弹编号或新回合编号
    Kind kind;
    std::int8_t actor, victim; // round_end 的 actor 为 -1 表示双亡
    bool has_bounced; // 命中记录
};
struct Events {
    Event items[88];
    unsigned size;
    void push(Kind kind, std::uint32_t id=0, int actor=-1, int victim=-1, bool bounced=false) {
        assert(size<std::size(items));
        items[size++]={id,kind,std::int8_t(actor),std::int8_t(victim),bounced};
    }
    const Event* begin() const { return items; }
    const Event* end() const { return items+size; }
};
inline void set_inputs(State& s, Input p0, Input p1) {
    s.tanks[0].input=p0;
    s.tanks[1].input=p1;
}
inline void copy_state(State& to,const State& from) {
    if(&to!=&from) std::memcpy(&to,&from,sizeof(State));
}

namespace detail {
template<Side side=all> inline bool touches(const Round& r,const Tank& t) {
    return touches<side>(r,t.x,t.y,t.rotation);
}
inline bool separate(const Round& r,Tank& t) {
    // 调用方已确认当前姿态撞墙。
    const double x=t.x,y=t.y;
    constexpr double d=0x1.6a09e667f3bcdp-1;
    constexpr Point dirs[]={{1,0},{-1,0},{0,1},{0,-1},{d,d},{d,-d},{-d,d},{-d,-d}};
    for(int ring=1;ring<=5;++ring) {
        double dist=(r.scale/50.0)*ring/5.0;
        for(auto dir:dirs) {
            t.x=x+dir.x*dist;
            t.y=y+dir.y*dist;
            if(!touches(r,t)) return true;
        }
    }
    t.x=x; t.y=y;
    return false;
}
inline int contact(const Round& r,Tank& t,double dx,double dy) {
    const double eps=std::max(1e-9,r.scale*1e-9);
    const bool xb=std::abs(dx)>eps && touches<all>(r,t.x+dx,t.y,t.rotation);
    const bool yb=std::abs(dy)>eps && touches<all>(r,t.x,t.y+dy,t.rotation);
    if(xb==yb) return 0;
    double tx=xb?0.0:dx, ty=yb?0.0:dy;
#ifdef TT_V6_DET_MATH
    double length=tt::det::hypot(dx,dy);
    if(tt::det::hypot(tx,ty)<=eps || length<=eps) return 0;
    double incidence=(xb?std::abs(dx):std::abs(dy))/length;
    double retention=std::clamp(1.0-0.30*incidence,0.70,0.96);
    tx*=retention; ty*=retention;
    t.x+=tx; t.y+=ty;
    return tt::det::hypot(tx,ty)>eps ? (xb?2:1) : 0;
#else
    double length=std::hypot(dx,dy);
    if(std::hypot(tx,ty)<=eps || length<=eps) return 0;
    double incidence=(xb?std::abs(dx):std::abs(dy))/length;
    double retention=std::clamp(1.0-0.30*incidence,0.70,0.96);
    tx*=retention; ty*=retention;
    t.x+=tx; t.y+=ty;
    return std::hypot(tx,ty)>eps ? (xb?2:1) : 0;
#endif
}
inline void align(const Round& r,Tank& t,int axis) {
    double heading=axis==1?90.0:0.0;
    double a=norm(heading-t.rotation), b=norm(norm(heading+180.0)-t.rotation);
    double turn=std::clamp(std::abs(a)<=std::abs(b)?a:b,-2.0,2.0);
    if(std::abs(turn)<1e-9) return;
    double old=t.rotation;
    t.rotation=norm(t.rotation+turn);
    if(touches(r,t)) t.rotation=old;
}
template<Mode mode> inline void move_tank(const Round& r,Tank& t) {
    const auto in=t.input;
    if((in&15) && (TT_OPT_LEVEL<4 || !t.pose_clear) && touches(r,t)) separate(r,t);
    const double x=t.x,y=t.y,rot=t.rotation;
    const double move=((in&forward?r.forward_speed:0.0)-(in&backup?r.backup_speed:0.0))/5.0;
    const double turn=2.0*(int(bool(in&turn_right))-int(bool(in&turn_left)));
    t.hit_something=false;
    t.wall_sliding=false;
    // 零移动、零转角时，重做五次接触分离仍可能改变贴墙姿态。
    if constexpr (TT_OPT_LEVEL>=4) {
        if(move==0 && turn==0 && t.pose_clear) return;
    } else if constexpr (TT_OPT_LEVEL>=2) {
        if(move==0 && turn==0 && !touches(r,t)) return;
    }
    if constexpr(mode==Mode::fast && TT_FAST_MOTION) {
        if(move!=0) {
            auto v=net_motion(t.rotation,turn);
            t.x+=v.x*move; t.y+=v.y*move;
        }
        t.rotation=norm(t.rotation+5.0*turn);
    } else if(TT_OPT_LEVEL>=4 && turn==0) {
        auto v=motion(t.rotation);
        const double dx=v.x*move, dy=v.y*move;
        for(int i=0;i<5;++i) { t.x+=dx; t.y+=dy; }
    } else if(TT_OPT_LEVEL>=4 && move==0) {
        t.rotation=norm(t.rotation+5.0*turn);
    } else {
        for(int i=0;i<5;++i) {
            t.rotation=norm(t.rotation+turn);
            auto v=motion(t.rotation);
            t.x+=v.x*move; t.y+=v.y*move;
        }
    }
    bool blocked=touches(r,t);
    if constexpr(TT_OPT_LEVEL>=4) t.pose_clear=!blocked;
    if(blocked) {
        t.x=x; t.y=y; t.rotation=rot;
        int axis=0;
        for(int i=0;i<5;++i) {
            const double old=t.rotation;
            t.rotation=norm(t.rotation+turn);
            if(touches(r,t)) {
                if(separate(r,t)) t.wall_sliding=true;
                else { t.rotation=old; t.hit_something=true; }
            }
            const double mx=t.x,my=t.y;
            auto v=motion(t.rotation);
            double dx=v.x*move,dy=v.y*move;
            t.x+=dx; t.y+=dy;
            if((move>0 && touches<front>(r,t)) || (move<0 && touches<rear>(r,t))) {
                t.x=mx; t.y=my;
                int a=contact(r,t,dx,dy);
                if(a) { t.wall_sliding=true; axis=a; }
                else t.hit_something=true;
            }
        }
        if(axis) align(r,t,axis);
    }
    if(turn!=0 && !t.hit_something) {
        double offset;
        if constexpr(TT_OPT_LEVEL>=1) offset=(int((360.0+t.rotation)*4.0)%40)*0.25;
        else offset=std::fmod(360.0+t.rotation,10.0);
        if(offset!=0) {
            t.rotation=norm(offset<5?t.rotation-offset:t.rotation+(10.0-offset));
            if constexpr(TT_OPT_LEVEL>=4) t.pose_clear=false;
        }
    }
}
template<Mode mode> inline void tank_update(State& s,const Round& r,int i,Events& e) {
    Tank& t=s.tanks[i];
    if(!t.alive) return;
    move_tank<mode>(r,t);
    if(!(t.input&fire)) { t.trigger_released=true; return; }
    if(!t.trigger_released || t.bullets_fired>=5) return;
    t.trigger_released=false;
    ++t.bullets_fired; ++s.round_shots_fired[i];
    auto v=motion(t.rotation);
    assert(s.bullet_count<std::size(s.bullets));
    s.bullets[s.bullet_count++]={t.x+v.x*r.scale*4.5/16.0,t.y+v.y*r.scale*4.5/16.0,
        v.x*4.5/7.0*(r.scale/50.0),v.y*4.5/7.0*(r.scale/50.0),
        ++s.bullet_depth,250,std::uint8_t(i),false};
    e.push(Kind::fire,0,i);
}
inline bool in_shape(const Round& r,const Tank& t,double x,double y) {
    double dx=x-t.x,dy=y-t.y;
    if constexpr(TT_OPT_LEVEL>=3) {
        if(std::abs(dx)>r.scale*0.32 || std::abs(dy)>r.scale*0.32) return false;
    }
    auto [c,sn]=hull(t.rotation);
    double lx=(dx*c+dy*sn)/r.display_scale,ly=(-dx*sn+dy*c)/r.display_scale;
    return (lx>=-30.5 && lx<=30.5 && ly>=-40.5 && ly<=40.5)
        || (std::abs(lx)<=8.5 && ly>=-55.0 && ly<=0.0);
}
template<class Hit> inline void bounce_steps(Bullet& b,Events& e,Hit hit) {
    for(int j=0;j<7;++j) {
        const double x=b.x,y=b.y;
        b.x+=b.x_speed; b.y+=b.y_speed;
        if(hit(b.x,b.y)) {
            e.push(Kind::bounce,b.id);
            b.has_bounced=true;
            bool xb=hit(x-b.x_speed,y+b.y_speed);
            bool yb=hit(x+b.x_speed,y-b.y_speed);
            if(!xb || yb) b.x_speed=-b.x_speed;
            if(!yb || xb) b.y_speed=-b.y_speed;
            b.x=x+b.x_speed; b.y=y+b.y_speed;
        }
    }
}
template<Mode mode> inline Point open_endpoint(const Bullet& b) {
    Point p{b.x,b.y};
    if constexpr(mode==Mode::fast) {
        p.x+=7.0*b.x_speed; p.y+=7.0*b.y_speed;
    } else {
        for(int j=0;j<7;++j) { p.x+=b.x_speed; p.y+=b.y_speed; }
    }
    return p;
}
inline bool inside(const Rect& r,double x,double y) {
    return r.x0<=x && x<=r.x1 && r.y0<=y && y<=r.y1;
}
template<Mode mode> inline void fly(const Round& r,Bullet& b,Events& e) {
#if TT_OPT_LEVEL >= 5
    const auto near=r.flight_bin(b.x,b.y);
    auto p=open_endpoint<mode>(b);
    if(near.first!=255) {
        // 第一处反弹之前两轴均单调；exact 的七加端点本身就是闭区间界限。
        constexpr double guard=mode==Mode::fast?1e-8:0.0;
        Rect swept{std::min(p.x,b.x)-guard,std::min(p.y,b.y)-guard,
                   std::max(p.x,b.x)+guard,std::max(p.y,b.y)+guard};
        const Rect& first_wall=r.rects[near.first];
        if(near.second==255) {
            if(intersects(swept,first_wall)) {
                bounce_steps(b,e,[&](double x,double y){ return inside(first_wall,x,y); });
                return;
            }
        } else {
            const Rect& second_wall=r.rects[near.second];
            if(intersects(swept,first_wall) || intersects(swept,second_wall)) {
                bounce_steps(b,e,[&](double x,double y){ return inside(first_wall,x,y) || inside(second_wall,x,y); });
                return;
            }
        }
    }
    b.x=p.x; b.y=p.y;
#else
    if constexpr(TT_OPT_LEVEL>=3) {
        const auto& near=r.nearby(b.x,b.y);
        double ex=std::abs(b.x_speed)*7.0+1e-8, ey=std::abs(b.y_speed)*7.0+1e-8;
        Rect swept{b.x-ex,b.y-ey,b.x+ex,b.y+ey};
        for(unsigned j=0;j<near.size;++j) if(intersects(swept,r.rects[near.ids[j]])) {
            bounce_steps(b,e,[&](double x,double y){return r.hit(near,x,y);});
            return;
        }
        auto p=open_endpoint<mode>(b); b.x=p.x; b.y=p.y;
    } else {
        bounce_steps(b,e,[&](double x,double y){return r.hit(x,y);});
    }
#endif
}
template<Mode mode> inline bool update_bullet(State& s,const Round& r,Bullet& b,Events& e) {
    fly<mode>(r,b,e);
    bool removed=false;
    for(int i=0;i<2;++i) {
        if((i!=b.owner || b.has_bounced) && s.tanks[i].alive && in_shape(r,s.tanks[i],b.x,b.y)) {
            e.push(Kind::hit,b.id,b.owner,i,b.has_bounced);
            --s.tanks[b.owner].bullets_fired;
            s.tanks[i].alive=false;
            --s.alive_count;
            s.end_count=125;
            s.shake=std::max(8.0,s.shake+7.0);
            e.push(Kind::destroy,0,i);
            removed=true;
        }
    }
    if(--b.lifetime<=0 && !removed) {
        --s.tanks[b.owner].bullets_fired;
        e.push(Kind::expire,b.id);
        removed=true;
    }
    return removed;
}
} // namespace detail

// 每个推进线程持有一个工作区。shared 可指向调用方长期持有的只读根回合。
class Simulator {
    const Round* shared_;
    Round scratch_;
    bool valid_=false;
    void setup(State& s,Events& e) {
        s.round_key=s.rng.state;
        const auto& r=round(s);
        s.rng.state=r.next_rng;
        ++s.round_number;
        s.round_start_frame=s.frame;
        s.bullet_depth=0;
        s.bullet_count=0;
        s.alive_count=2;
        for(int i=0;i<2;++i) {
            auto [x,y]=r.spawn[i];
            s.tanks[i]={(x+0.5)*r.scale,(y+0.5)*r.scale,r.initial_rotation[i],0,0,true,true,false,false,true};
            s.tank_fields[i][0]=x; s.tank_fields[i][1]=y;
            s.round_shots_fired[i]=0;
        }
        e.push(Kind::new_round,s.round_number);
    }
public:
    explicit Simulator(const Round* shared=nullptr) : shared_(shared) {}
    void bind(const Round* shared) { shared_=shared; }
    const Round& round(const State& s) {
        if(shared_ && shared_->key==s.round_key) return *shared_;
        if(!valid_ || scratch_.key!=s.round_key) { scratch_.generate(s.round_key); valid_=true; }
        return scratch_;
    }
    State initial(std::uint32_t seed,Events& e) {
        State s{};
        s.seed=seed;
        s.rng=Rng::seeded(seed);
        s.crate_timer=350.0+s.rng.range(200);
        s.end_count=-1; s.reset_count=-1;
        e.size=0;
        setup(s,e);
        return s;
    }
    template<Mode mode=Mode::exact> void step(State& s,Events& e) {
        ++s.frame; e.size=0;
        const Round* r=&round(s);
        for(int i=0;i<2;++i) {
            s.tank_fields[i][0]=std::int64_t(std::floor(s.tanks[i].x/r->scale));
            s.tank_fields[i][1]=std::int64_t(std::floor(s.tanks[i].y/r->scale));
        }
        if(!s.frozen && --s.crate_timer<=0)
            s.crate_timer=350.0+s.rng.range(200)+2000.0/r->reachable_count;
        if(s.shake>=0) s.shake-=0.5;
        if(s.alive_count<=1) {
            if(s.end_count>=0) --s.end_count;
            if(s.end_count==50) {
                s.frozen=true;
                int winner=-1;
                for(int i=0;i<2;++i) if(s.tanks[i].alive) { ++s.scores[i]; winner=i; }
                e.push(Kind::round_end,0,winner);
            }
            if(s.end_count==0) {
                for(int j=0;j<s.bullet_count;++j) --s.tanks[s.bullets[j].owner].bullets_fired;
                s.bullet_count=0;
                s.reset_count=5;
            }
        }
        if(s.reset_count>=0) --s.reset_count;
        if(s.reset_count==0) {
            s.end_count=175; s.frozen=false;
            setup(s,e);
            r=&round(s);
        }
        if(s.frozen) return;
        int existing=s.bullet_count;
        for(int i=0;i<2;++i) detail::tank_update<mode>(s,*r,i,e);
        int write=0;
        for(int j=0;j<s.bullet_count;++j) {
            auto& b=s.bullets[j];
            if(j<existing && detail::update_bullet<mode>(s,*r,b,e)) continue;
            if(write!=j) s.bullets[write]=b;
            ++write;
        }
        s.bullet_count=std::uint8_t(write);
    }
};
} // namespace tt
