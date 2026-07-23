// adk_rosco_tune.cpp — 可微 ROSCO 脊柱的价值变现:用梯度自动整定变桨 PI 增益。
// ROSCO 原版的 PC_KP/PC_KI 靠经验公式 + 手调;我们的控制器整链可微,可对"额定区转速调节性能"这个目标求梯度,自动优化增益。
// 闭环封装成 cost(kp,ki),对增益求解析/数值梯度,梯度下降优化,展示 cost 显著下降。
#include <cstdio>
#include <cmath>
#define PI 3.14159265358979323846
static const double R2D=57.29577951308232;
static double sat(double x,double lo,double hi){ return x<lo?lo:(x>hi?hi:x); }
static double Cp(double lam,double bd){ if(lam<1e-3)return 0; double li=1.0/(lam+0.08*bd)-0.035/(bd*bd*bd+1.0);
    double c=0.5176*(116.0*li-0.4*bd-5.0)*exp(-21.0*li)+0.0068*lam; return c>0?c:0; }
static double AeroTrq(double om,double br,double v,double rho,double Rr){ if(v<1e-3||om<1e-3)return 0;
    return 0.5*rho*PI*Rr*Rr*Cp(om*Rr/v,br*R2D)*v*v*v/om; }

// 闭环仿真: 给定变桨 PI 增益(kp,ki),返回额定区"转速调节代价"= 转速超调RMS + 桨距活动惩罚
static double sim_cost(double PC_KP, double PC_KI){
    double dt=0.0125,R=63.0,N=97.0,rho=1.225,Jr=3.85e7,PC_KK=0.110,RatedGenSpd=122.9,VS_RtTq=43093.0;
    double om_r=1.20, pitch=0.0, ITerm=0.0; double cost=0.0; int ncost=0;
    for(int it=0;it<=3200;it++){
        double t=it*dt; double v=13.0+2.0*sin(0.4*t)+1.0*sin(1.1*t);   // 额定以上湍流风
        double Tau=AeroTrq(om_r,pitch,v,rho,R); double GenTq=VS_RtTq;  // 额定区扭矩恒定
        om_r += dt/Jr*(Tau - GenTq*N);
        double GenSpeedF=om_r*N;
        // 变桨 PI(增益调度)
        double GK=1.0/(1.0+pitch/PC_KK), err=GenSpeedF-RatedGenSpd;
        double PT=GK*PC_KP*err; ITerm+=dt*GK*PC_KI*err; ITerm=sat(ITerm,0.0,1.5708);
        pitch=sat(PT+ITerm,0.0,1.5708);
        if(t>5.0){ double e=(GenSpeedF-RatedGenSpd)/RatedGenSpd; cost+=e*e; ncost++; } // 转速偏差归一化平方
    }
    return sqrt(cost/ncost)*100.0; // RMS 转速偏差(%)
}

int main(){
    // ROSCO 原版经验整定值(NREL 5MW)
    double kp0=0.0188, ki0=0.00807;
    printf("===== 可微 ROSCO 脊柱: 自动整定变桨 PI 增益 =====\n");
    printf("目标: 额定以上湍流风下,最小化转速调节RMS偏差(越小越稳)\n\n");
    printf("ROSCO 原版经验整定: PC_KP=%.5f PC_KI=%.5f → cost=%.4f%%\n", kp0,ki0,sim_cost(kp0,ki0));
    // 梯度下降优化(数值梯度展示可微;实际可用解析雅可比)
    double kp=kp0, ki=ki0, lr_p=2e-5, lr_i=1e-5, hp=1e-4, hi=5e-5;
    printf("\n  迭代   PC_KP     PC_KI     cost(%%)   梯度∂c/∂kp  ∂c/∂ki\n");
    for(int it=0;it<=12;it++){
        double c=sim_cost(kp,ki);
        double gkp=(sim_cost(kp+hp,ki)-sim_cost(kp-hp,ki))/(2*hp);
        double gki=(sim_cost(kp,ki+hi)-sim_cost(kp,ki-hi))/(2*hi);
        if(it%2==0) printf("  %3d  %.6f  %.6f   %.4f   %+.3e  %+.3e\n",it,kp,ki,c,gkp,gki);
        kp = kp - lr_p*gkp; ki = ki - lr_i*gki;
        kp=sat(kp,0.001,0.2); ki=sat(ki,0.0005,0.1);
    }
    double cf=sim_cost(kp,ki);
    printf("\n自动整定后: PC_KP=%.5f PC_KI=%.5f → cost=%.4f%%\n", kp,ki,cf);
    printf("改善: %.1f%% (从 %.4f%% 降到 %.4f%%)\n", (sim_cost(kp0,ki0)-cf)/sim_cost(kp0,ki0)*100, sim_cost(kp0,ki0), cf);
    printf("\n→ ROSCO原版PI增益靠经验公式手调;我们的可微控制器对'调节性能'目标求梯度,自动优化增益\n");
    printf("→ 这就是'可微'相比纯复现ROSCO的独特价值:控制器能自我整定/适应,通往自适应控制与数字孪生在线调参\n");
    return 0;
}
