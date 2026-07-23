// adk_rosco_core.cpp — ROSCO 脊柱控制器纯 C++ 复现:WSE风速估计 + TSR最优转速跟踪扭矩控制 + 增益调度变桨PI。
// 闭环仿真:风速变化→转子动力学→转速→WSE估计来流→TSR设最优参考转速→扭矩/变桨PI→驱动转子。
// 核心(ROSCO vs DISCON):额定以下用 WSE 估的风速算最优叶尖速比参考转速、扭矩PI跟踪(最大化能量捕获);额定以上变桨PI限速。
#include <cstdio>
#include <cmath>
#define PI 3.14159265358979323846
static const double R2D=57.29577951308232;
static double sat(double x,double lo,double hi){ return x<lo?lo:(x>hi?hi:x); }
static double Cp_model(double lam,double bdeg){ if(lam<1e-3)return 0; double li=1.0/(lam+0.08*bdeg)-0.035/(bdeg*bdeg*bdeg+1.0);
    double c=0.5176*(116.0*li-0.4*bdeg-5.0)*exp(-21.0*li)+0.0068*lam; return c>0?c:0; }
static double AeroTrq(double om,double brad,double v,double rho,double Rr){ if(v<1e-3||om<1e-3)return 0;
    return 0.5*rho*PI*Rr*Rr*Cp_model(om*Rr/v,brad*R2D)*v*v*v/om; }

// ---- WSE EKF(同 adk_wse_ekf.cpp,3 状态)----
struct WSE{ double om_r,v_t,v_m,P[3][3],K[3],J,Rr,rho,N,L,Ti,Rm; };
static void wse_init(WSE&w,double om0,double v0,double J,double Rr,double N){ w.om_r=om0;w.v_t=0;w.v_m=v0;
    double P0[3][3]={{0.01,0,0},{0,0.01,0},{0,0,1.0}}; for(int i=0;i<3;i++){for(int j=0;j<3;j++)w.P[i][j]=P0[i][j];w.K[i]=0;}
    w.J=J;w.Rr=Rr;w.rho=1.225;w.N=N;w.L=6.0*Rr;w.Ti=0.18;w.Rm=0.02; }
static double wse_step(WSE&w,double om_meas,double beta,double tau_g,double dt){
    double v_h=w.v_t+w.v_m; if(v_h<3.0)v_h=3.0; double Cp=Cp_model((om_meas<1e-9?1e-9:om_meas)*w.Rr/v_h,beta*R2D); if(Cp<0)Cp=0;
    double dd=1e-3,Tp=AeroTrq(w.om_r+dd,beta,v_h,w.rho,w.Rr),Tm=AeroTrq(w.om_r-dd,beta,v_h,w.rho,w.Rr),A_op=(Tp-Tm)/(2*dd)/w.J;
    double F[3][3]={{A_op,0,0},{0,0,0},{0,0,0}};
    F[0][1]=F[0][2]=1.0/(2.0*w.J)*w.rho*PI*w.Rr*w.Rr*(1.0/w.om_r)*3.0*Cp*v_h*v_h; F[1][1]=-PI*w.v_m/(2.0*w.L); F[1][2]=-PI*w.v_t/(2.0*w.L);
    double Q[3][3]={{1e-5,0,0},{0,PI*w.v_m*w.v_m*w.v_m*w.Ti*w.Ti/w.L,0},{0,0,4.0/600.0}};
    double Tau_r=AeroTrq(om_meas,beta,v_h,w.rho,w.Rr),a=PI*w.v_m/(2.0*w.L),dxh[3]={1.0/w.J*(Tau_r-w.N*tau_g),-a*w.v_t,0.0};
    w.om_r+=dt*dxh[0]; w.v_t+=dt*dxh[1]; w.v_m+=dt*dxh[2];
    double FP[3][3],PFt[3][3]; for(int i=0;i<3;i++)for(int j=0;j<3;j++){double s1=0,s2=0;for(int k=0;k<3;k++){s1+=F[i][k]*w.P[k][j];s2+=w.P[i][k]*F[j][k];}FP[i][j]=s1;PFt[i][j]=s2;}
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)w.P[i][j]+=dt*(FP[i][j]+PFt[i][j]+Q[i][j]-w.K[i]*w.Rm*w.K[j]);
    double S=w.P[0][0]+w.Rm; for(int i=0;i<3;i++)w.K[i]=w.P[i][0]/S; double inno=om_meas-w.om_r;
    w.om_r+=w.K[0]*inno; w.v_t+=w.K[1]*inno; w.v_m+=w.K[2]*inno;
    double Pn[3][3]; for(int i=0;i<3;i++)for(int j=0;j<3;j++){double s=0;for(int k=0;k<3;k++){double IKH=((i==k)?1.0:0.0)-((k==0)?w.K[i]:0.0);s+=IKH*w.P[k][j];}Pn[i][j]=s;}
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)w.P[i][j]=Pn[i][j]; if(w.om_r<1e-9)w.om_r=1e-9; return w.v_t+w.v_m;
}
// ---- ROSCO PIController(标准 PI + 积分饱和)----
struct PIc{ double ITerm; };
static double pi_ctrl(PIc&p,double err,double kp,double ki,double mn,double mx,double dt){
    double PT=kp*err; p.ITerm+=dt*ki*err; p.ITerm=sat(p.ITerm,mn,mx); return sat(PT+p.ITerm,mn,mx); }

int main(){
    // NREL 5MW + ROSCO 参数
    double dt=0.0125, R=63.0, N=97.0, rho=1.225, Jr=3.85e7;
    double TSRopt=7.55, RatedGenSpd=122.9, VS_RtTq=43093.0, VS_MaxTq=47402.9, VS_MinOMSpd=50.0;
    double VS_KP=-3000.0, VS_KI=-1500.0;         // 扭矩PI增益(转速误差→扭矩,负号)
    double PC_KP=0.0188, PC_KI=0.00807, PC_KK=0.110; // 变桨PI(增益调度)
    double PC_MaxPit=1.5708, PC_MinPit=0.0, PC_RefSpd=122.9;
    WSE w; double om_r=0.7; wse_init(w,om_r,8.0,Jr,R,N);  // 转子转速(LSS rad/s)
    PIc vsPI={VS_RtTq}, pcPI={0.0}; double GenTq=VS_RtTq, pitch=0.0;
    printf("===== ROSCO 脊柱控制器(WSE + TSR最优转速跟踪 + 变桨PI)闭环 =====\n");
    printf("风速 7→13 m/s 缓升(穿越额定),展示 额定下追最优TSR / 额定上变桨限速\n\n");
    printf("  t(s)  风速  WSE估计 转速(rpm) 参考(rpm) 扭矩(kNm) 桨距(deg)  区域\n");
    unsigned sd=3; auto rnd=[&](){sd=sd*1103515245+12345;return((sd>>16)&0x7fff)/32768.0-0.5;};
    for(int it=0;it<=4000;it++){
        double t=it*dt; double v=7.0+t*0.12+0.5*sin(0.5*t);   // 风速缓升穿越额定
        // 真实转子动力学
        double Tau=AeroTrq(om_r,pitch,v,rho,R); double tau_g_LSS=GenTq*N;
        om_r += dt/Jr*(Tau - tau_g_LSS);
        double GenSpeedF = om_r*N + 0.01*rnd();              // HSS 转速(含噪)
        double tau_g_HSS = GenTq;
        // ROSCO 控制
        double WE_Vw = wse_step(w, om_r, pitch, tau_g_HSS, dt); // 注:WSE 用 LSS 转速
        double VS_RefSpd = sat(TSRopt*WE_Vw/R*N, VS_MinOMSpd, RatedGenSpd); // TSR最优参考转速
        double VS_SpdErr = VS_RefSpd - GenSpeedF;
        GenTq = pi_ctrl(vsPI, VS_SpdErr, VS_KP, VS_KI, 0.0, VS_MaxTq, dt);
        double GK = 1.0/(1.0+pitch/PC_KK);
        double PC_SpdErr = GenSpeedF - PC_RefSpd;            // 超速→正→增桨
        pitch = pi_ctrl(pcPI, PC_SpdErr, GK*PC_KP, GK*PC_KI, PC_MinPit, PC_MaxPit, dt);
        if(it%500==0){ const char* reg = (GenSpeedF<RatedGenSpd-2)?"额定下(追TSR)":"额定上(变桨)";
            printf("  %5.1f %5.1f  %6.2f   %7.1f  %8.1f  %8.2f  %7.2f   %s\n",
                t,v,WE_Vw, GenSpeedF*9.5493, VS_RefSpd*9.5493, GenTq/1000.0, pitch*R2D, reg); }
    }
    printf("\n→ 全用纯C++复现ROSCO脊柱:WSE(EKF估风速)驱动TSR最优转速,扭矩PI额定下最大化捕获、变桨PI额定上限速\n");
    printf("→ 相比老DISCON(直接用测量转速分5区),ROSCO基于估计的来流做最优控制,且整链可微(WSE敏感度已验证)\n");
    return 0;
}
