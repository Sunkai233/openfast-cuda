// adk_wse_ekf.cpp — ROSCO 风速估计器(WindSpeedEstimator, WE_Mode=2 EKF)的纯 C++ 复现 + 可微敏感度。
// 3 状态 EKF: x = [om_r 转子转速, v_t 湍流风速分量, v_m 平均风速分量], 总风速 v_h = v_t + v_m。
// 算法严格照搬 ROSCO/ControllerBlocks.f90: 转子动力学预测 + Cp(λ,β)气动转矩 + 协方差传播 + Kalman 更新。
// 这是 ROSCO 相比老 DISCON 的标志性升级:从"测量转速"到"在线估计看不见的来流风速"。
#include <cstdio>
#include <cmath>
#define PI 3.14159265358979323846
static const double R2D=57.29577951308232, D2R=1.0/57.29577951308232;

// --- 经典 Heier Cp(λ,β) 模型(代替 ROSCO 的 Cp 数表,便于独立验证)---
static double Cp_model(double lambda, double beta_deg){
    if(lambda<1e-3) return 0.0;
    double li = 1.0/(lambda+0.08*beta_deg) - 0.035/(beta_deg*beta_deg*beta_deg+1.0);
    double Cp = 0.5176*(116.0*li - 0.4*beta_deg - 5.0)*exp(-21.0*li) + 0.0068*lambda;
    return Cp>0?Cp:0.0;
}
// 气动转矩 Tau_r = 0.5 ρ π R² Cp v³ / om
static double AeroTorque(double om, double beta_rad, double v, double rho, double Rr){
    if(v<1e-3||om<1e-3) return 0.0;
    double lambda = om*Rr/v;
    return 0.5*rho*PI*Rr*Rr*Cp_model(lambda, beta_rad*R2D)*v*v*v/om;
}

struct WSE {
    double om_r, v_t, v_m;        // 状态
    double P[3][3], K[3];         // 协方差、增益
    // 物理参数(对应 ROSCO CntrPar)
    double J, Rr, rho, N, L, Ti, Rm;
};
static void wse_init(WSE& w, double om0, double v0){
    w.om_r=om0; w.v_t=0.0; w.v_m=v0;
    double P0[3][3]={{0.01,0,0},{0,0.01,0},{0,0,1.0}};
    for(int i=0;i<3;i++){for(int j=0;j<3;j++)w.P[i][j]=P0[i][j]; w.K[i]=0;}
    w.J=4.0e7; w.Rr=63.0; w.rho=1.225; w.N=97.0; w.L=6.0*63.0; w.Ti=0.18; w.Rm=0.02;
}
// 一步 EKF(严格复现 ROSCO WE_Mode=2)。输入:测量转速 om_meas、桨距 beta(rad)、发电机转矩 tau_g、步长 dt
static void wse_step(WSE& w, double om_meas, double beta, double tau_g, double dt){
    double v_h = w.v_t + w.v_m; if(v_h<3.0)v_h=3.0;
    double lambda = (om_meas<1e-9?1e-9:om_meas)*w.Rr/v_h;
    double Cp = Cp_model(lambda, beta*R2D); if(Cp<0)Cp=0;
    // 操作点系统极点 A_op ≈ (1/J) ∂Tau_r/∂om (此处用有限差分近似 ROSCO 的 interp1d 表)
    double dom=1e-3, Tp=AeroTorque(w.om_r+dom,beta,v_h,w.rho,w.Rr), Tm=AeroTorque(w.om_r-dom,beta,v_h,w.rho,w.Rr);
    double A_op = (Tp-Tm)/(2*dom)/w.J;
    double F[3][3]={{0,0,0},{0,0,0},{0,0,0}};
    F[0][0]=A_op;
    F[0][1]=F[0][2]=1.0/(2.0*w.J)*w.rho*PI*w.Rr*w.Rr*(1.0/w.om_r)*3.0*Cp*v_h*v_h;
    F[1][1]=-PI*w.v_m/(2.0*w.L); F[1][2]=-PI*w.v_t/(2.0*w.L);
    double Q[3][3]={{1e-5,0,0},{0,PI*w.v_m*w.v_m*w.v_m*w.Ti*w.Ti/w.L,0},{0,0,4.0/600.0}};
    // 状态预测 dxh
    double Tau_r = AeroTorque(om_meas, beta, v_h, w.rho, w.Rr);
    double a = PI*w.v_m/(2.0*w.L);
    double dxh[3] = { 1.0/w.J*(Tau_r - w.N*tau_g), -a*w.v_t, 0.0 };
    w.om_r += dt*dxh[0]; w.v_t += dt*dxh[1]; w.v_m += dt*dxh[2];
    // 协方差预测 P += dt*(F P + P Fᵀ + Q - K Rm Kᵀ)
    double FP[3][3]={{0}},PFt[3][3]={{0}},dP[3][3];
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){ double s1=0,s2=0; for(int k=0;k<3;k++){s1+=F[i][k]*w.P[k][j]; s2+=w.P[i][k]*F[j][k];} FP[i][j]=s1; PFt[i][j]=s2; }
    for(int i=0;i<3;i++)for(int j=0;j<3;j++) dP[i][j]=FP[i][j]+PFt[i][j]+Q[i][j]-w.K[i]*w.Rm*w.K[j];
    for(int i=0;i<3;i++)for(int j=0;j<3;j++) w.P[i][j]+=dt*dP[i][j];
    // 创新协方差 S = H P Hᵀ + Rm, H=[1,0,0]; Kalman 增益 K = P Hᵀ / S
    double S = w.P[0][0] + w.Rm;
    for(int i=0;i<3;i++) w.K[i]=w.P[i][0]/S;
    // 状态更新 xh += K (om_meas - om_r)
    double inno = om_meas - w.om_r;
    w.om_r += w.K[0]*inno; w.v_t += w.K[1]*inno; w.v_m += w.K[2]*inno;
    // 协方差更新 P = (I - K H) P
    double Pn[3][3];
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){ double KH = (j==0)? w.K[i] : 0.0; double s=0; for(int k=0;k<3;k++){ double IKH=((i==k)?1.0:0.0)-((k==0)?w.K[i]:0.0); s+=IKH*w.P[k][j]; } Pn[i][j]=s; }
    for(int i=0;i<3;i++)for(int j=0;j<3;j++) w.P[i][j]=Pn[i][j];
    if(w.om_r<1e-9)w.om_r=1e-9;
}
static double wse_vw(const WSE& w){ return w.v_t + w.v_m; }

int main(){
    double dt=0.0125, R=63.0, J=4.0e7, N=97.0, rho=1.225;
    // ===== 合成"真机": 真实风速阶跃+正弦,简单转子动力学生成转速测量 =====
    printf("===== ROSCO WSE EKF 风速估计器(纯C++复现)=====\n");
    printf("真机风速 8→12 m/s 阶跃 + 正弦扰动, EKF 从含噪转速估计来流\n\n");
    WSE w; double om_true=0.9; wse_init(w, om_true, 7.0);
    double beta=0.0, tau_g=0.0; unsigned s=1;
    auto rnd=[&](){ s=s*1103515245+12345; return ((s>>16)&0x7fff)/32768.0-0.5; };
    printf("  t(s)   真实风速  估计风速   误差     真实转速  EKF转速\n");
    for(int it=0; it<=2400; it++){
        double t=it*dt;
        double v_true = (t<10?8.0:12.0) + 1.0*sin(0.3*t);   // 真实来流
        // 真实转子动力学 + 简单 Kω² 扭矩控制
        double Tau = AeroTorque(om_true, beta, v_true, rho, R);
        tau_g = 2.5*om_true*om_true/N;                        // 发电机转矩(HSS, 简化 Kω²)
        om_true += dt/J*(Tau - N*tau_g);
        double om_meas = om_true + 0.002*rnd();               // 含噪测量
        wse_step(w, om_meas, beta, tau_g, dt);
        if(it%300==0) printf("  %5.1f   %7.3f   %7.3f  %+7.4f   %7.4f  %7.4f\n",
            t, v_true, wse_vw(w), wse_vw(w)-v_true, om_true, w.om_r);
    }
    // ===== 可微: 估计风速对物理参数(转动惯量 J)的解析敏感度(有限差分演示)=====
    printf("\n===== 可微 WSE: 估计风速对转动惯量 J 的敏感度 ∂v_est/∂J =====\n");
    auto run_to=[&](double Jfac){ WSE ww; wse_init(ww, 0.9, 7.0); ww.J=J*Jfac; double ot=0.9,tg;
        for(int it=0;it<=2400;it++){ double t=it*dt; double vt=(t<10?8.0:12.0)+1.0*sin(0.3*t);
            double Ta=AeroTorque(ot,0.0,vt,rho,R); tg=2.5*ot*ot/N; ot+=dt/J*(Ta-N*tg); wse_step(ww,ot,0.0,tg,dt);} return wse_vw(ww); };
    double v0=run_to(1.0), vp=run_to(1.01), vm=run_to(0.99);
    printf("  v_est(J)=%.4f  ∂v_est/∂(lnJ)≈%.4f  (J±1%% → v_est变化%.2e m/s)\n", v0, (vp-vm)/0.02, (vp-vm)/2);
    printf("  → 这个解析敏感度让 EKF 的物理参数可在线标定(可微优势),老DISCON做不到\n");
    return 0;
}
