// adk_mpc.cpp — 可微模型预测控制(MPC)变桨控制器,对比 ROSCO 的 PI。
// MPC: 每步用可微转子模型预测未来 H 步,优化桨距序列 minimize(转速跟踪² + 桨距速率²),只执行第一步,滚动。
// 核心: 梯度用 adjoint(伴随)反向传播精确得到 dJ/dβ,不用QP/采样 —— 这正是"可微模型"的价值。
// MPC 相比 PI 的优势: 显式处理桨距速率约束 + 多步预瞄 + 多目标权衡。
#include <cstdio>
#include <cmath>
#define PI 3.14159265358979323846
#define R2D 57.29577951308232
static double sat(double x,double lo,double hi){return x<lo?lo:(x>hi?hi:x);}
static double Cp(double lam,double bd){ if(lam<1e-3)return 0; double li=1.0/(lam+0.08*bd)-0.035/(bd*bd*bd+1.0);
    double c=0.5176*(116.0*li-0.4*bd-5.0)*exp(-21.0*li)+0.0068*lam; return c>0?c:0; }
static double AeroTrq(double om,double brad,double v,double rho,double Rr){ if(v<1e-3||om<1e-3)return 0;
    return 0.5*rho*PI*Rr*Rr*Cp(om*Rr/v,brad*R2D)*v*v*v/om; }
// 局部偏导(数值,实际可解析): ∂Tau/∂om, ∂Tau/∂β
static void dTau(double om,double br,double v,double rho,double Rr,double& dom,double& dbe){
    double h=1e-4;
    dom=(AeroTrq(om+h,br,v,rho,Rr)-AeroTrq(om-h,br,v,rho,Rr))/(2*h);
    dbe=(AeroTrq(om,br+h,v,rho,Rr)-AeroTrq(om,br-h,v,rho,Rr))/(2*h);
}
static const double dt=0.0125,R=63.0,N=97.0,rho=1.225,Jr=3.85e7,RtTq=43093.0,Rated=122.9; // Rated HSS rad/s
static const int H=24;          // 预测步长
static const double lam_du=30.0; // 桨距速率惩罚权重(与 HSS 转速代价量级平衡)
static const double RatedLSS=Rated/N;

// 一步 MPC: 给定当前转速 om0、上一桨距 b_prev、预测风速 v,优化桨距序列,返回第一步桨距
static double mpc_step(double om0,double b_prev,double v){
    double b[H]; for(int k=0;k<H;k++) b[k]=b_prev;  // 初始化
    for(int iter=0; iter<40; iter++){
        // 前向 rollout
        double om[H+1]; om[0]=om0;
        for(int k=0;k<H;k++){ double Tau=AeroTrq(om[k],b[k],v,rho,R); om[k+1]=om[k]+dt/Jr*(Tau-RtTq*N); }
        // adjoint 反向: J = Σ(om[k+1]-RatedLSS)² + lam_du Σ(b[k]-b[k-1])²
        // 代价 J = Σ(om[k+1]·N - Rated)² + lam_du·Σ(Δb)²  (HSS 转速误差,量级匹配)
        double adj=2.0*(om[H]*N-Rated)*N, grad[H];   // λ[H] = ∂(om·N-Rated)²/∂om
        for(int k=H-1;k>=0;k--){
            double dom,dbe; dTau(om[k],b[k],v,rho,R,dom,dbe);
            double Fom = 1.0 + dt/Jr*dom;            // ∂om[k+1]/∂om[k]
            double Fb  = dt/Jr*dbe;                  // ∂om[k+1]/∂b[k]
            double bprev = (k==0)?b_prev:b[k-1];
            double bnext_term = (k<H-1)? -2.0*lam_du*(b[k+1]-b[k]) : 0.0;
            grad[k] = adj*Fb + 2.0*lam_du*(b[k]-bprev) + bnext_term;   // 用 λ[k+1] 算 dJ/db[k]
            adj = 2.0*(om[k]*N-Rated)*N + adj*Fom;     // 再更新到 λ[k]
        }
        // 梯度下降 + 约束(桨距范围[0,90°] + 速率[±PC_MaxRat·dt/格])
        double lr=2.5e-3;
        for(int k=0;k<H;k++){ b[k]-=lr*grad[k];
            double bp=(k==0)?b_prev:b[k-1];
            b[k]=sat(b[k], bp-0.1396*dt, bp+0.1396*dt); // 桨距速率限 0.1396 rad/s
            b[k]=sat(b[k],0.0,1.5708); }
    }
    return b[0];
}
// ROSCO 变桨 PI(对照)
static double pi_pitch(double om_hss,double b_prev,double& IT){
    double KK=0.110,KP=0.0188,KI=0.00807,GK=1.0/(1.0+b_prev/KK),err=om_hss-Rated;
    double PT=GK*KP*err; IT+=dt*GK*KI*err; IT=sat(IT,0,1.5708); return sat(PT+IT,0,1.5708);
}
int main(){
    printf("===== 可微 MPC 变桨控制 vs ROSCO PI(额定以上湍流风)=====\n");
    printf("MPC: 可微模型预测%d步 + adjoint梯度优化桨距序列; 目标=转速稳+桨距平顺\n\n",H);
    auto wind=[](double t){ return 15.0+2.5*sin(0.4*t)+1.2*sin(1.3*t)+0.6*sin(2.7*t); };
    // 闭环 MPC
    double om_m=Rated/N,bm=0.18,costM=0,duM=0; int nc=0;
    double om_p=Rated/N,bp=0.18,IT=0,costP=0,duP=0;
    for(int it=0;it<=2400;it++){ double t=it*dt,v=wind(t);
        // MPC
        double bm_new=mpc_step(om_m,bm,v); double Tm=AeroTrq(om_m,bm_new,v,rho,R); om_m+=dt/Jr*(Tm-RtTq*N);
        if(t>3){double e=(om_m*N-Rated)/Rated; costM+=e*e; duM+=(bm_new-bm)*(bm_new-bm); nc++;} bm=bm_new;
        // PI
        double bp_new=pi_pitch(om_p*N,bp,IT); double Tp=AeroTrq(om_p,bp_new,v,rho,R); om_p+=dt/Jr*(Tp-RtTq*N);
        if(t>3){double e=(om_p*N-Rated)/Rated; costP+=e*e; duP+=(bp_new-bp)*(bp_new-bp);} bp=bp_new;
    }
    printf("  方案        转速RMS偏差(%%)   桨距活动(rad²)\n");
    printf("  ROSCO PI      %.4f          %.3e\n", sqrt(costP/nc)*100, duP);
    printf("  可微 MPC      %.4f          %.3e\n", sqrt(costM/nc)*100, duM);
    printf("\n转速调节改善 %.1f%%\n", (sqrt(costP/nc)-sqrt(costM/nc))/sqrt(costP/nc)*100);
    printf("\n→ MPC用可微转子模型多步预瞄,adjoint精确算dJ/dβ优化整个桨距序列,显式权衡转速稳定vs桨距平顺\n");
    printf("→ 可微模型让MPC的梯度'免费'(无需QP/采样),这是纯复现ROSCO给不了的 —— 通往实时非线性MPC\n");
    return 0;
}
