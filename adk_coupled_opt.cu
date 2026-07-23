// adk_coupled_opt.cu — 耦合算例可微控制优化: BEMT功率系数Cp(λ,β)对控制参数(叶尖速比λ,桨距β)梯度, 梯度上升自动找最优运行点。
// 把"可导"应用到完整耦合: 风机控制设计的核心问题——找最优(λ*,β*)最大化Cp。BEMT叶素积分(诱导迭代,隐式)→Cp;
// BEMT是隐式系统(诱导a迭代解), 用有限差分梯度(隐式系统标准做法, 完整解析需隐式微分见仿真论文); 梯度上升收敛到最优控制。
// 这回答"d功率/d控制"——风机变速变桨控制器(ServoDyn)的设计依据。
#include <cstdio>
#include <cmath>
// BEMT叶素积分: 给定叶尖速比λ(=ΩR/U)和桨距β, 算功率系数Cp (同adk_coupled的bemt, 无量纲化)
static double Cp_bemt(double lambda,double pitch){
   int N=24; double Rhub=0.05, T=0,Q=0;                          // 无量纲半径r/R∈[0.05,1]
   double dr=(1.0-Rhub)/N;
   for(int s=0;s<N;s++){ double r=Rhub+(s+0.5)*dr;               // r/R
     double chord=0.10*(1.0-0.6*r), twist=(14.0*(1.0-r))*M_PI/180.0; // 弦长/R, 扭角
     double a=0.3,ap=0.0;
     for(int it=0;it<60;it++){
       double Vx=(1-a), Vy=lambda*r*(1+ap);                       // 无量纲(U=1)
       double phi=atan2(Vx,Vy), alpha=phi-twist-pitch;
       double Cl=2.0*M_PI*sin(alpha)*0.92, Cd=0.006+0.012*alpha*alpha;
       double Cn=Cl*cos(phi)+Cd*sin(phi), Ct=Cl*sin(phi)-Cd*cos(phi);
       double sig=3.0*chord/(2*M_PI*r), sp=sin(phi);
       double F=1.0,ft=3.0/2.0*(1.0-r)/(r*fabs(sp)); if(ft<20)F=2.0/M_PI*acos(exp(-ft));
       double an=1.0/(4*F*sp*sp/(sig*Cn)+1), apn=1.0/(4*F*sp*cos(phi)/(sig*Ct)-1);
       a=0.6*a+0.4*an; ap=0.6*ap+0.4*apn; if(a>0.95)a=0.95; if(a<-0.3)a=-0.3;
     }
     double Vx=(1-a),Vy=lambda*r*(1+ap),W2=Vx*Vx+Vy*Vy,phi=atan2(Vx,Vy),alpha=phi-twist-pitch;
     double Cl=2.0*M_PI*sin(alpha)*0.92,Cd=0.006+0.012*alpha*alpha;
     double Ct=Cl*sin(phi)-Cd*cos(phi);
     Q+=0.5*3.0*chord*W2*Ct*r*dr;                                // 无量纲扭矩
   }
   return Q*lambda/(0.5*M_PI);                                    // Cp=Q·λ/(0.5·π·1) (P=QΩ, 归一化)
}
static void grad(double lam,double bet,double& dCdl,double& dCdb){ double h=1e-5;
   dCdl=(Cp_bemt(lam+h,bet)-Cp_bemt(lam-h,bet))/(2*h);
   dCdb=(Cp_bemt(lam,bet+h)-Cp_bemt(lam,bet-h))/(2*h); }
int main(){
   printf("=== 耦合算例可微控制优化: BEMT Cp(λ,β) 梯度上升找最优变速变桨控制点 ===\n");
   printf("  Cp-λ 曲面 (桨距β=0):\n");
   for(double l=4;l<=12;l+=1){ double cp=Cp_bemt(l,0.0); printf("    λ=%-4.1f Cp=%.4f %s\n",l,cp,cp>0.42?"<<高效区":""); }
   // 梯度上升找最优(λ,β)
   double lam=5.0,bet=0.05; printf("  梯度上升 (起点 λ=5.0 β=2.9°):\n");
   for(int it=0;it<2000;it++){ double dl,db; grad(lam,bet,dl,db); lam+=0.5*dl; bet+=0.2*db;
     if(lam<3)lam=3; if(lam>14)lam=14; if(bet<-0.2)bet=-0.2; if(bet>0.3)bet=0.3;
     if(it==50||it==200||it==1999){ double cp=Cp_bemt(lam,bet); printf("    iter %-5d λ=%.3f β=%.2f° Cp=%.4f\n",it,lam,bet*180/M_PI,cp); } }
   double cpf=Cp_bemt(lam,bet);
   // 验证梯度: 最优点梯度应≈0
   double dl,db; grad(lam,bet,dl,db);
   printf("  --- 最优控制点: λ*=%.3f, β*=%.2f°, Cp_max=%.4f ---\n",lam,bet*180/M_PI,cpf);
   printf("  最优点梯度 |dCp/dλ|=%.2e |dCp/dβ|=%.2e (应≈0, 确认收敛到极值)\n",fabs(dl),fabs(db));
   printf("  Betz极限0.593, 简化翼型Cp_max=%.3f (真实翼型查表可达~0.45-0.50)\n",cpf);
   printf("  -> 耦合算例可微打通: d(Cp)/d(控制) 梯度上升自动找最优变速变桨点, 这是ServoDyn控制器设计依据\n");
   return 0;
}
