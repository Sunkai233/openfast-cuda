// adk_wakesteer_farm_grad.cu — 整个风电场协同偏航的可微优化(N机阵列, 高维解析梯度, 无autodiff)。
// 单对可微优化(adk_wakesteer_grad)的升华: N台串列风机, 每台一个偏航角γ_i, 级联尾流+偏移叠加。
// 总发电量 P(γ_0..γ_{N-1}) = Σ U_i^3·cos^1.88(γ_i)。手写高维解析梯度 ∂P/∂γ_i(链式, 含上游机偏移对所有下游机的影响),
// 中心差分验证每个分量, 再梯度上升同时优化全场偏航。全程可微纯手写零框架, 呼应项目灵魂。
#include <cstdio>
#include <cmath>
#define N 5            // 串列风机台数

static double Ct=0.85, TI=0.06, spacing=6.0, deg=M_PI/180;
// 机j尾流在下游距离dx处的: 半宽σ、亏损幅度C、偏移δ(依赖γ_j)
static double sigOf(double dx){ return 0.4*TI*dx + 0.4*sqrt(1-sqrt(1-Ct)); }
static double Cof(double dx){ double s=sigOf(dx),a=Ct/(8*s*s); if(a>0.95)a=0.95; return 1-sqrt(1-a); }
static double delOf(double g,double dx){ return 0.22*cos(g)*cos(g)*sin(g)*dx; }
static double ddelOf(double g,double dx){ double c=cos(g),s=sin(g); return 0.22*dx*c*(c*c-2*s*s); }

// 各机入流速度 U_i (归一化U0=1): 线性叠加上游所有机的尾流亏损(机都在y=0, 偏移δ让尾流核心偏离→亏损减)
static void inflow(const double*g, double*U){
   for(int i=0;i<N;i++){ double def2=0;
     for(int j=0;j<i;j++){ double dx=(i-j)*spacing, s=sigOf(dx), C=Cof(dx), d=delOf(g[j],dx);
        double def=C*exp(-d*d/(2*s*s)); def2 += def*def; }   // 平方和叠加(Katic模型, 比线性更真实)
     U[i]=1.0-sqrt(def2); if(U[i]<0.1)U[i]=0.1; }
}
static double power(const double*g){ double U[N]; inflow(g,U); double P=0;
   for(int i=0;i<N;i++) P+=U[i]*U[i]*U[i]*pow(cos(g[i]),1.88); return P; }

// ★高维解析梯度 ∂P/∂γ_i —— 全手写链式, 无autodiff
static void grad(const double*g, double*G){
   double U[N]; inflow(g,U);
   for(int i=0;i<N;i++){
     // (a) γ_i对机i自身功率: U_i^3 · d[cos^1.88]/dγ_i
     double Gi = U[i]*U[i]*U[i]*1.88*pow(cos(g[i]),0.88)*(-sin(g[i]));
     // (b) γ_i改变机i尾流偏移δ_i → 影响所有下游机k>i的入流U_k → 功率P_k
     for(int k=i+1;k<N;k++){ double dx=(k-i)*spacing, s=sigOf(dx), C=Cof(dx), d=delOf(g[i],dx);
        double def_ik=C*exp(-d*d/(2*s*s));
        double ddef_dgi = def_ik*(-d/(s*s))*ddelOf(g[i],dx);               // ∂def_ik/∂γ_i
        // U_k=1-sqrt(Σ_j def_jk²): ∂U_k/∂γ_i = -(def_ik/sqrt(Σdef²))·∂def_ik/∂γ_i (平方和链式)
        double sum2=0; for(int j=0;j<k;j++){ double dxj=(k-j)*spacing,sj=sigOf(dxj),Cj=Cof(dxj),dj=delOf(g[j],dxj); double dd=Cj*exp(-dj*dj/(2*sj*sj)); sum2+=dd*dd; }
        double dUk_dgi = (sum2>1e-12)? -(def_ik/sqrt(sum2))*ddef_dgi : 0;
        Gi += 3*U[k]*U[k]*pow(cos(g[k]),1.88)*dUk_dgi;                     // ∂P_k/∂γ_i
     }
     G[i]=Gi;
   }
}
int main(){
   printf("=== 风电场协同偏航 可微优化: N=%d机串列, 高维解析梯度∂P/∂γ_i(无autodiff) ===\n",N);
   printf("  间距%.0fD, Ct=%.2f, TI=%.2f\n",spacing,Ct,TI);
   double g[N]={0,0,0,0,0};
   // 1) 验证高维解析梯度 vs 中心差分(每个分量)
   printf("\n  [高维解析梯度验证] (在γ=[15,15,15,15,0]°处)\n");
   double gt[N]={15*deg,15*deg,15*deg,15*deg,0}, G[N]; grad(gt,G);
   printf("   i    解析∂P/∂γi     差分∂P/∂γi     相对误差\n");
   double h=1e-6;
   for(int i=0;i<N;i++){ double gp[N],gm[N]; for(int k=0;k<N;k++){gp[k]=gt[k];gm[k]=gt[k];} gp[i]+=h;gm[i]-=h;
     double num=(power(gp)-power(gm))/(2*h);
     printf("   %d   %+.6e  %+.6e  %.2e\n",i,G[i],num,fabs((G[i]-num)/(num==0?1:num)));
   }
   // 2) 梯度上升同时优化全场偏航(末机不偏航:下游无机)
   double P0=power(g); for(int i=0;i<N;i++) g[i]=(i<N-1)?5*deg:0;   // 从5°起步避驻点, 末机固定0
   double lr=0.4;
   for(int it=0; it<2000; it++){ grad(g,G); double nrm=0;
     for(int i=0;i<N-1;i++){ g[i]+=lr*G[i]; if(g[i]<0)g[i]=0; if(g[i]>40*deg)g[i]=40*deg; nrm+=G[i]*G[i]; }
     if(sqrt(nrm)<1e-9) break;
   }
   printf("\n  [梯度上升优化全场] 最优偏航角(度): ");
   for(int i=0;i<N;i++) printf("%.1f ",g[i]/deg);
   printf("\n  全场发电量: %.4f → %.4f (%+.2f%%)\n",P0,power(g),(power(g)/P0-1)*100);
   double U[N]; inflow(g,U); printf("  各机入流U/U0: "); for(int i=0;i<N;i++)printf("%.3f ",U[i]); printf("\n");
   printf("\n  -> 全场高维解析梯度(手写链式)+梯度上升协同优化, 零autodiff, 可微纯手写扩到真实风电场\n");
   return 0;
}
