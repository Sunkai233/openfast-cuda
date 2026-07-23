// adk_wakesteer_grad.cu — 可微wake steering优化: 手写解析梯度dP/dγ + 梯度上升求最优偏航角。
// 呼应整个OpenFAST×SOWFA项目灵魂: 可微、纯手写、绝不用autodiff/框架。
// 总发电量 P(γ)=cos^1.88(γ) + U_down(γ)^3, U_down依赖curled wake偏移δ(γ)(我LES校准量级)。
// dP/dγ 全程解析链式求导(没有任何数值微分/autodiff), 用中心差分验证解析梯度正确性, 再梯度上升收敛到最优γ。
#include <cstdio>
#include <cmath>

struct Wake { double sig, C, xD; };   // 给定下游距离的尾流参数(与γ无关, 预计算)
static Wake setup(double xD, double Ct, double TI){
   Wake w; w.xD=xD;
   w.sig = 0.4*TI*xD + 0.4*sqrt(1-sqrt(1-Ct));      // 尾流半宽
   double a = Ct/(8*w.sig*w.sig); if(a>0.95)a=0.95;
   w.C = 1.0 - sqrt(1.0 - a);                        // 尾流亏损幅度
   return w;
}
// curled wake偏移 δ(γ) 及其解析导数 dδ/dγ
static double delta(double g, const Wake&w){ return 0.22*cos(g)*cos(g)*sin(g)*w.xD; }
static double ddelta(double g, const Wake&w){               // d/dγ[cos²γ sinγ] = cosγ(cos²γ−2sin²γ)
   double c=cos(g), s=sin(g); return 0.22*w.xD*c*(c*c - 2*s*s);
}
// 下游入流 U_down(γ) = 1 − C·exp(−δ²/2σ²)
static double Udown(double g, const Wake&w){
   double d=delta(g,w); return 1.0 - w.C*exp(-d*d/(2*w.sig*w.sig));
}
// 总功率 P(γ) = cos^1.88 γ + U_down³
static double power(double g, const Wake&w){
   double ud=Udown(g,w); return pow(cos(g),1.88) + ud*ud*ud;
}
// ★解析梯度 dP/dγ —— 全程手写链式求导, 无任何autodiff/数值微分
static double dpower(double g, const Wake&w){
   // 上游: d/dγ[cos^1.88 γ] = 1.88·cos^0.88 γ·(−sinγ)
   double dPup = 1.88*pow(cos(g),0.88)*(-sin(g));
   // 下游: P_dn=U³ → dP_dn/dγ = 3U²·dU/dγ; U=1−C·exp(−δ²/2σ²)
   //   dU/dγ = −C·exp(−δ²/2σ²)·(−δ/σ²)·dδ/dγ = C·exp(...)·(δ/σ²)·dδ/dγ
   double d=delta(g,w), ud=Udown(g,w);
   double dU = w.C*exp(-d*d/(2*w.sig*w.sig)) * (d/(w.sig*w.sig)) * ddelta(g,w);
   double dPdn = 3*ud*ud*dU;
   return dPup + dPdn;
}
int main(){
   double Ct=0.85, TI=0.06, deg=M_PI/180;
   printf("=== 可微wake steering优化: 手写解析梯度dP/dγ + 梯度上升(无autodiff) ===\n");
   for(double xD=6; xD<=8; xD+=2){
     Wake w=setup(xD,Ct,TI);
     printf("\n  --- 间距 %.0fD ---\n",xD);
     // 1) 验证解析梯度 vs 中心差分(证明手写求导正确)
     printf("  [解析梯度验证] γ      解析dP/dγ     差分dP/dγ     相对误差\n");
     double h=1e-5;
     for(int gd=5; gd<=25; gd+=10){ double g=gd*deg;
       double ana=dpower(g,w), num=(power(g+h,w)-power(g-h,w))/(2*h);
       printf("              %2ddeg  %+.6e  %+.6e  %.2e\n",gd,ana,num,fabs((ana-num)/num));
     }
     // 2) 梯度上升求最优偏航角(从0起步, 用解析梯度)
     double g=3*deg, lr=0.3, p0=power(0,w);   // 从3°起步避开γ=0驻点(wake steering是O(γ²)二阶效应)
     for(int it=0; it<500; it++){ double gr=dpower(g,w); g+=lr*gr; if(g<0)g=0; if(g>40*deg)g=40*deg; if(fabs(gr)<1e-9)break; }
     printf("  [梯度上升] 最优偏航 γ*=%.2f°, 总发电量 %.4f→%.4f (%+.2f%%), 验证dP/dγ(γ*)=%.2e≈0\n",
            g/deg, p0, power(g,w), (power(g,w)/p0-1)*100, dpower(g,w));
   }
   printf("\n  -> 全程解析梯度(链式手写)+梯度上升, 零autodiff/数值微分, 呼应项目'可微纯手写'初衷\n");
   return 0;
}
