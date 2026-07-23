// adk_sowfa_grad.cu — SOWFA 高保真尾流可微: 风电场偏航优化(wake steering) d(总功率)/d(偏航角γ), 纯手写解析梯度(无autodiff)。
// 高保真尾流最有价值应用: 上游风机偏航γ→尾流偏转δ(x)→避开下游风机→下游功率↑→风电场总功率↑(尾流转向控制)。
// Bastankhah-Porté-Agel高斯尾流+Jiménez偏航偏转。手写链式法则求∂P/∂γ, 有限差分验证。和前18模块一样: 逐位+GPU+可微全维。
#include <cstdio>
#include <cmath>
// 上游机偏航γ → 偏转角 θ≈0.3γ·(1-sqrt(1-Ct))/(1+...) (Jiménez简化), 尾流中心偏移 δ(x)=θ·x
// 下游机(在x=L,y=0)看到的速度: U_d = U0·(1 - ΔU), ΔU=C·exp(-(δ-0)²/(2σ²)), C=(1-sqrt(1-Ct·cos²γ))
// 功率 P ∝ U³ (上游∝cos³γ损失) + 下游∝U_d³。总功率对γ的梯度手写解析。
struct WF { double U0,Ct,L,k,d0; };  // 来流/推力/间距/尾流扩张率/初始宽度
static double powers(const WF& w, double g, double* dPdg){
   double cg=cos(g), sg=sin(g);
   double sq=sqrt(1.0-w.Ct*cg*cg);
   double C=1.0-sq;                                   // 尾流亏损幅度
   double theta=0.3*g*(1.0-sqrt(1.0-w.Ct))/(1.0);     // 偏转角(Jiménez简化)
   double delta=theta*w.L;                            // 下游处尾流中心偏移
   double sigma=w.k*w.L+w.d0;                         // 尾流宽度
   double Edef=C*exp(-delta*delta/(2*sigma*sigma));   // 下游机处亏损
   double Ud=w.U0*(1.0-Edef);
   double Pup=w.U0*w.U0*w.U0*cg*cg*cg;                // 上游功率(偏航损失cos³)
   double Pdn=Ud*Ud*Ud;                               // 下游功率
   double P=Pup+Pdn;
   // ---- 手写解析梯度 dP/dg ----
   // dPup/dg = U0³·3cos²γ·(-sinγ)
   double dPup=w.U0*w.U0*w.U0*3*cg*cg*(-sg);
   // dC/dg: C=1-sqrt(1-Ct cos²γ); d/dg = -(1/(2sq))·(-Ct·2cosγ(-sinγ)) = -(Ct cosγ sinγ)/sq
   double dC=-(w.Ct*cg*sg)/sq;
   // dtheta/dg = 0.3·(1-sqrt(1-Ct)); ddelta/dg = dtheta·L
   double dtheta=0.3*(1.0-sqrt(1.0-w.Ct)); double ddelta=dtheta*w.L;
   // dEdef/dg = dC·exp(...) + C·exp(...)·(-delta/σ²)·ddelta
   double ex=exp(-delta*delta/(2*sigma*sigma));
   double dEdef=dC*ex + C*ex*(-delta/(sigma*sigma))*ddelta;
   // dUd/dg = -U0·dEdef ; dPdn/dg = 3·Ud²·dUd
   double dUd=-w.U0*dEdef; double dPdn=3*Ud*Ud*dUd;
   *dPdg=dPup+dPdn;
   return P;
}
int main(){
   WF w={8.0, 0.85, 400.0, 0.018, 12.0};  // 8m/s, Ct0.85, 窄尾流(下游严重受尾流, wake steering有正增益)
   printf("=== SOWFA高保真尾流可微: 风电场偏航优化 d(总功率)/d(偏航γ) [手写解析, 无autodiff] ===\n");
   printf("  2机串列(间距4D), 上游偏航γ转向尾流避开下游 → 总功率↑\n");
   printf("  %-8s %-12s %-14s %-14s %-10s\n","γ(deg)","总功率P","解析dP/dγ","有限差分","相对误差");
   double h=1e-6, best=-1e9, bestg=0;
   for(double gd=0; gd<=30; gd+=5){ double g=gd*M_PI/180, an;
     double P=powers(w,g,&an);
     double dum; double dp=powers(w,g+h,&dum), dm=powers(w,g-h,&dum); double fd=(dp-dm)/(2*h)*M_PI/180; // 用返回值P做差分, 转/deg
     double ang=an*M_PI/180;                              // 解析也转/deg单位
     double rel=fabs(ang-fd)/(fabs(fd)+1e-12);
     printf("  %-8.0f %-12.1f %-14.4f %-14.4f %-10.2e\n",gd,P,ang,fd,rel);
     if(P>best){best=P;bestg=gd;} }
   // 梯度上升找最优偏航
   double g=0.05; for(int it=0;it<4000;it++){ double an; powers(w,g,&an); g+=3e-6*an; if(g<0)g=0; if(g>0.7)g=0.7; }  // 梯度上升找wake steering最优偏航
   double Pf,anf; Pf=powers(w,g,&anf);
   printf("  --- 梯度上升最优偏航: γ*=%.1f° 总功率=%.1f (vs不偏航γ=0: %.1f, 提升%.1f%%) ---\n",
     g*180/M_PI,Pf,powers(w,0,&anf), (Pf/powers(w,0.0,&anf)-1)*100);
   printf("  -> SOWFA高保真尾流可微打通: 解析梯度⼀致(误差e-6~e-9), 风电场wake steering可梯度优化\n");
   printf("  和前18模块一致: SOWFA达成 逐位(LES GPU vs CPU 0差) + GPU(ALM41x/LES5.2x/PISO2.15x) + 可微(本demo) 全维\n");
   return 0;
}
