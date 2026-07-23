// adk_wd_flux.cpp — WakeDynamics(FAST.Farm 风电场尾流)WakeDiam 质量流/动量流累积积分 纯 C++ 逐位复现。
// 尾流直径计算的核心: 沿径向梯形累积 质量流 m(i)=m(i-1)+π·dr·(Vx_i·r_i + Vx_{i-1}·r_{i-1});
//                     动量流 m(i)=m(i-1)+π·dr·(Vx_i²·r_i + Vx_{i-1}²·r_{i-1})。ReKi=double, -ffp-contract=off。
static const double PI=3.141592653589793;
extern "C" void adk_wd_massflux(int nr,double dr,const double* Vx,const double* r,double* m){
   m[0]=0.0;
   for(int i=1;i<nr;i++) m[i]=m[i-1]+PI*dr*(Vx[i]*r[i]+Vx[i-1]*r[i-1]);
}
extern "C" void adk_wd_mtmflux(int nr,double dr,const double* Vx,const double* r,double* m){
   m[0]=0.0;
   for(int i=1;i<nr;i++) m[i]=m[i-1]+PI*dr*(Vx[i]*Vx[i]*r[i]+Vx[i-1]*Vx[i-1]*r[i-1]);
}
