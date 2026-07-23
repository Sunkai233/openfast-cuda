// adk_md_tension.cpp — MoorDyn 缆段张力(集中质量法 ElasticMod=1 线性弹性)纯 C++ 逐位复现。
// 输入: 段两端位置 r0/r1(3), 速度 rd0/rd1(3), 未拉伸段长 l, 段长变化率 ld, 轴向刚度 EA, 阻尼 BA(MoorDyn约定为负)。
// UnitVector: u=r1-r0, lstr=‖u‖(TwoNorm), qs=u/lstr; lstrd=Σ(Δr·Δrd)/lstr;
// MagT=EA(lstr/l-1) 仅受拉; MagTd=BA(lstrd-lstr·ld/l)/l; 张力向量=(MagT+MagTd)·qs。DbKi=double, -ffp-contract=off。
#include <cmath>
extern "C" void adk_md_tension(const double* r0,const double* r1,const double* rd0,const double* rd1,
   double l,double ld,double EA,double BA, double* Tvec,double* MagT_out,double* MagTd_out,double* lstr_out){
   double u[3]={ r1[0]-r0[0], r1[1]-r0[1], r1[2]-r0[2] };
   double lstr = sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);    // TwoNorm
   double qs[3]={ u[0]/lstr, u[1]/lstr, u[2]/lstr };
   double Sum1=0.0;
   for(int J=0;J<3;J++) Sum1 += (r1[J]-r0[J])*(rd1[J]-rd0[J]);
   double lstrd = Sum1/lstr;
   double MagT = (lstr/l > 1.0) ? EA*(lstr/l - 1.0) : 0.0;     // 缆不能"推"
   double MagTd = BA*(lstrd - lstr*ld/l)/l;
   for(int k=0;k<3;k++) Tvec[k]=(MagT+MagTd)*qs[k];
   *MagT_out=MagT; *MagTd_out=MagTd; *lstr_out=lstr;
}
