// adk_seastate.cpp — SeaState 波浪场核心: JONSWAP 波谱 + 3 个双曲波运动学传递函数 纯 C++ 逐位复现。
// 全 SiKi(float)。整数幂 **n 用平方求幂(匹配 gfortran _gfortran_pow_r4_i4);实数幂 GAMMA**Alpha 用 powf。
// 注意 COSHNumOvrCOSHDen 的 else 分支分子转 R8Ki(double) -> 混合精度。HUGE(SiKi)=FLT_MAX。-ffp-contract=off。
#include <cmath>
#include <cfloat>
static bool eqrealf(float a,float b){ float t=fmaxf(fabsf(a+b),1.0f)*(50.0f*FLT_EPSILON); return fabsf(a-b)<=t; }
static float ipowf(float b,int e){ float r=1.0f; while(e){ if(e&1)r*=b; e>>=1; if(e)b*=b;} return r; }

extern "C" float adk_jonswap(float Omega,float Hs,float Tp,float Gamma){
   const float Inv2Pi=0.15915494f;
   if(eqrealf(Omega,0.0f)) return 0.0f;
   float f=Inv2Pi*Omega;
   float fp=1.0f/Tp;
   float fpOvrf4=ipowf(fp/f,4);
   float C=1.0f-(0.287f*logf(Gamma));
   float Sigma=(f<=fp)?0.07f:0.09f;
   float Alpha=expf((-0.5f*ipowf(((f*Tp)-1.0f)/Sigma,2)));
   return Inv2Pi*C*(0.3125f*Hs*Hs*fpOvrf4/f)*expf((-1.25f*fpOvrf4))*powf(Gamma,Alpha);
}
extern "C" float adk_coshcosh(float k,double h,float z){   // COSH(k(z+h))/COSH(kh), 分子 R8Ki
   if(k*(float)h > 89.4f) return expf(k*z)+expf(-k*(z+2.0f*(float)h));
   return (float)( (double)coshf(k*(z+(float)h)) / coshf(k*(float)h) );
}
extern "C" float adk_coshsinh(float k,double h,float z){   // COSH(k(z+h))/SINH(kh), 全 float
   if(k < FLT_EPSILON) return FLT_MAX;                      // HUGE(SiKi)
   if(k*(float)h > 89.4f) return expf(k*z)+expf(-k*(z+2.0f*(float)h));
   return coshf(k*(z+(float)h))/sinhf(k*(float)h);
}
extern "C" float adk_sinhsinh(float k,double h,float z){   // SINH(k(z+h))/SINH(kh), 全 float
   if(k==0.0f) return 1.0f;
   if(k*(float)h > 89.4f) return expf(k*z)-expf(-k*(z+2.0f*(float)h));
   return sinhf(k*(z+(float)h))/sinhf(k*(float)h);
}
