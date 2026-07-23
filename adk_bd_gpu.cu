// adk_bd_gpu.cu — BeamDyn GEBT 弹性内力 Calc_Fc_Fd 的 GPU 批量化 + 可微(解析雅可比)。
// 场景: 结构优化/不确定性量化要对大批量(多叶片×多场景×多求积点)反复评估弹性内力 -> GPU 批量;
//       可微: 弹性内力 Fc 对应变 eee 的解析雅可比 dFc/deee (用于梯度优化/数据同化), 对比有限差分验证。
// 消费级 GPU(RTX5090) FP64=1/64 FP32, 故 float 批量给大加速。-ffp-contract 由 nvcc 默认管理。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>

template<typename T> __device__ __host__ void crvR(const T* cc,T* R){
   T c1=cc[0]/T(4),c2=cc[1]/T(4),c3=cc[2]/T(4);
   T c0=T(0.5)*(T(1)-c1*c1-c2*c2-c3*c3); T tr0=T(1)-c0; tr0=T(2)/(tr0*tr0);
   R[0]=tr0*(c1*c1+c0*c0)-T(1); R[1]=tr0*(c1*c2+c0*c3); R[2]=tr0*(c1*c3-c0*c2);
   R[3]=tr0*(c1*c2-c0*c3); R[4]=tr0*(c2*c2+c0*c0)-T(1); R[5]=tr0*(c2*c3+c0*c1);
   R[6]=tr0*(c1*c3+c0*c2); R[7]=tr0*(c2*c3-c0*c1); R[8]=tr0*(c3*c3+c0*c0)-T(1);
}
// 单点弹性内力(与 adk_bd_calc_fcfd 一致): 输入应变前材料/几何, 输出 Fc(6)
template<typename T> __device__ __host__ void fcfd(const T* uuu,const T* E10,const T* E1,
   const T* kappa,const T* Stif,const T* RR0,T cet,T* Fc){
   T R[9]; crvR(uuu+3,R);
   T Rx[3]; for(int a=0;a<3;a++) Rx[a]=R[a]*E10[0]+R[a+3]*E10[1]+R[a+6]*E10[2];
   T eee[6]={E1[0]-Rx[0],E1[1]-Rx[1],E1[2]-Rx[2],kappa[0],kappa[1],kappa[2]};
   T fff[6]; for(int a=0;a<6;a++){T s=0;for(int b=0;b<6;b++)s+=Stif[a+b*6]*eee[b];fff[a]=s;}
   T e1s=RR0[6]*eee[0]+RR0[7]*eee[1]+RR0[8]*eee[2];
   T k1s=RR0[6]*eee[3]+RR0[7]*eee[4]+RR0[8]*eee[5];
   Fc[0]=fff[0]+T(0.5)*cet*k1s*k1s*RR0[6]; Fc[1]=fff[1]+T(0.5)*cet*k1s*k1s*RR0[7]; Fc[2]=fff[2]+T(0.5)*cet*k1s*k1s*RR0[8];
   Fc[3]=fff[3]+cet*e1s*k1s*RR0[6]; Fc[4]=fff[4]+cet*e1s*k1s*RR0[7]; Fc[5]=fff[5]+cet*e1s*k1s*RR0[8];
}
template<typename T> __global__ void batch_fc(int n,const T* U,const T* E10,const T* E1,
   const T* KP,const T* ST,const T* RR,const T* CET,T* FC){
   int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
   fcfd(U+i*6,E10+i*3,E1+i*3,KP+i*3,ST+i*36,RR+i*9,CET[i],FC+i*6);
}

// ---- 可微: 弹性内力 Fc 对应变 eee 的解析雅可比 dFc/deee (6×6) ----
// Fc(1:3)=fff(1:3)+0.5 cet k1s^2 z;  Fc(4:6)=fff(4:6)+cet e1s k1s z;  fff=Stif·eee
// e1s=z·eee(1:3), k1s=z·eee(4:6).  d(...)/deee 解析展开:
void jac_analytic(const double* Stif,const double* z,double cet,double e1s,double k1s,double* J){
   for(int b=0;b<6;b++)for(int a=0;a<6;a++) J[a+b*6]=Stif[a+b*6];       // dfff/deee = Stif
   for(int a=0;a<3;a++){                                                 // Fc(1:3) 耦合: 0.5 cet k1s^2 z_a, 只依赖 eee(4:6) 经 k1s
      for(int j=0;j<3;j++) J[a+(3+j)*6]+=cet*k1s*z[j]*z[a];             // d/deee(4+j)=cet k1s z_j · z_a
   }
   for(int a=0;a<3;a++){                                                 // Fc(4:6) 耦合: cet e1s k1s z_a
      for(int j=0;j<3;j++) J[(3+a)+j*6]    +=cet*z[j]*k1s*z[a];         // d/deee(1+j)=cet z_j k1s · z_a
      for(int j=0;j<3;j++) J[(3+a)+(3+j)*6]+=cet*e1s*z[j]*z[a];         // d/deee(4+j)=cet e1s z_j · z_a
   }
}

int main(){
   // ---------- 1) GPU 批量 benchmark: double vs float ----------
   int n=1<<20;  // ~1M 弹性内力评估(大批量结构优化/UQ 场景)
   size_t b6=n*6,b3=n*3,b9=n*9,b36=n*36;
   double *U=new double[b6],*E10=new double[b3],*E1=new double[b3],*KP=new double[b3],
          *ST=new double[b36],*RR=new double[b9],*CET=new double[n],*FCc=new double[b6];
   float  *Uf=new float[b6],*E10f=new float[b3],*E1f=new float[b3],*KPf=new float[b3],
          *STf=new float[b36],*RRf=new float[b9],*CETf=new float[n];
   unsigned s=12345;
   auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>8)&0xffff)/65536.0-0.5; };
   for(int i=0;i<n;i++){
      for(int k=0;k<3;k++){U[i*6+k]=0.01*rnd();U[i*6+3+k]=0.3*rnd();E10[i*3+k]=(k==2);E1[i*3+k]=(k==2)+0.01*rnd();KP[i*3+k]=0.01*rnd();}
      double cc[3]={0.1*rnd(),0.1*rnd(),0.1*rnd()}; crvR(cc,RR+i*9);
      for(int a=0;a<36;a++)ST[i*36+a]=0; for(int a=0;a<6;a++)ST[i*36+a+a*6]=1e6*(a+1);
      CET[i]=7e6;
      for(int k=0;k<6;k++)Uf[i*6+k]=U[i*6+k]; for(int k=0;k<3;k++){E10f[i*3+k]=E10[i*3+k];E1f[i*3+k]=E1[i*3+k];KPf[i*3+k]=KP[i*3+k];}
      for(int a=0;a<36;a++)STf[i*36+a]=ST[i*36+a]; for(int a=0;a<9;a++)RRf[i*9+a]=RR[i*9+a]; CETf[i]=CET[i];
   }
   auto bench=[&](auto* hU,auto* hE10,auto* hE1,auto* hKP,auto* hST,auto* hRR,auto* hCET,const char* tag){
      typedef typename std::remove_pointer<decltype(hU)>::type T;
      T *dU,*dE10,*dE1,*dKP,*dST,*dRR,*dCET,*dFC;
      cudaMalloc(&dU,b6*sizeof(T));cudaMalloc(&dE10,b3*sizeof(T));cudaMalloc(&dE1,b3*sizeof(T));cudaMalloc(&dKP,b3*sizeof(T));
      cudaMalloc(&dST,b36*sizeof(T));cudaMalloc(&dRR,b9*sizeof(T));cudaMalloc(&dCET,n*sizeof(T));cudaMalloc(&dFC,b6*sizeof(T));
      cudaMemcpy(dU,hU,b6*sizeof(T),cudaMemcpyHostToDevice);cudaMemcpy(dE10,hE10,b3*sizeof(T),cudaMemcpyHostToDevice);
      cudaMemcpy(dE1,hE1,b3*sizeof(T),cudaMemcpyHostToDevice);cudaMemcpy(dKP,hKP,b3*sizeof(T),cudaMemcpyHostToDevice);
      cudaMemcpy(dST,hST,b36*sizeof(T),cudaMemcpyHostToDevice);cudaMemcpy(dRR,hRR,b9*sizeof(T),cudaMemcpyHostToDevice);
      cudaMemcpy(dCET,hCET,n*sizeof(T),cudaMemcpyHostToDevice);
      int TB=256,GB=(n+TB-1)/TB;
      batch_fc<T><<<GB,TB>>>(n,dU,dE10,dE1,dKP,dST,dRR,dCET,dFC); cudaDeviceSynchronize();
      int reps=50; auto t0=std::chrono::high_resolution_clock::now();
      for(int r=0;r<reps;r++) batch_fc<T><<<GB,TB>>>(n,dU,dE10,dE1,dKP,dST,dRR,dCET,dFC);
      cudaDeviceSynchronize(); auto t1=std::chrono::high_resolution_clock::now();
      double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/reps;
      printf("  %-8s 批量 %d 弹性内力: %.3f ms/次\n",tag,n,ms);
      cudaFree(dU);cudaFree(dE10);cudaFree(dE1);cudaFree(dKP);cudaFree(dST);cudaFree(dRR);cudaFree(dCET);cudaFree(dFC);
      return ms;
   };
   printf("=== BeamDyn GEBT 弹性内力 GPU 批量 benchmark (RTX5090) ===\n");
   double md=bench(U,E10,E1,KP,ST,RR,CET,"DOUBLE");
   double mf=bench(Uf,E10f,E1f,KPf,STf,RRf,CETf,"FLOAT");
   printf("  float vs double 加速: %.2fx\n",md/mf);

   // ---------- 2) 可微: 解析雅可比 vs 有限差分 ----------
   printf("=== BeamDyn 弹性内力可微: 解析 dFc/deee vs 有限差分 ===\n");
   double u0[6]={0.01,-0.005,0.4,0.08,-0.04,0.12},e10[3]={0,0,1},e1[3]={0.012,0.018,1.003},kp[3]={0.011,-0.022,0.006};
   double St[36]; for(int a=0;a<36;a++)St[a]=0; for(int a=0;a<6;a++)St[a+a*6]=1e6*(a+1); St[0+4*6]=3e5;St[4+0*6]=3e5;
   double cc0[3]={0.06,-0.09,0.11},RR0[9]; crvR(cc0,RR0); double cet=7e6;
   // 当前 eee, e1s, k1s
   double Rm[9]; crvR(u0+3,Rm); double Rx[3]; for(int a=0;a<3;a++)Rx[a]=Rm[a]*e10[0]+Rm[a+3]*e10[1]+Rm[a+6]*e10[2];
   double eee[6]={e1[0]-Rx[0],e1[1]-Rx[1],e1[2]-Rx[2],kp[0],kp[1],kp[2]};
   double z[3]={RR0[6],RR0[7],RR0[8]};
   double e1s=z[0]*eee[0]+z[1]*eee[1]+z[2]*eee[2], k1s=z[0]*eee[3]+z[1]*eee[4]+z[2]*eee[5];
   double Jan[36]; jac_analytic(St,z,cet,e1s,k1s,Jan);
   // 有限差分: 直接扰动 eee 重算 Fc (绕过 uuu/E1, 用 fcfd 的 eee 等价路径: 这里直接构造内联)
   auto fc_from_eee=[&](const double* ee,double* Fc){
      double fff[6]; for(int a=0;a<6;a++){double su=0;for(int b=0;b<6;b++)su+=St[a+b*6]*ee[b];fff[a]=su;}
      double E1s=z[0]*ee[0]+z[1]*ee[1]+z[2]*ee[2], K1s=z[0]*ee[3]+z[1]*ee[4]+z[2]*ee[5];
      Fc[0]=fff[0]+0.5*cet*K1s*K1s*z[0];Fc[1]=fff[1]+0.5*cet*K1s*K1s*z[1];Fc[2]=fff[2]+0.5*cet*K1s*K1s*z[2];
      Fc[3]=fff[3]+cet*E1s*K1s*z[0];Fc[4]=fff[4]+cet*E1s*K1s*z[1];Fc[5]=fff[5]+cet*E1s*K1s*z[2];
   };
   double maxe=0; double h=1e-6;
   for(int b=0;b<6;b++){
      double ep[6],em[6]; for(int k=0;k<6;k++){ep[k]=eee[k];em[k]=eee[k];} ep[b]+=h; em[b]-=h;
      double Fp[6],Fm[6]; fc_from_eee(ep,Fp); fc_from_eee(em,Fm);
      for(int a=0;a<6;a++){ double fd=(Fp[a]-Fm[a])/(2*h); maxe=fmax(maxe,fabs(fd-Jan[a+b*6])); }
   }
   printf("  解析雅可比 vs 中心差分 最大误差 = %.3e (应~机器精度×量级, 证明可微正确)\n",maxe);
   printf("  -> dFc/deee 解析可微可用于: 截面刚度优化、叶片结构反演、数据同化的梯度\n");
   return 0;
}
