// 可微数据同化端到端(纯C++/CUDA,no jax): BEMT推力模型 + Gauss-Newton反演[风速V,桨距β] + GPU批量加速雅可比/蒙特卡洛UQ
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define PI 3.14159265358979323846
// 简化BEMT: 给定V/pitch/Omega算推力系数CT(固定点迭代+解析薄翼翼型),device+host共用
__device__ __host__ double bemt_ct(double V,double pitch,double Omega){
    const double rho=1.225,B=3,cla=2*PI,a0=-0.05,Cd0=0.01,R=63.0; const int nr=18;
    double T=0,A=PI*R*R;
    for(int i=0;i<nr;i++){
        double r=R*(i+0.5)/nr,dr=R/nr,chord=3.0*(1-0.6*r/R),twist=0.35*(1-r/R);
        double a=0.33,ap=0.0;
        for(int it=0;it<60;it++){
            double Vx=V*(1-a),Vy=Omega*r*(1+ap),phi=atan2(Vx,Vy);
            double al=phi-twist-pitch, Cl=cla*(al-a0); Cl=fmin(1.5,fmax(-1.5,Cl)); double Cd=Cd0+0.01*Cl*Cl;
            double cp=cos(phi),sp=sin(phi),Cx=Cl*cp+Cd*sp,Cy=Cl*sp-Cd*cp,sig=B*chord/(2*PI*r);
            double an=1.0/(4*sp*sp/(sig*Cx)+1.0), apn=1.0/(4*sp*cp/(sig*Cy)-1.0);
            a=0.6*a+0.4*an; ap=0.6*ap+0.4*apn;
        }
        double Vx=V*(1-a),Vy=Omega*r*(1+ap),W2=Vx*Vx+Vy*Vy,phi=atan2(Vx,Vy);
        double al=phi-twist-pitch,Cl=cla*(al-a0); Cl=fmin(1.5,fmax(-1.5,Cl)); double Cd=Cd0+0.01*Cl*Cl;
        double Cx=Cl*cos(phi)+Cd*sin(phi);
        T += 0.5*rho*W2*chord*Cx*B*dr;
    }
    return T/(0.5*rho*V*V*A);
}
// GPU批量: 每线程一个(样本×工况)的CT评估(用于雅可比/UQ)
__global__ void k_ct(int n,const double*V,const double*pit,const double*Om,double*ct){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return; ct[i]=bemt_ct(V[i],pit[i],Om[i]);
}
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA err %s\n",cudaGetErrorString(e));exit(1);}}
int NC=8; double Om[8]={0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}; // 8工况转速(rad/s)
// 单次 Gauss-Newton 标定(CPU,有限差分雅可比)
void calibrate(double*obs,double&V,double&beta,int verbose){
    V=9.0; beta=0.0; // 偏初值
    for(int it=0;it<8;it++){
        double JtJ[2][2]={{0,0},{0,0}},Jtr[2]={0,0},h=1e-4;
        for(int j=0;j<NC;j++){
            double r=bemt_ct(V,beta,Om[j])-obs[j];
            double jV=(bemt_ct(V+h,beta,Om[j])-bemt_ct(V-h,beta,Om[j]))/(2*h);
            double jB=(bemt_ct(V,beta+h,Om[j])-bemt_ct(V,beta-h,Om[j]))/(2*h);
            JtJ[0][0]+=jV*jV; JtJ[0][1]+=jV*jB; JtJ[1][0]+=jB*jV; JtJ[1][1]+=jB*jB;
            Jtr[0]+=jV*r; Jtr[1]+=jB*r;
        }
        double det=JtJ[0][0]*JtJ[1][1]-JtJ[0][1]*JtJ[1][0];
        double dV=-( JtJ[1][1]*Jtr[0]-JtJ[0][1]*Jtr[1])/det, dB=-(-JtJ[1][0]*Jtr[0]+JtJ[0][0]*Jtr[1])/det;
        V+=dV; beta+=dB;
        if(verbose) printf("  iter%d: V=%.4f beta=%.4f° |dθ|=%.2e\n",it,V,beta*180/PI,sqrt(dV*dV+dB*dB));
    }
}
int main(){
    double Vt=11.4, bt=2.0*PI/180; // 真参数
    double obs[8]; for(int j=0;j<NC;j++) obs[j]=bemt_ct(Vt,bt,Om[j]);
    printf("===== 可微数据同化: 从8工况推力反演[风速V, 桨距β] =====\n真值: V=%.2f m/s, β=%.2f°\n",Vt,bt*180/PI);
    double V,b; calibrate(obs,V,b,1);
    printf("反演: V=%.4f(误差%.2f%%) β=%.4f°(误差%.3f°)\n",V,fabs(V-Vt)/Vt*100,b*180/PI,fabs(b-bt)*180/PI);
    // GPU批量UQ: 1万次蒙特卡洛(不同测量噪声) → 参数后验分布,每个MC需GN(8工况×8迭代×4差分=256评估)
    int NMC=10000, NE=NMC*NC; // 简化:批量评估 NMC×NC 个CT(展示GPU加速核心算子)
    std::vector<double> hV(NE),hP(NE),hO(NE),hC(NE);
    unsigned s=7; auto rnd=[&](){s=s*1103515245+12345;return((s>>16)&0x7fff)/32768.0;};
    for(int m=0;m<NMC;m++) for(int j=0;j<NC;j++){ int i=m*NC+j; hV[i]=9+rnd()*5; hP[i]=rnd()*0.1; hO[i]=Om[j]; }
    cudaEvent_t a,bb; CK(cudaEventCreate(&a));CK(cudaEventCreate(&bb)); float tc,tg;
    std::vector<double> cc(NE);
    cudaEventRecord(a); for(int i=0;i<NE;i++) cc[i]=bemt_ct(hV[i],hP[i],hO[i]); cudaEventRecord(bb);CK(cudaEventSynchronize(bb));cudaEventElapsedTime(&tc,a,bb);
    double *dV,*dP,*dO,*dC; CK(cudaMalloc(&dV,NE*8));CK(cudaMalloc(&dP,NE*8));CK(cudaMalloc(&dO,NE*8));CK(cudaMalloc(&dC,NE*8));
    CK(cudaMemcpy(dV,hV.data(),NE*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dP,hP.data(),NE*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dO,hO.data(),NE*8,cudaMemcpyHostToDevice));
    k_ct<<<(NE+255)/256,256>>>(NE,dV,dP,dO,dC);CK(cudaDeviceSynchronize());
    cudaEventRecord(a); for(int r=0;r<10;r++) k_ct<<<(NE+255)/256,256>>>(NE,dV,dP,dO,dC); cudaEventRecord(bb);CK(cudaEventSynchronize(bb));cudaEventElapsedTime(&tg,a,bb);tg/=10;
    CK(cudaMemcpy(hC.data(),dC,NE*8,cudaMemcpyDeviceToHost)); double e=0; for(int i=0;i<NE;i++){double x=fabs(cc[i]-hC[i]);if(x>e)e=x;}
    printf("\n===== GPU批量(蒙特卡洛UQ核心: %d次BEMT评估)=====\n",NE);
    printf("CPU串行 %.1fms  GPU %.2fms  加速 %.0fx  CPU-GPU误差%.1e\n",tc,tg,tc/tg,e);
    return 0;
}
