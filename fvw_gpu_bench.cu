// FVW ui_seg Biot-Savart: CPU vs GPU(RTX5090). 测真实 OLAF 尾流 + 合成大规模(展示 GPU 在大 N^2 的加速)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define PIc 3.14159265358979323846

// 单段诱导(device+host 共用)
__device__ __host__ inline void seg_uind(double c0,double c1,double c2,const double*P1,const double*P2,
    double G,int Reg,double rp,double&ux,double&uy,double&uz){
    const double PREC=2.220446049250313e-16/100.0,MINDENOM=0.0,MIN_EXP=-10.0,fpi=0.25/PIc;
    double xa=c0-P1[0],ya=c1-P1[1],za=c2-P1[2], xb=c0-P2[0],yb=c1-P2[1],zb=c2-P2[2];
    double na=sqrt(xa*xa+ya*ya+za*za),nb=sqrt(xb*xb+yb*yb+zb*zb);
    double den=na*nb*(na*nb+xa*xb+ya*yb+za*zb);
    if(den>PREC){ double cx=ya*zb-za*yb,cy=za*xb-xa*zb,cz=xa*yb-ya*xb; double no=cx*cx+cy*cy+cz*cz;
        if(no>PREC){ double r0=(xa-xb)*(xa-xb)+(ya-yb)*(ya-yb)+(za-zb)*(za-zb);
            if(r0>PREC){ double Kv;
                if(Reg==0) Kv=G*fpi*(na+nb)/(den+MINDENOM);
                else if(Reg==4) Kv=G*fpi*(na+nb)/(den+rp*rp*r0+MINDENOM);
                else{ double rb=(no/r0)/(rp*rp),Kr;
                    if(Reg==1) Kr=(rb<1.0)?rb:1.0;
                    else if(Reg==2){ double ev=-1.25643*rb; Kr=(ev<MIN_EXP)?1.0:1.0-exp(ev); }
                    else Kr=rb/sqrt(1.0+rb*rb);
                    Kv=G*fpi*Kr*(na+nb)/(den+MINDENOM); }
                ux+=Kv*cx; uy+=Kv*cy; uz+=Kv*cz; } } }
}
void cpu_uiseg(int cs,int ce,const double*CPs,int ss,int se,const double*SP,const int*SC,const double*SG,int Reg,const double*RP,double*U){
    for(int icp=cs;icp<=ce;icp++){ double ux=0,uy=0,uz=0; const double*CP=&CPs[(icp-1)*3];
        for(int is=ss;is<=se;is++) seg_uind(CP[0],CP[1],CP[2],&SP[(SC[(is-1)*4]-1)*3],&SP[(SC[(is-1)*4+1]-1)*3],SG[is-1],Reg,RP[is-1],ux,uy,uz);
        U[(icp-1)*3]=ux;U[(icp-1)*3+1]=uy;U[(icp-1)*3+2]=uz; } }
// GPU A: 每线程一个 CP
__global__ void k_thread(int cs,int ce,const double*CPs,int ss,int se,const double*SP,const int*SC,const double*SG,int Reg,const double*RP,double*U){
    int icp=blockIdx.x*blockDim.x+threadIdx.x+cs; if(icp>ce)return; double ux=0,uy=0,uz=0; const double*CP=&CPs[(icp-1)*3];
    for(int is=ss;is<=se;is++) seg_uind(CP[0],CP[1],CP[2],&SP[(SC[(is-1)*4]-1)*3],&SP[(SC[(is-1)*4+1]-1)*3],SG[is-1],Reg,RP[is-1],ux,uy,uz);
    U[(icp-1)*3]=ux;U[(icp-1)*3+1]=uy;U[(icp-1)*3+2]=uz; }
// GPU B: 每 block 一个 CP, block 内线程分段 + 归约(高占用)
__global__ void k_block(int cs,int ce,const double*CPs,int ss,int se,const double*SP,const int*SC,const double*SG,int Reg,const double*RP,double*U){
    int icp=blockIdx.x+cs; if(icp>ce)return; int tid=threadIdx.x; const double*CP=&CPs[(icp-1)*3];
    double ux=0,uy=0,uz=0;
    for(int is=ss+tid;is<=se;is+=blockDim.x) seg_uind(CP[0],CP[1],CP[2],&SP[(SC[(is-1)*4]-1)*3],&SP[(SC[(is-1)*4+1]-1)*3],SG[is-1],Reg,RP[is-1],ux,uy,uz);
    __shared__ double su[256],sv[256],sw[256]; su[tid]=ux;sv[tid]=uy;sw[tid]=uz; __syncthreads();
    for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s){su[tid]+=su[tid+s];sv[tid]+=sv[tid+s];sw[tid]+=sw[tid+s];} __syncthreads(); }
    if(tid==0){ U[(icp-1)*3]=su[0];U[(icp-1)*3+1]=sv[0];U[(icp-1)*3+2]=sw[0]; } }
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA err %s\n",cudaGetErrorString(e));exit(1);}}
struct Wake{int cs,ce,ss,se,Reg,nCP,nSP,nSeg; std::vector<double>CPs,SP,SG,RP; std::vector<int>SC;};
void bench(Wake&w,const char*tag){
    int nCP=w.nCP,nSP=w.nSP,nSeg=w.nSeg,nC=w.ce-w.cs+1,nS=w.se-w.ss+1;
    printf("\n[%s] nCP=%d nSeg=%d  N^2=%.2e  Reg=%d\n",tag,nC,nS,(double)nC*nS,w.Reg);
    std::vector<double> Uc(3*nCP,0); cudaEvent_t a,b; CK(cudaEventCreate(&a));CK(cudaEventCreate(&b)); float tc,t1,t2;
    cudaEventRecord(a); cpu_uiseg(w.cs,w.ce,w.CPs.data(),w.ss,w.se,w.SP.data(),w.SC.data(),w.SG.data(),w.Reg,w.RP.data(),Uc.data()); cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tc,a,b);
    double *dC,*dP,*dG,*dR,*dU; int*dS;
    CK(cudaMalloc(&dC,3*nCP*8));CK(cudaMalloc(&dP,3*nSP*8));CK(cudaMalloc(&dS,4*nSeg*4));CK(cudaMalloc(&dG,nSeg*8));CK(cudaMalloc(&dR,nSeg*8));CK(cudaMalloc(&dU,3*nCP*8));
    CK(cudaMemcpy(dC,w.CPs.data(),3*nCP*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dP,w.SP.data(),3*nSP*8,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS,w.SC.data(),4*nSeg*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dG,w.SG.data(),nSeg*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dR,w.RP.data(),nSeg*8,cudaMemcpyHostToDevice));
    int REP=20;
    k_thread<<<(nC+255)/256,256>>>(w.cs,w.ce,dC,w.ss,w.se,dP,dS,dG,w.Reg,dR,dU);CK(cudaDeviceSynchronize());
    cudaEventRecord(a); for(int r=0;r<REP;r++) k_thread<<<(nC+255)/256,256>>>(w.cs,w.ce,dC,w.ss,w.se,dP,dS,dG,w.Reg,dR,dU); cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&t1,a,b);t1/=REP;
    std::vector<double>U1(3*nCP);CK(cudaMemcpy(U1.data(),dU,3*nCP*8,cudaMemcpyDeviceToHost));
    k_block<<<nC,256>>>(w.cs,w.ce,dC,w.ss,w.se,dP,dS,dG,w.Reg,dR,dU);CK(cudaDeviceSynchronize());
    cudaEventRecord(a); for(int r=0;r<REP;r++) k_block<<<nC,256>>>(w.cs,w.ce,dC,w.ss,w.se,dP,dS,dG,w.Reg,dR,dU); cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&t2,a,b);t2/=REP;
    std::vector<double>U2(3*nCP);CK(cudaMemcpy(U2.data(),dU,3*nCP*8,cudaMemcpyDeviceToHost));
    double e1=0,e2=0; for(int i=3*(w.cs-1);i<3*w.ce;i++){double x=fabs(Uc[i]-U1[i]);if(x>e1)e1=x; double y=fabs(Uc[i]-U2[i]);if(y>e2)e2=y;}
    double fl=(double)nC*nS*60;
    printf("  CPU(1核)    : %8.3f ms  %.1f GFLOP/s\n",tc,fl/tc/1e6);
    printf("  GPU thread/CP: %8.3f ms  %.1f GFLOP/s  加速 %.1fx  误差%.1e\n",t1,fl/t1/1e6,tc/t1,e1);
    printf("  GPU block/CP : %8.3f ms  %.1f GFLOP/s  加速 %.1fx  误差%.1e\n",t2,fl/t2/1e6,tc/t2,e2);
    cudaFree(dC);cudaFree(dP);cudaFree(dS);cudaFree(dG);cudaFree(dR);cudaFree(dU);
}
int main(){
    // 1) 真实 OLAF 尾流
    FILE*fp=fopen("/data2/openfast_jax_v2/fvw_dump.bin","rb");
    if(fp){ int h[6];size_t rc=fread(h,4,6,fp);(void)rc; Wake w; w.cs=h[0];w.ce=h[1];w.ss=h[2];w.se=h[3];w.Reg=h[4]; int maxip=h[5];
        w.nCP=h[1];w.nSP=maxip;w.nSeg=h[3];
        w.CPs.resize(3*w.nCP);w.SP.resize(3*w.nSP);w.SC.resize(4*w.nSeg);w.SG.resize(w.nSeg);w.RP.resize(w.nSeg);
        rc=fread(w.CPs.data(),8,3*w.nCP,fp);rc=fread(w.SP.data(),8,3*w.nSP,fp);rc=fread(w.SC.data(),4,4*w.nSeg,fp);rc=fread(w.SG.data(),8,w.nSeg,fp);rc=fread(w.RP.data(),8,w.nSeg,fp);fclose(fp);
        bench(w,"真实 HelicalWake OLAF 尾流");
    } else printf("(无 fvw_dump.bin,跳过真实尾流)\n");
    // 2) 多机 OLAF 规模扫描(每机~150控制点+3180尾流段,N机尾流交互 → nCP/nSeg 随机数增长)
    int Ns[4]={1,5,15,30};
    for(int idx=0;idx<4;idx++){ int N=Ns[idx];
      Wake w; int nC=N*150, nS=N*3180; w.cs=1;w.ce=nC;w.ss=1;w.se=nS;w.Reg=1; w.nCP=nC;w.nSP=nS+1;w.nSeg=nS;
      w.CPs.resize(3*nC);w.SP.resize(3*(nS+1));w.SC.resize(4*nS);w.SG.resize(nS);w.RP.resize(nS);
      unsigned s=12345+N; auto rnd=[&](){ s=s*1103515245+12345; return ((s>>16)&0x7fff)/32768.0; };
      for(int i=0;i<3*nC;i++) w.CPs[i]=rnd()*100-50;
      for(int i=0;i<3*(nS+1);i++) w.SP[i]=rnd()*100-50;
      for(int i=0;i<nS;i++){ w.SC[i*4]=1+(int)(rnd()*nS); w.SC[i*4+1]=1+(int)(rnd()*nS); w.SC[i*4+2]=0;w.SC[i*4+3]=0; w.SG[i]=rnd()*2-1; w.RP[i]=0.1+rnd()*0.5; }
      char tag[80]; sprintf(tag,"%2d机 OLAF nCP=%d",N,nC);
      bench(w,tag);
    }
    return 0;
}
