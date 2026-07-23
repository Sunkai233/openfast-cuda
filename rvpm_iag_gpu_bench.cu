// 补充算法 GPU 优化: rVPM 高保真粒子涡(N² Gaussian 诱导,方向2 CFD-class) + IAG 状态空间动失速(5-state批量)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define PI 3.14159265358979323846
// ===== rVPM 单粒子受所有粒子诱导速度(Gaussian 正则,Alvarez-Ning) =====
__device__ __host__ inline void rvpm_one(int i,int N,const double*X,const double*G,const double*S,double&ux,double&uy,double&uz){
    double xi=X[i*3],yi=X[i*3+1],zi=X[i*3+2]; ux=0;uy=0;uz=0;
    const double fpi=1.0/(4*PI), s2=1.4142135623730951, sp2=0.7978845608028654;
    for(int j=0;j<N;j++){ if(j==i)continue;
        double dx=xi-X[j*3],dy=yi-X[j*3+1],dz=zi-X[j*3+2];
        double r2=dx*dx+dy*dy+dz*dz,r=sqrt(r2); if(r<1e-12)continue;
        double rho=r/S[j], g=erf(rho/s2)-sp2*rho*exp(-rho*rho*0.5);
        double K=-fpi*g/(r2*r), gx=G[j*3],gy=G[j*3+1],gz=G[j*3+2];
        ux+=K*(dy*gz-dz*gy); uy+=K*(dz*gx-dx*gz); uz+=K*(dx*gy-dy*gx);
    }
}
__global__ void k_rvpm_th(int N,const double*X,const double*G,const double*S,double*U){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return; double ux,uy,uz; rvpm_one(i,N,X,G,S,ux,uy,uz); U[i*3]=ux;U[i*3+1]=uy;U[i*3+2]=uz;
}
__global__ void k_rvpm_blk(int N,const double*X,const double*G,const double*S,double*U){
    int i=blockIdx.x; if(i>=N)return; int tid=threadIdx.x;
    double xi=X[i*3],yi=X[i*3+1],zi=X[i*3+2], ux=0,uy=0,uz=0;
    const double fpi=1.0/(4*PI), s2=1.4142135623730951, sp2=0.7978845608028654;
    for(int j=tid;j<N;j+=blockDim.x){ if(j==i)continue;
        double dx=xi-X[j*3],dy=yi-X[j*3+1],dz=zi-X[j*3+2]; double r2=dx*dx+dy*dy+dz*dz,r=sqrt(r2); if(r<1e-12)continue;
        double rho=r/S[j], g=erf(rho/s2)-sp2*rho*exp(-rho*rho*0.5); double K=-fpi*g/(r2*r), gx=G[j*3],gy=G[j*3+1],gz=G[j*3+2];
        ux+=K*(dy*gz-dz*gy); uy+=K*(dz*gx-dx*gz); uz+=K*(dx*gy-dy*gx);
    }
    __shared__ double su[256],sv[256],sw[256]; su[tid]=ux;sv[tid]=uy;sw[tid]=uz; __syncthreads();
    for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s){su[tid]+=su[tid+s];sv[tid]+=sv[tid+s];sw[tid]+=sw[tid+s];} __syncthreads(); }
    if(tid==0){U[i*3]=su[0];U[i*3+1]=sv[0];U[i*3+2]=sw[0];}
}
// ===== IAG 状态空间动失速 5-state deriv(Energies 2023 风格 lag 状态)=====
__device__ __host__ inline void iag_deriv(const double*x,double al,double U,double c,double*dx){
    const double T1=1.5,T2=5.0,b1=0.7,b2=0.53,A1=0.3,A2=0.7,cla=2*PI,Tf=3.0; double bt=2*U/c;
    dx[0]=-bt*b1*x[0]+bt*b1*A1*al; dx[1]=-bt*b2*x[1]+bt*b2*A2*al;
    double alE=al-x[0]-x[1]; dx[2]=(cla*alE-x[2])/T2; double fp=1.0-0.3*fabs(x[2]); dx[3]=(fp-x[3])/Tf; dx[4]=-x[4]/T1+alE/T1;
}
__global__ void k_iag(int n,const double*in,double*out){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return; const double*p=&in[i*7]; double dx[5];
    iag_deriv(p,p[5],p[6],3.0,dx); for(int k=0;k<5;k++) out[i*5+k]=dx[k]; }
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA err %s\n",cudaGetErrorString(e));exit(1);}}
int main(){
    cudaEvent_t a,b; CK(cudaEventCreate(&a));CK(cudaEventCreate(&b)); float tc,t1,t2; unsigned s=11; auto rnd=[&](){s=s*1103515245+12345;return((s>>16)&0x7fff)/32768.0;};
    printf("##### rVPM 高保真粒子涡(N² Gaussian 诱导,方向2 CFD-class)#####\n");
    for(int N : {2000,10000,40000}){
        std::vector<double> X(3*N),G(3*N),S(N),Uc(3*N),U1(3*N),U2(3*N);
        for(int i=0;i<N;i++){ X[i*3]=rnd()*100-50;X[i*3+1]=rnd()*100-50;X[i*3+2]=rnd()*100-50; G[i*3]=rnd()-0.5;G[i*3+1]=rnd()-0.5;G[i*3+2]=rnd()-0.5; S[i]=1+rnd(); }
        cudaEventRecord(a); for(int i=0;i<N;i++){double ux,uy,uz;rvpm_one(i,N,X.data(),G.data(),S.data(),ux,uy,uz);Uc[i*3]=ux;Uc[i*3+1]=uy;Uc[i*3+2]=uz;} cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tc,a,b);
        double*dX,*dG,*dS,*dU; CK(cudaMalloc(&dX,3*N*8));CK(cudaMalloc(&dG,3*N*8));CK(cudaMalloc(&dS,N*8));CK(cudaMalloc(&dU,3*N*8));
        CK(cudaMemcpy(dX,X.data(),3*N*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dG,G.data(),3*N*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dS,S.data(),N*8,cudaMemcpyHostToDevice));
        k_rvpm_th<<<(N+127)/128,128>>>(N,dX,dG,dS,dU);CK(cudaDeviceSynchronize());
        cudaEventRecord(a);for(int r=0;r<10;r++)k_rvpm_th<<<(N+127)/128,128>>>(N,dX,dG,dS,dU);cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&t1,a,b);t1/=10;
        CK(cudaMemcpy(U1.data(),dU,3*N*8,cudaMemcpyDeviceToHost));
        k_rvpm_blk<<<N,256>>>(N,dX,dG,dS,dU);CK(cudaDeviceSynchronize());
        cudaEventRecord(a);for(int r=0;r<10;r++)k_rvpm_blk<<<N,256>>>(N,dX,dG,dS,dU);cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&t2,a,b);t2/=10;
        CK(cudaMemcpy(U2.data(),dU,3*N*8,cudaMemcpyDeviceToHost));
        double e1=0,e2=0; for(int i=0;i<3*N;i++){double x=fabs(Uc[i]-U1[i]);if(x>e1)e1=x;double y=fabs(Uc[i]-U2[i]);if(y>e2)e2=y;}
        printf("  N=%5d粒子(N²=%.1e): CPU %.1fms | GPU thread %.2fms(%.0fx,误差%.0e) | GPU block %.3fms(%.0fx,误差%.0e)\n",N,(double)N*N,tc,t1,tc/t1,e1,t2,tc/t2,e2);
        cudaFree(dX);cudaFree(dG);cudaFree(dS);cudaFree(dU);
    }
    printf("\n##### IAG 状态空间动失速(5-state批量,参数扫描/多机)#####\n");
    for(int N : {1000000,8000000}){
        std::vector<double> in(7*N),oc(5*N),og(5*N);
        for(int i=0;i<N;i++){ for(int k=0;k<5;k++)in[i*7+k]=rnd()*0.2-0.1; in[i*7+5]=0.1+rnd()*0.3; in[i*7+6]=10+rnd()*20; }
        cudaEventRecord(a);for(int i=0;i<N;i++){double dx[5];iag_deriv(&in[i*7],in[i*7+5],in[i*7+6],3.0,dx);for(int k=0;k<5;k++)oc[i*5+k]=dx[k];}cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tc,a,b);
        double*di,*do_; CK(cudaMalloc(&di,7*N*8));CK(cudaMalloc(&do_,5*N*8));CK(cudaMemcpy(di,in.data(),7*N*8,cudaMemcpyHostToDevice));
        k_iag<<<(N+255)/256,256>>>(N,di,do_);CK(cudaDeviceSynchronize());
        cudaEventRecord(a);for(int r=0;r<10;r++)k_iag<<<(N+255)/256,256>>>(N,di,do_);cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&t1,a,b);t1/=10;
        CK(cudaMemcpy(og.data(),do_,5*N*8,cudaMemcpyDeviceToHost)); double e=0;for(int i=0;i<5*N;i++){double x=fabs(oc[i]-og[i]);if(x>e)e=x;}
        printf("  N=%d case: CPU %.1fms | GPU %.2fms(%.0fx,误差%.0e)\n",N,tc,t1,tc/t1,e); cudaFree(di);cudaFree(do_);
    }
    return 0;
}
