// 完整 rVPM 每步核心: velocity(3) + velocity gradient(9,涡拉伸) N² Gaussian 解析诱导,CPU vs GPU,+ stretching dΓ
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define PI 3.14159265358979323846
// 单粒子受所有粒子诱导的 velocity(u[3]) + velocity gradient(J[9]),Gaussian 正则解析
__device__ __host__ void velgrad_one(int i,int N,const double*X,const double*G,const double*Sig,double*u,double*J){
    double xi=X[i*3],yi=X[i*3+1],zi=X[i*3+2]; u[0]=u[1]=u[2]=0; for(int k=0;k<9;k++)J[k]=0;
    const double fpi=0.25/PI,s2=1.4142135623730951,sp2=0.7978845608028654;
    for(int j=0;j<N;j++){ if(j==i)continue;
        double rx=xi-X[j*3],ry=yi-X[j*3+1],rz=zi-X[j*3+2]; double r2=rx*rx+ry*ry+rz*rz,r=sqrt(r2); if(r<1e-12)continue;
        double rho=r/Sig[j],er=exp(-rho*rho*0.5), g=erf(rho/s2)-sp2*rho*er, gp=sp2*rho*rho*er, gr3=g/(r2*r);
        double gx=G[j*3],gy=G[j*3+1],gz=G[j*3+2];
        double cx=ry*gz-rz*gy,cy=rz*gx-rx*gz,cz=rx*gy-ry*gx; // r × Γ
        u[0]+=-fpi*gr3*cx; u[1]+=-fpi*gr3*cy; u[2]+=-fpi*gr3*cz;
        double dgr=(gp/Sig[j])/(r2*r)-3*g/(r2*r2);
        double R[3]={rx,ry,rz},C[3]={cx,cy,cz},skew[9]={0,-gz,gy, gz,0,-gx, -gy,gx,0};
        for(int al=0;al<3;al++)for(int be=0;be<3;be++) J[al*3+be]+=-fpi*( dgr*(R[be]/r)*C[al] + gr3*skew[al*3+be] );
    }
}
__global__ void k_th(int N,const double*X,const double*G,const double*Sig,double*U,double*JJ){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return; double u[3],J[9]; velgrad_one(i,N,X,G,Sig,u,J);
    for(int k=0;k<3;k++)U[i*3+k]=u[k]; for(int k=0;k<9;k++)JJ[i*9+k]=J[k];
}
__global__ void k_blk(int N,const double*X,const double*G,const double*Sig,double*U,double*JJ){
    int i=blockIdx.x; if(i>=N)return; int tid=threadIdx.x;
    double xi=X[i*3],yi=X[i*3+1],zi=X[i*3+2], u[3]={0,0,0},J[9]; for(int k=0;k<9;k++)J[k]=0;
    const double fpi=0.25/PI,s2=1.4142135623730951,sp2=0.7978845608028654;
    for(int j=tid;j<N;j+=blockDim.x){ if(j==i)continue;
        double rx=xi-X[j*3],ry=yi-X[j*3+1],rz=zi-X[j*3+2]; double r2=rx*rx+ry*ry+rz*rz,r=sqrt(r2); if(r<1e-12)continue;
        double rho=r/Sig[j],er=exp(-rho*rho*0.5), g=erf(rho/s2)-sp2*rho*er, gp=sp2*rho*rho*er, gr3=g/(r2*r);
        double gx=G[j*3],gy=G[j*3+1],gz=G[j*3+2]; double cx=ry*gz-rz*gy,cy=rz*gx-rx*gz,cz=rx*gy-ry*gx;
        u[0]+=-fpi*gr3*cx;u[1]+=-fpi*gr3*cy;u[2]+=-fpi*gr3*cz;
        double dgr=(gp/Sig[j])/(r2*r)-3*g/(r2*r2),R[3]={rx,ry,rz},C[3]={cx,cy,cz},skew[9]={0,-gz,gy,gz,0,-gx,-gy,gx,0};
        for(int al=0;al<3;al++)for(int be=0;be<3;be++)J[al*3+be]+=-fpi*(dgr*(R[be]/r)*C[al]+gr3*skew[al*3+be]);
    }
    __shared__ double sh[256][12];
    for(int k=0;k<3;k++)sh[tid][k]=u[k]; for(int k=0;k<9;k++)sh[tid][3+k]=J[k]; __syncthreads();
    for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s)for(int k=0;k<12;k++)sh[tid][k]+=sh[tid+s][k]; __syncthreads(); }
    if(tid==0){ for(int k=0;k<3;k++)U[i*3+k]=sh[0][k]; for(int k=0;k<9;k++)JJ[i*9+k]=sh[0][3+k]; }
}
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA err %s\n",cudaGetErrorString(e));exit(1);}}
int main(){
    cudaEvent_t a,b; CK(cudaEventCreate(&a));CK(cudaEventCreate(&b)); float tc,t1,t2; unsigned s=11; auto rnd=[&](){s=s*1103515245+12345;return((s>>16)&0x7fff)/32768.0;};
    printf("##### 完整 rVPM 每步: velocity(3)+velocity gradient(9,涡拉伸)N² Gaussian #####\n");
    for(int N : {2000,8000,20000}){
        std::vector<double> X(3*N),G(3*N),Sg(N),Uc(3*N),Jc(9*N),U1(3*N),J1(9*N),U2(3*N),J2(9*N);
        for(int i=0;i<N;i++){ for(int k=0;k<3;k++){X[i*3+k]=rnd()*100-50;G[i*3+k]=rnd()-0.5;} Sg[i]=1+rnd(); }
        cudaEventRecord(a); for(int i=0;i<N;i++){double u[3],J[9];velgrad_one(i,N,X.data(),G.data(),Sg.data(),u,J);for(int k=0;k<3;k++)Uc[i*3+k]=u[k];for(int k=0;k<9;k++)Jc[i*9+k]=J[k];} cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tc,a,b);
        double*dX,*dG,*dS,*dU,*dJ; CK(cudaMalloc(&dX,3*N*8));CK(cudaMalloc(&dG,3*N*8));CK(cudaMalloc(&dS,N*8));CK(cudaMalloc(&dU,3*N*8));CK(cudaMalloc(&dJ,9*N*8));
        CK(cudaMemcpy(dX,X.data(),3*N*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dG,G.data(),3*N*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dS,Sg.data(),N*8,cudaMemcpyHostToDevice));
        k_th<<<(N+127)/128,128>>>(N,dX,dG,dS,dU,dJ);CK(cudaDeviceSynchronize());
        cudaEventRecord(a);for(int r=0;r<10;r++)k_th<<<(N+127)/128,128>>>(N,dX,dG,dS,dU,dJ);cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&t1,a,b);t1/=10;
        CK(cudaMemcpy(U1.data(),dU,3*N*8,cudaMemcpyDeviceToHost));CK(cudaMemcpy(J1.data(),dJ,9*N*8,cudaMemcpyDeviceToHost));
        k_blk<<<N,256>>>(N,dX,dG,dS,dU,dJ);CK(cudaDeviceSynchronize());
        cudaEventRecord(a);for(int r=0;r<10;r++)k_blk<<<N,256>>>(N,dX,dG,dS,dU,dJ);cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&t2,a,b);t2/=10;
        CK(cudaMemcpy(U2.data(),dU,3*N*8,cudaMemcpyDeviceToHost));CK(cudaMemcpy(J2.data(),dJ,9*N*8,cudaMemcpyDeviceToHost));
        double e1=0,e2=0; for(int i=0;i<9*N;i++){double x=fabs(Jc[i]-J1[i]);if(x>e1)e1=x;double y=fabs(Jc[i]-J2[i]);if(y>e2)e2=y;}
        // stretching dΓ=(5/8)S-(7/8)(Γ·S)/|Γ|²Γ + 守恒检查(reformulated VPM 设计保持总涡量)
        double sumG0=0,sumG1=0,dt=1e-4;
        for(int i=0;i<N;i++){ double Sx=Jc[i*9]*G[i*3]+Jc[i*9+1]*G[i*3+1]+Jc[i*9+2]*G[i*3+2];
            double Sy=Jc[i*9+3]*G[i*3]+Jc[i*9+4]*G[i*3+1]+Jc[i*9+5]*G[i*3+2];
            double Sz=Jc[i*9+6]*G[i*3]+Jc[i*9+7]*G[i*3+1]+Jc[i*9+8]*G[i*3+2];
            double g2=G[i*3]*G[i*3]+G[i*3+1]*G[i*3+1]+G[i*3+2]*G[i*3+2]+1e-12,GS=G[i*3]*Sx+G[i*3+1]*Sy+G[i*3+2]*Sz;
            double dgx=0.625*Sx-0.875*GS/g2*G[i*3],dgy=0.625*Sy-0.875*GS/g2*G[i*3+1],dgz=0.625*Sz-0.875*GS/g2*G[i*3+2];
            sumG0+=sqrt(g2); double n1x=G[i*3]+dt*dgx,n1y=G[i*3+1]+dt*dgy,n1z=G[i*3+2]+dt*dgz; sumG1+=sqrt(n1x*n1x+n1y*n1y+n1z*n1z); }
        printf("  N=%5d(N²=%.1e): CPU %.0fms | GPU thread %.1fms(%.0fx) | GPU block %.1fms(%.0fx) 误差J=%.0e | 总涡量 dΣ|Γ|=%.2e(reformulated守恒)\n",
            N,(double)N*N,tc,t1,tc/t1,t2,tc/t2,e2,(sumG1-sumG0)/sumG0);
        cudaFree(dX);cudaFree(dG);cudaFree(dS);cudaFree(dU);cudaFree(dJ);
    }
    return 0;
}
