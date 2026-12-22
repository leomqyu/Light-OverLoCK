SHA256 = '1ff3937ecdd53eefa7714ee27df8f81adeee04bda7748f21747f00ee5ee85fea'
LIBRARIES = ('libgf108.so', 'libgf135.so', 'libgf138.so', 'libgf143.so', 'libgf153.so', 'libgf159.so', 'libgf162.so', 'libgf173.so', 'libgf175.so', 'libgf178.so', 'libgf188.so', 'libgf189.so', 'libgf225.so', 'libgf27.so', 'libgf3.so', 'libgf35.so', 'libgf379.so', 'libgf3q2.so', 'libgf418.so', 'libgf420.so', 'libgf44.so', 'libgf442.so', 'libgf443.so', 'libgf445.so', 'libgf446.so', 'libgf451.so', 'libgf460.so', 'libgf461.so', 'libgf463.so', 'libgf466.so', 'libgf467.so', 'libgf481.so', 'libgf488.so', 'libgf492.so', 'libgf495.so', 'libgf4two.so', 'libgf504.so', 'libgf506.so', 'libgf53.so', 'libgf613.so', 'libgf650.so', 'libgf651.so', 'libgf655.so', 'libgf656.so', 'libgf660.so', 'libgf80.so', 'libgf95.so')


def load():
    import gf663_model
    return gf663_model.load("B")


CUDA = {
    'libgf138.so': r"""
#include <cuda_runtime.h>
#include <stdint.h>
template<int G,int L,bool Edge,int U>
__global__ void down138(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ B,float* __restrict__ Y,int A,int D,int C,int H,int jobs){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=jobs)return;
    constexpr int P=(L==7?0:7);
    constexpr int SC=Edge?1:L-1;
    int c=id%C, j=id/C, h=Edge?P:(j%SC+(L==7?1:0));
    j/=SC;
    int d=j%D,ba=j/D,a=ba%A,b=ba/A;
    int T=(D+G-1)*L*C;
    int64_t src=(int64_t(b*(A+G-1)+a)*L)*T+(d*L+h)*C+c;
    X+=src;
    W+=h*C+c;
    float z[L]={};
    if(h==1)z[1]=B[c];
    #pragma unroll U
    for(int t=0;t<G;t++){
        #pragma unroll
        for(int k=(Edge?(L==7?1:G-1):0);k<G;k++){
            #pragma unroll
            for(int q=0;q<L;q++){
                if(q!=P || t>=(L==7?1:G-1)){
                    float f=X[(t*L+q)*T+k*L*C];
                    float w=W[((t*G+k)*8+q)*8*C];
                    z[q]=__fmaf_rn(f,w,z[q]);
                }
            }
        }
    }
    float s=z[1]+z[2],p=z[1]-z[2],q=z[3]+z[4],e=z[3]-z[4],g=z[5]+z[6],f=z[5]-z[6];
    float v[4]={(z[0]+s)+(q+g),__fmaf_rn(f,.5f,__fmaf_rn(e,2.f,p)),__fmaf_rn(g,.25f,__fmaf_rn(q,4.f,s)),__fmaf_rn(f,.125f,__fmaf_rn(e,8.f,p))};
    if constexpr(L==8)v[3]+=z[7];
    Y+=(int64_t(b)*H+a*4)*D*L*C+(d*L+h)*C+c;
    #pragma unroll
    for(int i=0;i<4;i++)if(a*4+i<H)Y[i*D*L*C]=v[i];
}
template<int G,int L,int U>
int launch(float*x,float*w,float*b,float*y,int batch,int H,int A,int D,int C,int nt,cudaStream_t st){
    int jobs=batch*A*D*C;
    down138<G,L,false,U><<<(jobs*(L-1)+nt-1)/nt,nt,0,st>>>(x,w,b,y,A,D,C,H,jobs*(L-1));
    down138<G,L,true,U><<<(jobs+nt-1)/nt,nt,0,st>>>(x,w,b,y,A,D,C,H,jobs);
    return cudaGetLastError();
}
extern "C" int fuse138(float*x,float*w,float*b,float*y,int k,int batch,int H,int A,int D,int C,int opt,cudaStream_t st){
   int nt=32<<(opt%4);
#define RUN(K,G,L) if(k==K){if(opt<4)return launch<G,L,1>(x,w,b,y,batch,H,A,D,C,nt,st);return launch<G,L,G>(x,w,b,y,batch,H,A,D,C,nt,st);}
   RUN(7,2,7); RUN(9,2,8); RUN(11,3,7); RUN(13,3,8);
   return -1;
}
""",
    'libgf143.so': r"""#include <cuda_runtime.h>
#include <stdint.h>

template<int V,int T>
__global__ void front143_0(const float* __restrict__ X,float* __restrict__ Y,int m,int n,int depth,int rows,int s0,int s1){
    constexpr int A=10,B=8,C=4,D=2,R=115,S=51,BD=B*D;
    extern __shared__ float sm[];
    int tid=threadIdx.x,tx=tid%V,idx=blockIdx.x*V+tx,i=idx/n,u=idx%n;
    if(depth==2){u=tx%(V/4)+tx/(V/4)*(n/4)+(idx%n)/V*(V/4);idx=i*n+u;}
    int colstep=n>>depth;
    bool adjust=(i/(m>>depth))%2==1 && (u/colstep)%2==0;
    int pitch=m*n;
    for(int e=tid/V;e<BD;e+=T/V){
        int base=e/D*m+i;
        auto w=sm+e*V+tx;

int r0=base+0*B*m;auto x0=X+int64_t(r0/rows)*s0+(r0%rows)*s1+(e%D)*n+u;
float t1=x0[0*D*n];
float t2=x0[1*D*n];
float t3=x0[2*D*n];
float t4=x0[3*D*n];
int r1=base+1*B*m;auto x1=X+int64_t(r1/rows)*s0+(r1%rows)*s1+(e%D)*n+u;
float t5=x1[0*D*n];
float t6=x1[1*D*n];
float t7=x1[2*D*n];
float t8=x1[3*D*n];
int r2=base+2*B*m;auto x2=X+int64_t(r2/rows)*s0+(r2%rows)*s1+(e%D)*n+u;
float t9=x2[0*D*n];
float t10=x2[1*D*n];
float t11=x2[2*D*n];
float t12=x2[3*D*n];
int r3=base+3*B*m;auto x3=X+int64_t(r3/rows)*s0+(r3%rows)*s1+(e%D)*n+u;
float t13=x3[0*D*n];
float t14=x3[1*D*n];
float t15=x3[2*D*n];
float t16=x3[3*D*n];
int r4=base+4*B*m;auto x4=X+int64_t(r4/rows)*s0+(r4%rows)*s1+(e%D)*n+u;
float t17=x4[0*D*n];
float t18=x4[1*D*n];
float t19=x4[2*D*n];
float t20=x4[3*D*n];
int r5=base+5*B*m;auto x5=X+int64_t(r5/rows)*s0+(r5%rows)*s1+(e%D)*n+u;
float t21=x5[0*D*n];
float t22=x5[1*D*n];
float t23=x5[2*D*n];
float t24=x5[3*D*n];
int r6=base+6*B*m;auto x6=X+int64_t(r6/rows)*s0+(r6%rows)*s1+(e%D)*n+u;
float t25=x6[0*D*n];
float t26=x6[1*D*n];
float t27=x6[2*D*n];
float t28=x6[3*D*n];
int r7=base+7*B*m;auto x7=X+int64_t(r7/rows)*s0+(r7%rows)*s1+(e%D)*n+u;
float t29=x7[0*D*n];
float t30=x7[1*D*n];
float t31=x7[2*D*n];
float t32=x7[3*D*n];
int r8=base+8*B*m;auto x8=X+int64_t(r8/rows)*s0+(r8%rows)*s1+(e%D)*n+u;
float t33=x8[0*D*n];
float t34=x8[1*D*n];
float t35=x8[2*D*n];
float t36=x8[3*D*n];
int r9=base+9*B*m;auto x9=X+int64_t(r9/rows)*s0+(r9%rows)*s1+(e%D)*n+u;
float t37=x9[0*D*n];
float t38=x9[1*D*n];
float t39=x9[2*D*n];
float t40=x9[3*D*n];
if(depth==1){if(adjust){
t1+=x0[0*D*n+colstep];
t2+=x0[1*D*n+colstep];
t3+=x0[2*D*n+colstep];
t4+=x0[3*D*n+colstep];
t5+=x1[0*D*n+colstep];
t6+=x1[1*D*n+colstep];
t7+=x1[2*D*n+colstep];
t8+=x1[3*D*n+colstep];
t9+=x2[0*D*n+colstep];
t10+=x2[1*D*n+colstep];
t11+=x2[2*D*n+colstep];
t12+=x2[3*D*n+colstep];
t13+=x3[0*D*n+colstep];
t14+=x3[1*D*n+colstep];
t15+=x3[2*D*n+colstep];
t16+=x3[3*D*n+colstep];
t17+=x4[0*D*n+colstep];
t18+=x4[1*D*n+colstep];
t19+=x4[2*D*n+colstep];
t20+=x4[3*D*n+colstep];
t21+=x5[0*D*n+colstep];
t22+=x5[1*D*n+colstep];
t23+=x5[2*D*n+colstep];
t24+=x5[3*D*n+colstep];
t25+=x6[0*D*n+colstep];
t26+=x6[1*D*n+colstep];
t27+=x6[2*D*n+colstep];
t28+=x6[3*D*n+colstep];
t29+=x7[0*D*n+colstep];
t30+=x7[1*D*n+colstep];
t31+=x7[2*D*n+colstep];
t32+=x7[3*D*n+colstep];
t33+=x8[0*D*n+colstep];
t34+=x8[1*D*n+colstep];
t35+=x8[2*D*n+colstep];
t36+=x8[3*D*n+colstep];
t37+=x9[0*D*n+colstep];
t38+=x9[1*D*n+colstep];
t39+=x9[2*D*n+colstep];
t40+=x9[3*D*n+colstep];
}}else{
if(i>=m/2){
float z0=__shfl_xor_sync(__activemask(),t1,V/2,V);if(tx<V/2)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/2,V);if(tx<V/2)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/2,V);if(tx<V/2)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/2,V);if(tx<V/2)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/2,V);if(tx<V/2)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/2,V);if(tx<V/2)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/2,V);if(tx<V/2)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/2,V);if(tx<V/2)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/2,V);if(tx<V/2)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/2,V);if(tx<V/2)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/2,V);if(tx<V/2)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/2,V);if(tx<V/2)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/2,V);if(tx<V/2)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/2,V);if(tx<V/2)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/2,V);if(tx<V/2)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/2,V);if(tx<V/2)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/2,V);if(tx<V/2)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/2,V);if(tx<V/2)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/2,V);if(tx<V/2)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/2,V);if(tx<V/2)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/2,V);if(tx<V/2)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/2,V);if(tx<V/2)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/2,V);if(tx<V/2)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/2,V);if(tx<V/2)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/2,V);if(tx<V/2)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/2,V);if(tx<V/2)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/2,V);if(tx<V/2)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/2,V);if(tx<V/2)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/2,V);if(tx<V/2)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/2,V);if(tx<V/2)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/2,V);if(tx<V/2)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/2,V);if(tx<V/2)t32+=z31;
float z32=__shfl_xor_sync(__activemask(),t33,V/2,V);if(tx<V/2)t33+=z32;
float z33=__shfl_xor_sync(__activemask(),t34,V/2,V);if(tx<V/2)t34+=z33;
float z34=__shfl_xor_sync(__activemask(),t35,V/2,V);if(tx<V/2)t35+=z34;
float z35=__shfl_xor_sync(__activemask(),t36,V/2,V);if(tx<V/2)t36+=z35;
float z36=__shfl_xor_sync(__activemask(),t37,V/2,V);if(tx<V/2)t37+=z36;
float z37=__shfl_xor_sync(__activemask(),t38,V/2,V);if(tx<V/2)t38+=z37;
float z38=__shfl_xor_sync(__activemask(),t39,V/2,V);if(tx<V/2)t39+=z38;
float z39=__shfl_xor_sync(__activemask(),t40,V/2,V);if(tx<V/2)t40+=z39;
}if((i/(m/4))%2){
float z0=__shfl_xor_sync(__activemask(),t1,V/4,V);if(tx%(V/2)<V/4)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/4,V);if(tx%(V/2)<V/4)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/4,V);if(tx%(V/2)<V/4)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/4,V);if(tx%(V/2)<V/4)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/4,V);if(tx%(V/2)<V/4)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/4,V);if(tx%(V/2)<V/4)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/4,V);if(tx%(V/2)<V/4)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/4,V);if(tx%(V/2)<V/4)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/4,V);if(tx%(V/2)<V/4)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/4,V);if(tx%(V/2)<V/4)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/4,V);if(tx%(V/2)<V/4)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/4,V);if(tx%(V/2)<V/4)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/4,V);if(tx%(V/2)<V/4)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/4,V);if(tx%(V/2)<V/4)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/4,V);if(tx%(V/2)<V/4)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/4,V);if(tx%(V/2)<V/4)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/4,V);if(tx%(V/2)<V/4)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/4,V);if(tx%(V/2)<V/4)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/4,V);if(tx%(V/2)<V/4)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/4,V);if(tx%(V/2)<V/4)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/4,V);if(tx%(V/2)<V/4)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/4,V);if(tx%(V/2)<V/4)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/4,V);if(tx%(V/2)<V/4)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/4,V);if(tx%(V/2)<V/4)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/4,V);if(tx%(V/2)<V/4)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/4,V);if(tx%(V/2)<V/4)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/4,V);if(tx%(V/2)<V/4)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/4,V);if(tx%(V/2)<V/4)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/4,V);if(tx%(V/2)<V/4)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/4,V);if(tx%(V/2)<V/4)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/4,V);if(tx%(V/2)<V/4)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/4,V);if(tx%(V/2)<V/4)t32+=z31;
float z32=__shfl_xor_sync(__activemask(),t33,V/4,V);if(tx%(V/2)<V/4)t33+=z32;
float z33=__shfl_xor_sync(__activemask(),t34,V/4,V);if(tx%(V/2)<V/4)t34+=z33;
float z34=__shfl_xor_sync(__activemask(),t35,V/4,V);if(tx%(V/2)<V/4)t35+=z34;
float z35=__shfl_xor_sync(__activemask(),t36,V/4,V);if(tx%(V/2)<V/4)t36+=z35;
float z36=__shfl_xor_sync(__activemask(),t37,V/4,V);if(tx%(V/2)<V/4)t37+=z36;
float z37=__shfl_xor_sync(__activemask(),t38,V/4,V);if(tx%(V/2)<V/4)t38+=z37;
float z38=__shfl_xor_sync(__activemask(),t39,V/4,V);if(tx%(V/2)<V/4)t39+=z38;
float z39=__shfl_xor_sync(__activemask(),t40,V/4,V);if(tx%(V/2)<V/4)t40+=z39;
}}
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
w[0*(BD+1)*V]=t129;
w[1*(BD+1)*V]=t68;
w[2*(BD+1)*V]=t130;
w[3*(BD+1)*V]=t41;
w[4*(BD+1)*V]=-t101;
w[5*(BD+1)*V]=t102;
w[6*(BD+1)*V]=t132;
w[7*(BD+1)*V]=-t69;
w[8*(BD+1)*V]=t104;
w[9*(BD+1)*V]=-t5;
w[10*(BD+1)*V]=t105;
w[11*(BD+1)*V]=t133;
w[12*(BD+1)*V]=-t42;
w[13*(BD+1)*V]=t13;
w[14*(BD+1)*V]=t116;
w[15*(BD+1)*V]=t134;
w[16*(BD+1)*V]=-t108;
w[17*(BD+1)*V]=-t43;
w[18*(BD+1)*V]=t70;
w[19*(BD+1)*V]=t44;
w[20*(BD+1)*V]=-t109;
w[21*(BD+1)*V]=-t45;
w[22*(BD+1)*V]=t71;
w[23*(BD+1)*V]=-t46;
w[24*(BD+1)*V]=t135;
w[25*(BD+1)*V]=t138;
w[26*(BD+1)*V]=t47;
w[27*(BD+1)*V]=t139;
w[28*(BD+1)*V]=t140;
w[29*(BD+1)*V]=t141;
w[30*(BD+1)*V]=t72;
w[31*(BD+1)*V]=t73;
w[32*(BD+1)*V]=t91;
w[33*(BD+1)*V]=-t128;
w[34*(BD+1)*V]=t142;
w[35*(BD+1)*V]=t92;
w[36*(BD+1)*V]=t19;
w[37*(BD+1)*V]=t143;
w[38*(BD+1)*V]=-t48;
w[39*(BD+1)*V]=t144;
w[40*(BD+1)*V]=-t126;
w[41*(BD+1)*V]=-t49;
w[42*(BD+1)*V]=t74;
w[43*(BD+1)*V]=t145;
w[44*(BD+1)*V]=t146;
w[45*(BD+1)*V]=-t32;
w[46*(BD+1)*V]=t16;
w[47*(BD+1)*V]=-t50;
w[48*(BD+1)*V]=t147;
w[49*(BD+1)*V]=-t110;
w[50*(BD+1)*V]=-t75;
w[51*(BD+1)*V]=t148;
w[52*(BD+1)*V]=t149;
w[53*(BD+1)*V]=t150;
w[54*(BD+1)*V]=t76;
w[55*(BD+1)*V]=t151;
w[56*(BD+1)*V]=t93;
w[57*(BD+1)*V]=t153;
w[58*(BD+1)*V]=t154;
w[59*(BD+1)*V]=-t51;
w[60*(BD+1)*V]=t156;
w[61*(BD+1)*V]=t158;
w[62*(BD+1)*V]=t6;
w[63*(BD+1)*V]=-t117;
w[64*(BD+1)*V]=-t10;
w[65*(BD+1)*V]=t111;
w[66*(BD+1)*V]=-t94;
w[67*(BD+1)*V]=t78;
w[68*(BD+1)*V]=t159;
w[69*(BD+1)*V]=-t95;
w[70*(BD+1)*V]=-t3;
w[71*(BD+1)*V]=t96;
w[72*(BD+1)*V]=-t114;
w[73*(BD+1)*V]=t160;
w[74*(BD+1)*V]=t52;
w[75*(BD+1)*V]=-t53;
w[76*(BD+1)*V]=-t79;
w[77*(BD+1)*V]=-t80;
w[78*(BD+1)*V]=-t97;
w[79*(BD+1)*V]=t81;
w[80*(BD+1)*V]=t28;
w[81*(BD+1)*V]=-t120;
w[82*(BD+1)*V]=t98;
w[83*(BD+1)*V]=t82;
w[84*(BD+1)*V]=t123;
w[85*(BD+1)*V]=-t20;
w[86*(BD+1)*V]=-t54;
w[87*(BD+1)*V]=t55;
w[88*(BD+1)*V]=t21;
w[89*(BD+1)*V]=t40;
w[90*(BD+1)*V]=t56;
w[91*(BD+1)*V]=t57;
w[92*(BD+1)*V]=t161;
w[93*(BD+1)*V]=t83;
w[94*(BD+1)*V]=t58;
w[95*(BD+1)*V]=t9;
w[96*(BD+1)*V]=t39;
w[97*(BD+1)*V]=t162;
w[98*(BD+1)*V]=t26;
w[99*(BD+1)*V]=t84;
w[100*(BD+1)*V]=t163;
w[101*(BD+1)*V]=t59;
w[102*(BD+1)*V]=t2;
w[103*(BD+1)*V]=-t115;
w[104*(BD+1)*V]=t60;
w[105*(BD+1)*V]=t85;
w[106*(BD+1)*V]=t164;
w[107*(BD+1)*V]=t165;
w[108*(BD+1)*V]=t35;
w[109*(BD+1)*V]=-t61;
w[110*(BD+1)*V]=t62;
w[111*(BD+1)*V]=t166;
w[112*(BD+1)*V]=-t127;
w[113*(BD+1)*V]=t63;
w[114*(BD+1)*V]=t87;
}
    __syncthreads();
    for(int e=tid/V;e<R;e+=T/V){
        auto w=sm+e*(BD+1)*V+tx;
        auto y=Y+int64_t(e)*S*pitch+idx;

float t1=w[0*V];
float t2=w[1*V];
float t3=w[2*V];
float t4=w[3*V];
float t5=w[4*V];
float t6=w[5*V];
float t7=w[6*V];
float t8=w[7*V];
float t9=w[8*V];
float t10=w[9*V];
float t11=w[10*V];
float t12=w[11*V];
float t13=w[12*V];
float t14=w[13*V];
float t15=w[14*V];
float t16=w[15*V];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
y[0LL*pitch]=-t17;
y[1LL*pitch]=-t36;
y[2LL*pitch]=t43;
y[3LL*pitch]=t8;
y[4LL*pitch]=-t14;
y[5LL*pitch]=-t1;
y[6LL*pitch]=t44;
y[7LL*pitch]=t45;
y[8LL*pitch]=-t18;
y[9LL*pitch]=-t9;
y[10LL*pitch]=t37;
y[11LL*pitch]=-t7;
y[12LL*pitch]=t46;
y[13LL*pitch]=-t12;
y[14LL*pitch]=-t3;
y[15LL*pitch]=t19;
y[16LL*pitch]=t11;
y[17LL*pitch]=t47;
y[18LL*pitch]=t16;
y[19LL*pitch]=t38;
y[20LL*pitch]=t2;
y[21LL*pitch]=-t20;
y[22LL*pitch]=t48;
y[23LL*pitch]=t21;
y[24LL*pitch]=t49;
y[25LL*pitch]=t50;
y[26LL*pitch]=t22;
y[27LL*pitch]=t15;
y[28LL*pitch]=t41;
y[29LL*pitch]=-t23;
y[30LL*pitch]=t24;
y[31LL*pitch]=-t25;
y[32LL*pitch]=t26;
y[33LL*pitch]=-t39;
y[34LL*pitch]=-t27;
y[35LL*pitch]=t42;
y[36LL*pitch]=t51;
y[37LL*pitch]=t29;
y[38LL*pitch]=-t30;
y[39LL*pitch]=-t31;
y[40LL*pitch]=-t32;
y[41LL*pitch]=t33;
y[42LL*pitch]=t52;
y[43LL*pitch]=t34;
y[44LL*pitch]=t6;
y[45LL*pitch]=t28;
y[46LL*pitch]=t53;
y[47LL*pitch]=t40;
y[48LL*pitch]=t54;
y[49LL*pitch]=t55;
y[50LL*pitch]=t35;

    }
}
int launch143_0(float*x,float*y,int m,int n,int d,int opt,int rows,int s0,int s1,cudaStream_t st){
    constexpr int L=1955*4;
#define LAUNCH(V,T) do {static int rc=cudaFuncSetAttribute(front143_0<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*L); if(rc)return rc; front143_0<V,T><<<m*n/V,T,V*L,st>>>(x,y,m,n,d,rows,s0,s1);} while(0)
    if(opt==0)LAUNCH(4,128);
    if(opt==1)LAUNCH(4,256);
    if(opt==2)LAUNCH(8,256);
    if(opt==3)LAUNCH(8,384);
    if(opt==4)LAUNCH(8,512);
    if(opt==5)LAUNCH(16,512);
#undef LAUNCH
    return cudaGetLastError();
}


template<int V,int T>
__global__ void front143_1(const float* __restrict__ X,float* __restrict__ Y,int m,int n,int depth,int rows,int s0,int s1){
    constexpr int A=8,B=10,C=4,D=4,R=51,S=115,BD=B*D;
    extern __shared__ float sm[];
    int tid=threadIdx.x,tx=tid%V,idx=blockIdx.x*V+tx,i=idx/n,u=idx%n;
    if(depth==2){u=tx%(V/4)+tx/(V/4)*(n/4)+(idx%n)/V*(V/4);idx=i*n+u;}
    int colstep=n>>depth;
    bool adjust=(i/(m>>depth))%2==1 && (u/colstep)%2==0;
    int pitch=m*n;
    for(int e=tid/V;e<BD;e+=T/V){
        int base=e/D*m+i;
        auto w=sm+e*V+tx;

int r0=base+0*B*m;auto x0=X+int64_t(r0/rows)*s0+(r0%rows)*s1+(e%D)*n+u;
float t1=x0[0*D*n];
float t2=x0[1*D*n];
float t3=x0[2*D*n];
float t4=x0[3*D*n];
int r1=base+1*B*m;auto x1=X+int64_t(r1/rows)*s0+(r1%rows)*s1+(e%D)*n+u;
float t5=x1[0*D*n];
float t6=x1[1*D*n];
float t7=x1[2*D*n];
float t8=x1[3*D*n];
int r2=base+2*B*m;auto x2=X+int64_t(r2/rows)*s0+(r2%rows)*s1+(e%D)*n+u;
float t9=x2[0*D*n];
float t10=x2[1*D*n];
float t11=x2[2*D*n];
float t12=x2[3*D*n];
int r3=base+3*B*m;auto x3=X+int64_t(r3/rows)*s0+(r3%rows)*s1+(e%D)*n+u;
float t13=x3[0*D*n];
float t14=x3[1*D*n];
float t15=x3[2*D*n];
float t16=x3[3*D*n];
int r4=base+4*B*m;auto x4=X+int64_t(r4/rows)*s0+(r4%rows)*s1+(e%D)*n+u;
float t17=x4[0*D*n];
float t18=x4[1*D*n];
float t19=x4[2*D*n];
float t20=x4[3*D*n];
int r5=base+5*B*m;auto x5=X+int64_t(r5/rows)*s0+(r5%rows)*s1+(e%D)*n+u;
float t21=x5[0*D*n];
float t22=x5[1*D*n];
float t23=x5[2*D*n];
float t24=x5[3*D*n];
int r6=base+6*B*m;auto x6=X+int64_t(r6/rows)*s0+(r6%rows)*s1+(e%D)*n+u;
float t25=x6[0*D*n];
float t26=x6[1*D*n];
float t27=x6[2*D*n];
float t28=x6[3*D*n];
int r7=base+7*B*m;auto x7=X+int64_t(r7/rows)*s0+(r7%rows)*s1+(e%D)*n+u;
float t29=x7[0*D*n];
float t30=x7[1*D*n];
float t31=x7[2*D*n];
float t32=x7[3*D*n];
if(depth==1){if(adjust){
t1+=x0[0*D*n+colstep];
t2+=x0[1*D*n+colstep];
t3+=x0[2*D*n+colstep];
t4+=x0[3*D*n+colstep];
t5+=x1[0*D*n+colstep];
t6+=x1[1*D*n+colstep];
t7+=x1[2*D*n+colstep];
t8+=x1[3*D*n+colstep];
t9+=x2[0*D*n+colstep];
t10+=x2[1*D*n+colstep];
t11+=x2[2*D*n+colstep];
t12+=x2[3*D*n+colstep];
t13+=x3[0*D*n+colstep];
t14+=x3[1*D*n+colstep];
t15+=x3[2*D*n+colstep];
t16+=x3[3*D*n+colstep];
t17+=x4[0*D*n+colstep];
t18+=x4[1*D*n+colstep];
t19+=x4[2*D*n+colstep];
t20+=x4[3*D*n+colstep];
t21+=x5[0*D*n+colstep];
t22+=x5[1*D*n+colstep];
t23+=x5[2*D*n+colstep];
t24+=x5[3*D*n+colstep];
t25+=x6[0*D*n+colstep];
t26+=x6[1*D*n+colstep];
t27+=x6[2*D*n+colstep];
t28+=x6[3*D*n+colstep];
t29+=x7[0*D*n+colstep];
t30+=x7[1*D*n+colstep];
t31+=x7[2*D*n+colstep];
t32+=x7[3*D*n+colstep];
}}else{
if(i>=m/2){
float z0=__shfl_xor_sync(__activemask(),t1,V/2,V);if(tx<V/2)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/2,V);if(tx<V/2)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/2,V);if(tx<V/2)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/2,V);if(tx<V/2)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/2,V);if(tx<V/2)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/2,V);if(tx<V/2)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/2,V);if(tx<V/2)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/2,V);if(tx<V/2)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/2,V);if(tx<V/2)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/2,V);if(tx<V/2)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/2,V);if(tx<V/2)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/2,V);if(tx<V/2)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/2,V);if(tx<V/2)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/2,V);if(tx<V/2)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/2,V);if(tx<V/2)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/2,V);if(tx<V/2)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/2,V);if(tx<V/2)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/2,V);if(tx<V/2)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/2,V);if(tx<V/2)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/2,V);if(tx<V/2)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/2,V);if(tx<V/2)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/2,V);if(tx<V/2)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/2,V);if(tx<V/2)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/2,V);if(tx<V/2)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/2,V);if(tx<V/2)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/2,V);if(tx<V/2)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/2,V);if(tx<V/2)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/2,V);if(tx<V/2)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/2,V);if(tx<V/2)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/2,V);if(tx<V/2)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/2,V);if(tx<V/2)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/2,V);if(tx<V/2)t32+=z31;
}if((i/(m/4))%2){
float z0=__shfl_xor_sync(__activemask(),t1,V/4,V);if(tx%(V/2)<V/4)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/4,V);if(tx%(V/2)<V/4)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/4,V);if(tx%(V/2)<V/4)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/4,V);if(tx%(V/2)<V/4)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/4,V);if(tx%(V/2)<V/4)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/4,V);if(tx%(V/2)<V/4)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/4,V);if(tx%(V/2)<V/4)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/4,V);if(tx%(V/2)<V/4)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/4,V);if(tx%(V/2)<V/4)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/4,V);if(tx%(V/2)<V/4)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/4,V);if(tx%(V/2)<V/4)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/4,V);if(tx%(V/2)<V/4)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/4,V);if(tx%(V/2)<V/4)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/4,V);if(tx%(V/2)<V/4)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/4,V);if(tx%(V/2)<V/4)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/4,V);if(tx%(V/2)<V/4)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/4,V);if(tx%(V/2)<V/4)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/4,V);if(tx%(V/2)<V/4)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/4,V);if(tx%(V/2)<V/4)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/4,V);if(tx%(V/2)<V/4)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/4,V);if(tx%(V/2)<V/4)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/4,V);if(tx%(V/2)<V/4)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/4,V);if(tx%(V/2)<V/4)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/4,V);if(tx%(V/2)<V/4)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/4,V);if(tx%(V/2)<V/4)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/4,V);if(tx%(V/2)<V/4)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/4,V);if(tx%(V/2)<V/4)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/4,V);if(tx%(V/2)<V/4)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/4,V);if(tx%(V/2)<V/4)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/4,V);if(tx%(V/2)<V/4)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/4,V);if(tx%(V/2)<V/4)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/4,V);if(tx%(V/2)<V/4)t32+=z31;
}}
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
w[0*(BD+1)*V]=t88;
w[1*(BD+1)*V]=-t67;
w[2*(BD+1)*V]=-t68;
w[3*(BD+1)*V]=-t15;
w[4*(BD+1)*V]=t28;
w[5*(BD+1)*V]=-t1;
w[6*(BD+1)*V]=t61;
w[7*(BD+1)*V]=-t48;
w[8*(BD+1)*V]=-t80;
w[9*(BD+1)*V]=t20;
w[10*(BD+1)*V]=t29;
w[11*(BD+1)*V]=t84;
w[12*(BD+1)*V]=t72;
w[13*(BD+1)*V]=t33;
w[14*(BD+1)*V]=t76;
w[15*(BD+1)*V]=t34;
w[16*(BD+1)*V]=-t90;
w[17*(BD+1)*V]=-t14;
w[18*(BD+1)*V]=t82;
w[19*(BD+1)*V]=-t74;
w[20*(BD+1)*V]=t41;
w[21*(BD+1)*V]=-t86;
w[22*(BD+1)*V]=-t18;
w[23*(BD+1)*V]=-t52;
w[24*(BD+1)*V]=t62;
w[25*(BD+1)*V]=t63;
w[26*(BD+1)*V]=t59;
w[27*(BD+1)*V]=t46;
w[28*(BD+1)*V]=-t42;
w[29*(BD+1)*V]=-t70;
w[30*(BD+1)*V]=t81;
w[31*(BD+1)*V]=-t49;
w[32*(BD+1)*V]=-t50;
w[33*(BD+1)*V]=-t43;
w[34*(BD+1)*V]=t35;
w[35*(BD+1)*V]=t64;
w[36*(BD+1)*V]=-t56;
w[37*(BD+1)*V]=t36;
w[38*(BD+1)*V]=t58;
w[39*(BD+1)*V]=t37;
w[40*(BD+1)*V]=-t45;
w[41*(BD+1)*V]=t53;
w[42*(BD+1)*V]=t77;
w[43*(BD+1)*V]=-t38;
w[44*(BD+1)*V]=t78;
w[45*(BD+1)*V]=t39;
w[46*(BD+1)*V]=-t65;
w[47*(BD+1)*V]=t73;
w[48*(BD+1)*V]=t31;
w[49*(BD+1)*V]=-t69;
w[50*(BD+1)*V]=t57;
}
    __syncthreads();
    for(int e=tid/V;e<R;e+=T/V){
        auto w=sm+e*(BD+1)*V+tx;
        auto y=Y+int64_t(e)*S*pitch+idx;

float t1=w[0*V];
float t2=w[1*V];
float t3=w[2*V];
float t4=w[3*V];
float t5=w[4*V];
float t6=w[5*V];
float t7=w[6*V];
float t8=w[7*V];
float t9=w[8*V];
float t10=w[9*V];
float t11=w[10*V];
float t12=w[11*V];
float t13=w[12*V];
float t14=w[13*V];
float t15=w[14*V];
float t16=w[15*V];
float t17=w[16*V];
float t18=w[17*V];
float t19=w[18*V];
float t20=w[19*V];
float t21=w[20*V];
float t22=w[21*V];
float t23=w[22*V];
float t24=w[23*V];
float t25=w[24*V];
float t26=w[25*V];
float t27=w[26*V];
float t28=w[27*V];
float t29=w[28*V];
float t30=w[29*V];
float t31=w[30*V];
float t32=w[31*V];
float t33=w[32*V];
float t34=w[33*V];
float t35=w[34*V];
float t36=w[35*V];
float t37=w[36*V];
float t38=w[37*V];
float t39=w[38*V];
float t40=w[39*V];
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
y[0LL*pitch]=t129;
y[1LL*pitch]=t68;
y[2LL*pitch]=t130;
y[3LL*pitch]=t41;
y[4LL*pitch]=-t101;
y[5LL*pitch]=t102;
y[6LL*pitch]=t132;
y[7LL*pitch]=-t69;
y[8LL*pitch]=t104;
y[9LL*pitch]=-t5;
y[10LL*pitch]=t105;
y[11LL*pitch]=t133;
y[12LL*pitch]=-t42;
y[13LL*pitch]=t13;
y[14LL*pitch]=t116;
y[15LL*pitch]=t134;
y[16LL*pitch]=-t108;
y[17LL*pitch]=-t43;
y[18LL*pitch]=t70;
y[19LL*pitch]=t44;
y[20LL*pitch]=-t109;
y[21LL*pitch]=-t45;
y[22LL*pitch]=t71;
y[23LL*pitch]=-t46;
y[24LL*pitch]=t135;
y[25LL*pitch]=t138;
y[26LL*pitch]=t47;
y[27LL*pitch]=t139;
y[28LL*pitch]=t140;
y[29LL*pitch]=t141;
y[30LL*pitch]=t72;
y[31LL*pitch]=t73;
y[32LL*pitch]=t91;
y[33LL*pitch]=-t128;
y[34LL*pitch]=t142;
y[35LL*pitch]=t92;
y[36LL*pitch]=t19;
y[37LL*pitch]=t143;
y[38LL*pitch]=-t48;
y[39LL*pitch]=t144;
y[40LL*pitch]=-t126;
y[41LL*pitch]=-t49;
y[42LL*pitch]=t74;
y[43LL*pitch]=t145;
y[44LL*pitch]=t146;
y[45LL*pitch]=-t32;
y[46LL*pitch]=t16;
y[47LL*pitch]=-t50;
y[48LL*pitch]=t147;
y[49LL*pitch]=-t110;
y[50LL*pitch]=-t75;
y[51LL*pitch]=t148;
y[52LL*pitch]=t149;
y[53LL*pitch]=t150;
y[54LL*pitch]=t76;
y[55LL*pitch]=t151;
y[56LL*pitch]=t93;
y[57LL*pitch]=t153;
y[58LL*pitch]=t154;
y[59LL*pitch]=-t51;
y[60LL*pitch]=t156;
y[61LL*pitch]=t158;
y[62LL*pitch]=t6;
y[63LL*pitch]=-t117;
y[64LL*pitch]=-t10;
y[65LL*pitch]=t111;
y[66LL*pitch]=-t94;
y[67LL*pitch]=t78;
y[68LL*pitch]=t159;
y[69LL*pitch]=-t95;
y[70LL*pitch]=-t3;
y[71LL*pitch]=t96;
y[72LL*pitch]=-t114;
y[73LL*pitch]=t160;
y[74LL*pitch]=t52;
y[75LL*pitch]=-t53;
y[76LL*pitch]=-t79;
y[77LL*pitch]=-t80;
y[78LL*pitch]=-t97;
y[79LL*pitch]=t81;
y[80LL*pitch]=t28;
y[81LL*pitch]=-t120;
y[82LL*pitch]=t98;
y[83LL*pitch]=t82;
y[84LL*pitch]=t123;
y[85LL*pitch]=-t20;
y[86LL*pitch]=-t54;
y[87LL*pitch]=t55;
y[88LL*pitch]=t21;
y[89LL*pitch]=t40;
y[90LL*pitch]=t56;
y[91LL*pitch]=t57;
y[92LL*pitch]=t161;
y[93LL*pitch]=t83;
y[94LL*pitch]=t58;
y[95LL*pitch]=t9;
y[96LL*pitch]=t39;
y[97LL*pitch]=t162;
y[98LL*pitch]=t26;
y[99LL*pitch]=t84;
y[100LL*pitch]=t163;
y[101LL*pitch]=t59;
y[102LL*pitch]=t2;
y[103LL*pitch]=-t115;
y[104LL*pitch]=t60;
y[105LL*pitch]=t85;
y[106LL*pitch]=t164;
y[107LL*pitch]=t165;
y[108LL*pitch]=t35;
y[109LL*pitch]=-t61;
y[110LL*pitch]=t62;
y[111LL*pitch]=t166;
y[112LL*pitch]=-t127;
y[113LL*pitch]=t63;
y[114LL*pitch]=t87;

    }
}
int launch143_1(float*x,float*y,int m,int n,int d,int opt,int rows,int s0,int s1,cudaStream_t st){
    constexpr int L=2091*4;
#define LAUNCH(V,T) do {static int rc=cudaFuncSetAttribute(front143_1<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*L); if(rc)return rc; front143_1<V,T><<<m*n/V,T,V*L,st>>>(x,y,m,n,d,rows,s0,s1);} while(0)
    if(opt==0)LAUNCH(4,128);
    if(opt==1)LAUNCH(4,256);
    if(opt==2)LAUNCH(8,256);
    if(opt==3)LAUNCH(8,384);
    if(opt==4)LAUNCH(8,512);
    if(opt==5)LAUNCH(16,512);
#undef LAUNCH
    return cudaGetLastError();
}


template<int V,int T>
__global__ void front143_2(const float* __restrict__ X,float* __restrict__ Y,int m,int n,int depth,int rows,int s0,int s1){
    constexpr int A=10,B=6,C=4,D=2,R=115,S=47,BD=B*D;
    extern __shared__ float sm[];
    int tid=threadIdx.x,tx=tid%V,idx=blockIdx.x*V+tx,i=idx/n,u=idx%n;
    if(depth==2){u=tx%(V/4)+tx/(V/4)*(n/4)+(idx%n)/V*(V/4);idx=i*n+u;}
    int colstep=n>>depth;
    bool adjust=(i/(m>>depth))%2==1 && (u/colstep)%2==0;
    int pitch=m*n;
    for(int e=tid/V;e<BD;e+=T/V){
        int base=e/D*m+i;
        auto w=sm+e*V+tx;

int r0=base+0*B*m;auto x0=X+int64_t(r0/rows)*s0+(r0%rows)*s1+(e%D)*n+u;
float t1=x0[0*D*n];
float t2=x0[1*D*n];
float t3=x0[2*D*n];
float t4=x0[3*D*n];
int r1=base+1*B*m;auto x1=X+int64_t(r1/rows)*s0+(r1%rows)*s1+(e%D)*n+u;
float t5=x1[0*D*n];
float t6=x1[1*D*n];
float t7=x1[2*D*n];
float t8=x1[3*D*n];
int r2=base+2*B*m;auto x2=X+int64_t(r2/rows)*s0+(r2%rows)*s1+(e%D)*n+u;
float t9=x2[0*D*n];
float t10=x2[1*D*n];
float t11=x2[2*D*n];
float t12=x2[3*D*n];
int r3=base+3*B*m;auto x3=X+int64_t(r3/rows)*s0+(r3%rows)*s1+(e%D)*n+u;
float t13=x3[0*D*n];
float t14=x3[1*D*n];
float t15=x3[2*D*n];
float t16=x3[3*D*n];
int r4=base+4*B*m;auto x4=X+int64_t(r4/rows)*s0+(r4%rows)*s1+(e%D)*n+u;
float t17=x4[0*D*n];
float t18=x4[1*D*n];
float t19=x4[2*D*n];
float t20=x4[3*D*n];
int r5=base+5*B*m;auto x5=X+int64_t(r5/rows)*s0+(r5%rows)*s1+(e%D)*n+u;
float t21=x5[0*D*n];
float t22=x5[1*D*n];
float t23=x5[2*D*n];
float t24=x5[3*D*n];
int r6=base+6*B*m;auto x6=X+int64_t(r6/rows)*s0+(r6%rows)*s1+(e%D)*n+u;
float t25=x6[0*D*n];
float t26=x6[1*D*n];
float t27=x6[2*D*n];
float t28=x6[3*D*n];
int r7=base+7*B*m;auto x7=X+int64_t(r7/rows)*s0+(r7%rows)*s1+(e%D)*n+u;
float t29=x7[0*D*n];
float t30=x7[1*D*n];
float t31=x7[2*D*n];
float t32=x7[3*D*n];
int r8=base+8*B*m;auto x8=X+int64_t(r8/rows)*s0+(r8%rows)*s1+(e%D)*n+u;
float t33=x8[0*D*n];
float t34=x8[1*D*n];
float t35=x8[2*D*n];
float t36=x8[3*D*n];
int r9=base+9*B*m;auto x9=X+int64_t(r9/rows)*s0+(r9%rows)*s1+(e%D)*n+u;
float t37=x9[0*D*n];
float t38=x9[1*D*n];
float t39=x9[2*D*n];
float t40=x9[3*D*n];
if(depth==1){if(adjust){
t1+=x0[0*D*n+colstep];
t2+=x0[1*D*n+colstep];
t3+=x0[2*D*n+colstep];
t4+=x0[3*D*n+colstep];
t5+=x1[0*D*n+colstep];
t6+=x1[1*D*n+colstep];
t7+=x1[2*D*n+colstep];
t8+=x1[3*D*n+colstep];
t9+=x2[0*D*n+colstep];
t10+=x2[1*D*n+colstep];
t11+=x2[2*D*n+colstep];
t12+=x2[3*D*n+colstep];
t13+=x3[0*D*n+colstep];
t14+=x3[1*D*n+colstep];
t15+=x3[2*D*n+colstep];
t16+=x3[3*D*n+colstep];
t17+=x4[0*D*n+colstep];
t18+=x4[1*D*n+colstep];
t19+=x4[2*D*n+colstep];
t20+=x4[3*D*n+colstep];
t21+=x5[0*D*n+colstep];
t22+=x5[1*D*n+colstep];
t23+=x5[2*D*n+colstep];
t24+=x5[3*D*n+colstep];
t25+=x6[0*D*n+colstep];
t26+=x6[1*D*n+colstep];
t27+=x6[2*D*n+colstep];
t28+=x6[3*D*n+colstep];
t29+=x7[0*D*n+colstep];
t30+=x7[1*D*n+colstep];
t31+=x7[2*D*n+colstep];
t32+=x7[3*D*n+colstep];
t33+=x8[0*D*n+colstep];
t34+=x8[1*D*n+colstep];
t35+=x8[2*D*n+colstep];
t36+=x8[3*D*n+colstep];
t37+=x9[0*D*n+colstep];
t38+=x9[1*D*n+colstep];
t39+=x9[2*D*n+colstep];
t40+=x9[3*D*n+colstep];
}}else{
if(i>=m/2){
float z0=__shfl_xor_sync(__activemask(),t1,V/2,V);if(tx<V/2)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/2,V);if(tx<V/2)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/2,V);if(tx<V/2)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/2,V);if(tx<V/2)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/2,V);if(tx<V/2)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/2,V);if(tx<V/2)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/2,V);if(tx<V/2)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/2,V);if(tx<V/2)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/2,V);if(tx<V/2)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/2,V);if(tx<V/2)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/2,V);if(tx<V/2)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/2,V);if(tx<V/2)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/2,V);if(tx<V/2)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/2,V);if(tx<V/2)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/2,V);if(tx<V/2)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/2,V);if(tx<V/2)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/2,V);if(tx<V/2)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/2,V);if(tx<V/2)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/2,V);if(tx<V/2)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/2,V);if(tx<V/2)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/2,V);if(tx<V/2)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/2,V);if(tx<V/2)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/2,V);if(tx<V/2)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/2,V);if(tx<V/2)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/2,V);if(tx<V/2)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/2,V);if(tx<V/2)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/2,V);if(tx<V/2)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/2,V);if(tx<V/2)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/2,V);if(tx<V/2)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/2,V);if(tx<V/2)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/2,V);if(tx<V/2)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/2,V);if(tx<V/2)t32+=z31;
float z32=__shfl_xor_sync(__activemask(),t33,V/2,V);if(tx<V/2)t33+=z32;
float z33=__shfl_xor_sync(__activemask(),t34,V/2,V);if(tx<V/2)t34+=z33;
float z34=__shfl_xor_sync(__activemask(),t35,V/2,V);if(tx<V/2)t35+=z34;
float z35=__shfl_xor_sync(__activemask(),t36,V/2,V);if(tx<V/2)t36+=z35;
float z36=__shfl_xor_sync(__activemask(),t37,V/2,V);if(tx<V/2)t37+=z36;
float z37=__shfl_xor_sync(__activemask(),t38,V/2,V);if(tx<V/2)t38+=z37;
float z38=__shfl_xor_sync(__activemask(),t39,V/2,V);if(tx<V/2)t39+=z38;
float z39=__shfl_xor_sync(__activemask(),t40,V/2,V);if(tx<V/2)t40+=z39;
}if((i/(m/4))%2){
float z0=__shfl_xor_sync(__activemask(),t1,V/4,V);if(tx%(V/2)<V/4)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/4,V);if(tx%(V/2)<V/4)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/4,V);if(tx%(V/2)<V/4)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/4,V);if(tx%(V/2)<V/4)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/4,V);if(tx%(V/2)<V/4)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/4,V);if(tx%(V/2)<V/4)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/4,V);if(tx%(V/2)<V/4)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/4,V);if(tx%(V/2)<V/4)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/4,V);if(tx%(V/2)<V/4)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/4,V);if(tx%(V/2)<V/4)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/4,V);if(tx%(V/2)<V/4)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/4,V);if(tx%(V/2)<V/4)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/4,V);if(tx%(V/2)<V/4)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/4,V);if(tx%(V/2)<V/4)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/4,V);if(tx%(V/2)<V/4)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/4,V);if(tx%(V/2)<V/4)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/4,V);if(tx%(V/2)<V/4)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/4,V);if(tx%(V/2)<V/4)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/4,V);if(tx%(V/2)<V/4)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/4,V);if(tx%(V/2)<V/4)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/4,V);if(tx%(V/2)<V/4)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/4,V);if(tx%(V/2)<V/4)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/4,V);if(tx%(V/2)<V/4)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/4,V);if(tx%(V/2)<V/4)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/4,V);if(tx%(V/2)<V/4)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/4,V);if(tx%(V/2)<V/4)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/4,V);if(tx%(V/2)<V/4)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/4,V);if(tx%(V/2)<V/4)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/4,V);if(tx%(V/2)<V/4)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/4,V);if(tx%(V/2)<V/4)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/4,V);if(tx%(V/2)<V/4)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/4,V);if(tx%(V/2)<V/4)t32+=z31;
float z32=__shfl_xor_sync(__activemask(),t33,V/4,V);if(tx%(V/2)<V/4)t33+=z32;
float z33=__shfl_xor_sync(__activemask(),t34,V/4,V);if(tx%(V/2)<V/4)t34+=z33;
float z34=__shfl_xor_sync(__activemask(),t35,V/4,V);if(tx%(V/2)<V/4)t35+=z34;
float z35=__shfl_xor_sync(__activemask(),t36,V/4,V);if(tx%(V/2)<V/4)t36+=z35;
float z36=__shfl_xor_sync(__activemask(),t37,V/4,V);if(tx%(V/2)<V/4)t37+=z36;
float z37=__shfl_xor_sync(__activemask(),t38,V/4,V);if(tx%(V/2)<V/4)t38+=z37;
float z38=__shfl_xor_sync(__activemask(),t39,V/4,V);if(tx%(V/2)<V/4)t39+=z38;
float z39=__shfl_xor_sync(__activemask(),t40,V/4,V);if(tx%(V/2)<V/4)t40+=z39;
}}
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
w[0*(BD+1)*V]=t129;
w[1*(BD+1)*V]=t68;
w[2*(BD+1)*V]=t130;
w[3*(BD+1)*V]=t41;
w[4*(BD+1)*V]=-t101;
w[5*(BD+1)*V]=t102;
w[6*(BD+1)*V]=t132;
w[7*(BD+1)*V]=-t69;
w[8*(BD+1)*V]=t104;
w[9*(BD+1)*V]=-t5;
w[10*(BD+1)*V]=t105;
w[11*(BD+1)*V]=t133;
w[12*(BD+1)*V]=-t42;
w[13*(BD+1)*V]=t13;
w[14*(BD+1)*V]=t116;
w[15*(BD+1)*V]=t134;
w[16*(BD+1)*V]=-t108;
w[17*(BD+1)*V]=-t43;
w[18*(BD+1)*V]=t70;
w[19*(BD+1)*V]=t44;
w[20*(BD+1)*V]=-t109;
w[21*(BD+1)*V]=-t45;
w[22*(BD+1)*V]=t71;
w[23*(BD+1)*V]=-t46;
w[24*(BD+1)*V]=t135;
w[25*(BD+1)*V]=t138;
w[26*(BD+1)*V]=t47;
w[27*(BD+1)*V]=t139;
w[28*(BD+1)*V]=t140;
w[29*(BD+1)*V]=t141;
w[30*(BD+1)*V]=t72;
w[31*(BD+1)*V]=t73;
w[32*(BD+1)*V]=t91;
w[33*(BD+1)*V]=-t128;
w[34*(BD+1)*V]=t142;
w[35*(BD+1)*V]=t92;
w[36*(BD+1)*V]=t19;
w[37*(BD+1)*V]=t143;
w[38*(BD+1)*V]=-t48;
w[39*(BD+1)*V]=t144;
w[40*(BD+1)*V]=-t126;
w[41*(BD+1)*V]=-t49;
w[42*(BD+1)*V]=t74;
w[43*(BD+1)*V]=t145;
w[44*(BD+1)*V]=t146;
w[45*(BD+1)*V]=-t32;
w[46*(BD+1)*V]=t16;
w[47*(BD+1)*V]=-t50;
w[48*(BD+1)*V]=t147;
w[49*(BD+1)*V]=-t110;
w[50*(BD+1)*V]=-t75;
w[51*(BD+1)*V]=t148;
w[52*(BD+1)*V]=t149;
w[53*(BD+1)*V]=t150;
w[54*(BD+1)*V]=t76;
w[55*(BD+1)*V]=t151;
w[56*(BD+1)*V]=t93;
w[57*(BD+1)*V]=t153;
w[58*(BD+1)*V]=t154;
w[59*(BD+1)*V]=-t51;
w[60*(BD+1)*V]=t156;
w[61*(BD+1)*V]=t158;
w[62*(BD+1)*V]=t6;
w[63*(BD+1)*V]=-t117;
w[64*(BD+1)*V]=-t10;
w[65*(BD+1)*V]=t111;
w[66*(BD+1)*V]=-t94;
w[67*(BD+1)*V]=t78;
w[68*(BD+1)*V]=t159;
w[69*(BD+1)*V]=-t95;
w[70*(BD+1)*V]=-t3;
w[71*(BD+1)*V]=t96;
w[72*(BD+1)*V]=-t114;
w[73*(BD+1)*V]=t160;
w[74*(BD+1)*V]=t52;
w[75*(BD+1)*V]=-t53;
w[76*(BD+1)*V]=-t79;
w[77*(BD+1)*V]=-t80;
w[78*(BD+1)*V]=-t97;
w[79*(BD+1)*V]=t81;
w[80*(BD+1)*V]=t28;
w[81*(BD+1)*V]=-t120;
w[82*(BD+1)*V]=t98;
w[83*(BD+1)*V]=t82;
w[84*(BD+1)*V]=t123;
w[85*(BD+1)*V]=-t20;
w[86*(BD+1)*V]=-t54;
w[87*(BD+1)*V]=t55;
w[88*(BD+1)*V]=t21;
w[89*(BD+1)*V]=t40;
w[90*(BD+1)*V]=t56;
w[91*(BD+1)*V]=t57;
w[92*(BD+1)*V]=t161;
w[93*(BD+1)*V]=t83;
w[94*(BD+1)*V]=t58;
w[95*(BD+1)*V]=t9;
w[96*(BD+1)*V]=t39;
w[97*(BD+1)*V]=t162;
w[98*(BD+1)*V]=t26;
w[99*(BD+1)*V]=t84;
w[100*(BD+1)*V]=t163;
w[101*(BD+1)*V]=t59;
w[102*(BD+1)*V]=t2;
w[103*(BD+1)*V]=-t115;
w[104*(BD+1)*V]=t60;
w[105*(BD+1)*V]=t85;
w[106*(BD+1)*V]=t164;
w[107*(BD+1)*V]=t165;
w[108*(BD+1)*V]=t35;
w[109*(BD+1)*V]=-t61;
w[110*(BD+1)*V]=t62;
w[111*(BD+1)*V]=t166;
w[112*(BD+1)*V]=-t127;
w[113*(BD+1)*V]=t63;
w[114*(BD+1)*V]=t87;
}
    __syncthreads();
    for(int e=tid/V;e<R;e+=T/V){
        auto w=sm+e*(BD+1)*V+tx;
        auto y=Y+int64_t(e)*S*pitch+idx;

float t1=w[0*V];
float t2=w[1*V];
float t3=w[2*V];
float t4=w[3*V];
float t5=w[4*V];
float t6=w[5*V];
float t7=w[6*V];
float t8=w[7*V];
float t9=w[8*V];
float t10=w[9*V];
float t11=w[10*V];
float t12=w[11*V];
float t13=-t5+t1;
float t14=t8+t7;
float t15=t12+t2;
float t16=t12+-t4;
float t17=-t6+t13;
float t18=t2+t17;
float t19=t10+t18;
float t20=t2+-t14;
float t21=t1+t20;
float t22=t11+t15;
float t23=-t1+-t22;
float t24=-t9+t23;
float t25=t8+-t2;
float t26=t3+t21;
float t27=t25+t26;
float t28=t11+t16;
float t29=t24+t15;
float t30=t19+-t13;
float t31=-t29+t16;
float t32=-t3+t28;
float t33=t10+-t24;
float t34=t27+t15;
float t35=t12+t30;
float t36=-t8+-t16;
float t37=t7+t6;
float t38=t6+t5;
float t39=-t6+t29;
float t40=t7+-t16;
float t41=-t11+t30;
float t42=t33+-t31;
float t43=-t31+t32;
float t44=-t7+t5;
float t45=t9+t19;
float t46=-t12+-t11;
float t47=-t8+t6;
float t48=-t5+-t29;
float t49=t34+t23;
float t50=-t4+-t26;
y[0LL*pitch]=t22;
y[1LL*pitch]=t35;
y[2LL*pitch]=t17;
y[3LL*pitch]=t36;
y[4LL*pitch]=t23;
y[5LL*pitch]=t37;
y[6LL*pitch]=-t34;
y[7LL*pitch]=t20;
y[8LL*pitch]=t38;
y[9LL*pitch]=t18;
y[10LL*pitch]=-t15;
y[11LL*pitch]=t39;
y[12LL*pitch]=t40;
y[13LL*pitch]=t7;
y[14LL*pitch]=t21;
y[15LL*pitch]=t41;
y[16LL*pitch]=-t32;
y[17LL*pitch]=t42;
y[18LL*pitch]=t13;
y[19LL*pitch]=t3;
y[20LL*pitch]=-t9;
y[21LL*pitch]=t14;
y[22LL*pitch]=t4;
y[23LL*pitch]=-t6;
y[24LL*pitch]=t31;
y[25LL*pitch]=t33;
y[26LL*pitch]=t28;
y[27LL*pitch]=-t30;
y[28LL*pitch]=t25;
y[29LL*pitch]=t27;
y[30LL*pitch]=t43;
y[31LL*pitch]=t10;
y[32LL*pitch]=t16;
y[33LL*pitch]=-t29;
y[34LL*pitch]=-t11;
y[35LL*pitch]=t44;
y[36LL*pitch]=t45;
y[37LL*pitch]=t46;
y[38LL*pitch]=t47;
y[39LL*pitch]=t48;
y[40LL*pitch]=t49;
y[41LL*pitch]=t50;
y[42LL*pitch]=-t1;
y[43LL*pitch]=-t19;
y[44LL*pitch]=t26;
y[45LL*pitch]=t2;
y[46LL*pitch]=-t24;

    }
}
int launch143_2(float*x,float*y,int m,int n,int d,int opt,int rows,int s0,int s1,cudaStream_t st){
    constexpr int L=1495*4;
#define LAUNCH(V,T) do {static int rc=cudaFuncSetAttribute(front143_2<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*L); if(rc)return rc; front143_2<V,T><<<m*n/V,T,V*L,st>>>(x,y,m,n,d,rows,s0,s1);} while(0)
    if(opt==0)LAUNCH(4,128);
    if(opt==1)LAUNCH(4,256);
    if(opt==2)LAUNCH(8,256);
    if(opt==3)LAUNCH(8,384);
    if(opt==4)LAUNCH(8,512);
    if(opt==5)LAUNCH(16,512);
#undef LAUNCH
    return cudaGetLastError();
}


template<int V,int T>
__global__ void front143_3(const float* __restrict__ X,float* __restrict__ Y,int m,int n,int depth,int rows,int s0,int s1){
    constexpr int A=6,B=10,C=5,D=4,R=47,S=115,BD=B*D;
    extern __shared__ float sm[];
    int tid=threadIdx.x,tx=tid%V,idx=blockIdx.x*V+tx,i=idx/n,u=idx%n;
    if(depth==2){u=tx%(V/4)+tx/(V/4)*(n/4)+(idx%n)/V*(V/4);idx=i*n+u;}
    int colstep=n>>depth;
    bool adjust=(i/(m>>depth))%2==1 && (u/colstep)%2==0;
    int pitch=m*n;
    for(int e=tid/V;e<BD;e+=T/V){
        int base=e/D*m+i;
        auto w=sm+e*V+tx;

int r0=base+0*B*m;auto x0=X+int64_t(r0/rows)*s0+(r0%rows)*s1+(e%D)*n+u;
float t1=x0[0*D*n];
float t2=x0[1*D*n];
float t3=x0[2*D*n];
float t4=x0[3*D*n];
float t5=x0[4*D*n];
int r1=base+1*B*m;auto x1=X+int64_t(r1/rows)*s0+(r1%rows)*s1+(e%D)*n+u;
float t6=x1[0*D*n];
float t7=x1[1*D*n];
float t8=x1[2*D*n];
float t9=x1[3*D*n];
float t10=x1[4*D*n];
int r2=base+2*B*m;auto x2=X+int64_t(r2/rows)*s0+(r2%rows)*s1+(e%D)*n+u;
float t11=x2[0*D*n];
float t12=x2[1*D*n];
float t13=x2[2*D*n];
float t14=x2[3*D*n];
float t15=x2[4*D*n];
int r3=base+3*B*m;auto x3=X+int64_t(r3/rows)*s0+(r3%rows)*s1+(e%D)*n+u;
float t16=x3[0*D*n];
float t17=x3[1*D*n];
float t18=x3[2*D*n];
float t19=x3[3*D*n];
float t20=x3[4*D*n];
int r4=base+4*B*m;auto x4=X+int64_t(r4/rows)*s0+(r4%rows)*s1+(e%D)*n+u;
float t21=x4[0*D*n];
float t22=x4[1*D*n];
float t23=x4[2*D*n];
float t24=x4[3*D*n];
float t25=x4[4*D*n];
int r5=base+5*B*m;auto x5=X+int64_t(r5/rows)*s0+(r5%rows)*s1+(e%D)*n+u;
float t26=x5[0*D*n];
float t27=x5[1*D*n];
float t28=x5[2*D*n];
float t29=x5[3*D*n];
float t30=x5[4*D*n];
if(depth==1){if(adjust){
t1+=x0[0*D*n+colstep];
t2+=x0[1*D*n+colstep];
t3+=x0[2*D*n+colstep];
t4+=x0[3*D*n+colstep];
t5+=x0[4*D*n+colstep];
t6+=x1[0*D*n+colstep];
t7+=x1[1*D*n+colstep];
t8+=x1[2*D*n+colstep];
t9+=x1[3*D*n+colstep];
t10+=x1[4*D*n+colstep];
t11+=x2[0*D*n+colstep];
t12+=x2[1*D*n+colstep];
t13+=x2[2*D*n+colstep];
t14+=x2[3*D*n+colstep];
t15+=x2[4*D*n+colstep];
t16+=x3[0*D*n+colstep];
t17+=x3[1*D*n+colstep];
t18+=x3[2*D*n+colstep];
t19+=x3[3*D*n+colstep];
t20+=x3[4*D*n+colstep];
t21+=x4[0*D*n+colstep];
t22+=x4[1*D*n+colstep];
t23+=x4[2*D*n+colstep];
t24+=x4[3*D*n+colstep];
t25+=x4[4*D*n+colstep];
t26+=x5[0*D*n+colstep];
t27+=x5[1*D*n+colstep];
t28+=x5[2*D*n+colstep];
t29+=x5[3*D*n+colstep];
t30+=x5[4*D*n+colstep];
}}else{
if(i>=m/2){
float z0=__shfl_xor_sync(__activemask(),t1,V/2,V);if(tx<V/2)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/2,V);if(tx<V/2)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/2,V);if(tx<V/2)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/2,V);if(tx<V/2)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/2,V);if(tx<V/2)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/2,V);if(tx<V/2)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/2,V);if(tx<V/2)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/2,V);if(tx<V/2)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/2,V);if(tx<V/2)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/2,V);if(tx<V/2)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/2,V);if(tx<V/2)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/2,V);if(tx<V/2)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/2,V);if(tx<V/2)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/2,V);if(tx<V/2)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/2,V);if(tx<V/2)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/2,V);if(tx<V/2)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/2,V);if(tx<V/2)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/2,V);if(tx<V/2)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/2,V);if(tx<V/2)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/2,V);if(tx<V/2)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/2,V);if(tx<V/2)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/2,V);if(tx<V/2)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/2,V);if(tx<V/2)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/2,V);if(tx<V/2)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/2,V);if(tx<V/2)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/2,V);if(tx<V/2)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/2,V);if(tx<V/2)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/2,V);if(tx<V/2)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/2,V);if(tx<V/2)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/2,V);if(tx<V/2)t30+=z29;
}if((i/(m/4))%2){
float z0=__shfl_xor_sync(__activemask(),t1,V/4,V);if(tx%(V/2)<V/4)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/4,V);if(tx%(V/2)<V/4)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/4,V);if(tx%(V/2)<V/4)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/4,V);if(tx%(V/2)<V/4)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/4,V);if(tx%(V/2)<V/4)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/4,V);if(tx%(V/2)<V/4)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/4,V);if(tx%(V/2)<V/4)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/4,V);if(tx%(V/2)<V/4)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/4,V);if(tx%(V/2)<V/4)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/4,V);if(tx%(V/2)<V/4)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/4,V);if(tx%(V/2)<V/4)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/4,V);if(tx%(V/2)<V/4)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/4,V);if(tx%(V/2)<V/4)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/4,V);if(tx%(V/2)<V/4)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/4,V);if(tx%(V/2)<V/4)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/4,V);if(tx%(V/2)<V/4)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/4,V);if(tx%(V/2)<V/4)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/4,V);if(tx%(V/2)<V/4)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/4,V);if(tx%(V/2)<V/4)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/4,V);if(tx%(V/2)<V/4)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/4,V);if(tx%(V/2)<V/4)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/4,V);if(tx%(V/2)<V/4)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/4,V);if(tx%(V/2)<V/4)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/4,V);if(tx%(V/2)<V/4)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/4,V);if(tx%(V/2)<V/4)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/4,V);if(tx%(V/2)<V/4)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/4,V);if(tx%(V/2)<V/4)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/4,V);if(tx%(V/2)<V/4)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/4,V);if(tx%(V/2)<V/4)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/4,V);if(tx%(V/2)<V/4)t30+=z29;
}}
float t31=t6+-t7;
float t32=t6+-t8;
float t33=t11+-t15;
float t34=t16+-t17;
float t35=t21+-t25;
float t36=t2+-t22;
float t37=t12+-t15;
float t38=t22+t31;
float t39=t38+-t27;
float t40=t3+-t23;
float t41=t8+-t9;
float t42=t33+-t13;
float t43=t34+-t18;
float t44=t18+t20;
float t45=t23+-t28;
float t46=t42+-t23;
float t47=t4+t14;
float t48=t14+t24;
float t49=t41+-t19;
float t50=t19+t47;
float t51=t50+-t29;
float t52=t10+t30;
float t53=t48+-t25;
float t54=t32+-t39;
float t55=t26+t39;
float t56=t16+-t44;
float t57=t55+-t35;
float t58=t1+-t55;
float t59=t56+-t10;
float t60=t58+-t36;
float t61=t58+-t40;
float t62=t61+-t5;
float t63=t52+t62;
float t64=t50+t62;
float t65=t63+t51;
float t66=t65+-t45;
float t67=t28+t65;
float t68=t60+-t37;
float t69=t57+-t50;
float t70=t34+-t12;
float t71=t43+-t36;
float t72=t11+t60;
float t73=t53+t60;
float t74=t12+t10;
float t75=t74+t20;
float t76=t36+-t49;
float t77=t9+t19;
float t78=t55+-t21;
float t79=t16+t36;
float t80=t6+-t39;
float t81=t13+t23;
float t82=t81+t34;
float t83=t66+-t14;
float t84=t47+t62;
float t85=t59+-t27;
float t86=t26+-t27;
float t87=t86+t46;
float t88=t24+-t25;
float t89=t51+t54;
float t90=t10+t64;
float t91=t61+-t37;
float t92=t40+-t43;
float t93=t92+t63;
w[0*(BD+1)*V]=t63;
w[1*(BD+1)*V]=t67;
w[2*(BD+1)*V]=t68;
w[3*(BD+1)*V]=t56;
w[4*(BD+1)*V]=t69;
w[5*(BD+1)*V]=t70;
w[6*(BD+1)*V]=t64;
w[7*(BD+1)*V]=t71;
w[8*(BD+1)*V]=t72;
w[9*(BD+1)*V]=t73;
w[10*(BD+1)*V]=t52;
w[11*(BD+1)*V]=t46;
w[12*(BD+1)*V]=t59;
w[13*(BD+1)*V]=t75;
w[14*(BD+1)*V]=t76;
w[15*(BD+1)*V]=t66;
w[16*(BD+1)*V]=t32;
w[17*(BD+1)*V]=t22;
w[18*(BD+1)*V]=t37;
w[19*(BD+1)*V]=t77;
w[20*(BD+1)*V]=t78;
w[21*(BD+1)*V]=t79;
w[22*(BD+1)*V]=t80;
w[23*(BD+1)*V]=t82;
w[24*(BD+1)*V]=t38;
w[25*(BD+1)*V]=t35;
w[26*(BD+1)*V]=t54;
w[27*(BD+1)*V]=t83;
w[28*(BD+1)*V]=t43;
w[29*(BD+1)*V]=t84;
w[30*(BD+1)*V]=t31;
w[31*(BD+1)*V]=t48;
w[32*(BD+1)*V]=t85;
w[33*(BD+1)*V]=t87;
w[34*(BD+1)*V]=t45;
w[35*(BD+1)*V]=t12;
w[36*(BD+1)*V]=t88;
w[37*(BD+1)*V]=t89;
w[38*(BD+1)*V]=t34;
w[39*(BD+1)*V]=t42;
w[40*(BD+1)*V]=t90;
w[41*(BD+1)*V]=t41;
w[42*(BD+1)*V]=t91;
w[43*(BD+1)*V]=t53;
w[44*(BD+1)*V]=t49;
w[45*(BD+1)*V]=t93;
w[46*(BD+1)*V]=t57;
}
    __syncthreads();
    for(int e=tid/V;e<R;e+=T/V){
        auto w=sm+e*(BD+1)*V+tx;
        auto y=Y+int64_t(e)*S*pitch+idx;

float t1=w[0*V];
float t2=w[1*V];
float t3=w[2*V];
float t4=w[3*V];
float t5=w[4*V];
float t6=w[5*V];
float t7=w[6*V];
float t8=w[7*V];
float t9=w[8*V];
float t10=w[9*V];
float t11=w[10*V];
float t12=w[11*V];
float t13=w[12*V];
float t14=w[13*V];
float t15=w[14*V];
float t16=w[15*V];
float t17=w[16*V];
float t18=w[17*V];
float t19=w[18*V];
float t20=w[19*V];
float t21=w[20*V];
float t22=w[21*V];
float t23=w[22*V];
float t24=w[23*V];
float t25=w[24*V];
float t26=w[25*V];
float t27=w[26*V];
float t28=w[27*V];
float t29=w[28*V];
float t30=w[29*V];
float t31=w[30*V];
float t32=w[31*V];
float t33=w[32*V];
float t34=w[33*V];
float t35=w[34*V];
float t36=w[35*V];
float t37=w[36*V];
float t38=w[37*V];
float t39=w[38*V];
float t40=w[39*V];
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
y[0LL*pitch]=t129;
y[1LL*pitch]=t68;
y[2LL*pitch]=t130;
y[3LL*pitch]=t41;
y[4LL*pitch]=-t101;
y[5LL*pitch]=t102;
y[6LL*pitch]=t132;
y[7LL*pitch]=-t69;
y[8LL*pitch]=t104;
y[9LL*pitch]=-t5;
y[10LL*pitch]=t105;
y[11LL*pitch]=t133;
y[12LL*pitch]=-t42;
y[13LL*pitch]=t13;
y[14LL*pitch]=t116;
y[15LL*pitch]=t134;
y[16LL*pitch]=-t108;
y[17LL*pitch]=-t43;
y[18LL*pitch]=t70;
y[19LL*pitch]=t44;
y[20LL*pitch]=-t109;
y[21LL*pitch]=-t45;
y[22LL*pitch]=t71;
y[23LL*pitch]=-t46;
y[24LL*pitch]=t135;
y[25LL*pitch]=t138;
y[26LL*pitch]=t47;
y[27LL*pitch]=t139;
y[28LL*pitch]=t140;
y[29LL*pitch]=t141;
y[30LL*pitch]=t72;
y[31LL*pitch]=t73;
y[32LL*pitch]=t91;
y[33LL*pitch]=-t128;
y[34LL*pitch]=t142;
y[35LL*pitch]=t92;
y[36LL*pitch]=t19;
y[37LL*pitch]=t143;
y[38LL*pitch]=-t48;
y[39LL*pitch]=t144;
y[40LL*pitch]=-t126;
y[41LL*pitch]=-t49;
y[42LL*pitch]=t74;
y[43LL*pitch]=t145;
y[44LL*pitch]=t146;
y[45LL*pitch]=-t32;
y[46LL*pitch]=t16;
y[47LL*pitch]=-t50;
y[48LL*pitch]=t147;
y[49LL*pitch]=-t110;
y[50LL*pitch]=-t75;
y[51LL*pitch]=t148;
y[52LL*pitch]=t149;
y[53LL*pitch]=t150;
y[54LL*pitch]=t76;
y[55LL*pitch]=t151;
y[56LL*pitch]=t93;
y[57LL*pitch]=t153;
y[58LL*pitch]=t154;
y[59LL*pitch]=-t51;
y[60LL*pitch]=t156;
y[61LL*pitch]=t158;
y[62LL*pitch]=t6;
y[63LL*pitch]=-t117;
y[64LL*pitch]=-t10;
y[65LL*pitch]=t111;
y[66LL*pitch]=-t94;
y[67LL*pitch]=t78;
y[68LL*pitch]=t159;
y[69LL*pitch]=-t95;
y[70LL*pitch]=-t3;
y[71LL*pitch]=t96;
y[72LL*pitch]=-t114;
y[73LL*pitch]=t160;
y[74LL*pitch]=t52;
y[75LL*pitch]=-t53;
y[76LL*pitch]=-t79;
y[77LL*pitch]=-t80;
y[78LL*pitch]=-t97;
y[79LL*pitch]=t81;
y[80LL*pitch]=t28;
y[81LL*pitch]=-t120;
y[82LL*pitch]=t98;
y[83LL*pitch]=t82;
y[84LL*pitch]=t123;
y[85LL*pitch]=-t20;
y[86LL*pitch]=-t54;
y[87LL*pitch]=t55;
y[88LL*pitch]=t21;
y[89LL*pitch]=t40;
y[90LL*pitch]=t56;
y[91LL*pitch]=t57;
y[92LL*pitch]=t161;
y[93LL*pitch]=t83;
y[94LL*pitch]=t58;
y[95LL*pitch]=t9;
y[96LL*pitch]=t39;
y[97LL*pitch]=t162;
y[98LL*pitch]=t26;
y[99LL*pitch]=t84;
y[100LL*pitch]=t163;
y[101LL*pitch]=t59;
y[102LL*pitch]=t2;
y[103LL*pitch]=-t115;
y[104LL*pitch]=t60;
y[105LL*pitch]=t85;
y[106LL*pitch]=t164;
y[107LL*pitch]=t165;
y[108LL*pitch]=t35;
y[109LL*pitch]=-t61;
y[110LL*pitch]=t62;
y[111LL*pitch]=t166;
y[112LL*pitch]=-t127;
y[113LL*pitch]=t63;
y[114LL*pitch]=t87;

    }
}
int launch143_3(float*x,float*y,int m,int n,int d,int opt,int rows,int s0,int s1,cudaStream_t st){
    constexpr int L=1927*4;
#define LAUNCH(V,T) do {static int rc=cudaFuncSetAttribute(front143_3<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*L); if(rc)return rc; front143_3<V,T><<<m*n/V,T,V*L,st>>>(x,y,m,n,d,rows,s0,s1);} while(0)
    if(opt==0)LAUNCH(4,128);
    if(opt==1)LAUNCH(4,256);
    if(opt==2)LAUNCH(8,256);
    if(opt==3)LAUNCH(8,384);
    if(opt==4)LAUNCH(8,512);
    if(opt==5)LAUNCH(16,512);
#undef LAUNCH
    return cudaGetLastError();
}


template<int V,int T>
__global__ void front143_4(const float* __restrict__ X,float* __restrict__ Y,int m,int n,int depth,int rows,int s0,int s1){
    constexpr int A=10,B=4,C=4,D=2,R=115,S=26,BD=B*D;
    extern __shared__ float sm[];
    int tid=threadIdx.x,tx=tid%V,idx=blockIdx.x*V+tx,i=idx/n,u=idx%n;
    if(depth==2){u=tx%(V/4)+tx/(V/4)*(n/4)+(idx%n)/V*(V/4);idx=i*n+u;}
    int colstep=n>>depth;
    bool adjust=(i/(m>>depth))%2==1 && (u/colstep)%2==0;
    int pitch=m*n;
    for(int e=tid/V;e<BD;e+=T/V){
        int base=e/D*m+i;
        auto w=sm+e*V+tx;

int r0=base+0*B*m;auto x0=X+int64_t(r0/rows)*s0+(r0%rows)*s1+(e%D)*n+u;
float t1=x0[0*D*n];
float t2=x0[1*D*n];
float t3=x0[2*D*n];
float t4=x0[3*D*n];
int r1=base+1*B*m;auto x1=X+int64_t(r1/rows)*s0+(r1%rows)*s1+(e%D)*n+u;
float t5=x1[0*D*n];
float t6=x1[1*D*n];
float t7=x1[2*D*n];
float t8=x1[3*D*n];
int r2=base+2*B*m;auto x2=X+int64_t(r2/rows)*s0+(r2%rows)*s1+(e%D)*n+u;
float t9=x2[0*D*n];
float t10=x2[1*D*n];
float t11=x2[2*D*n];
float t12=x2[3*D*n];
int r3=base+3*B*m;auto x3=X+int64_t(r3/rows)*s0+(r3%rows)*s1+(e%D)*n+u;
float t13=x3[0*D*n];
float t14=x3[1*D*n];
float t15=x3[2*D*n];
float t16=x3[3*D*n];
int r4=base+4*B*m;auto x4=X+int64_t(r4/rows)*s0+(r4%rows)*s1+(e%D)*n+u;
float t17=x4[0*D*n];
float t18=x4[1*D*n];
float t19=x4[2*D*n];
float t20=x4[3*D*n];
int r5=base+5*B*m;auto x5=X+int64_t(r5/rows)*s0+(r5%rows)*s1+(e%D)*n+u;
float t21=x5[0*D*n];
float t22=x5[1*D*n];
float t23=x5[2*D*n];
float t24=x5[3*D*n];
int r6=base+6*B*m;auto x6=X+int64_t(r6/rows)*s0+(r6%rows)*s1+(e%D)*n+u;
float t25=x6[0*D*n];
float t26=x6[1*D*n];
float t27=x6[2*D*n];
float t28=x6[3*D*n];
int r7=base+7*B*m;auto x7=X+int64_t(r7/rows)*s0+(r7%rows)*s1+(e%D)*n+u;
float t29=x7[0*D*n];
float t30=x7[1*D*n];
float t31=x7[2*D*n];
float t32=x7[3*D*n];
int r8=base+8*B*m;auto x8=X+int64_t(r8/rows)*s0+(r8%rows)*s1+(e%D)*n+u;
float t33=x8[0*D*n];
float t34=x8[1*D*n];
float t35=x8[2*D*n];
float t36=x8[3*D*n];
int r9=base+9*B*m;auto x9=X+int64_t(r9/rows)*s0+(r9%rows)*s1+(e%D)*n+u;
float t37=x9[0*D*n];
float t38=x9[1*D*n];
float t39=x9[2*D*n];
float t40=x9[3*D*n];
if(depth==1){if(adjust){
t1+=x0[0*D*n+colstep];
t2+=x0[1*D*n+colstep];
t3+=x0[2*D*n+colstep];
t4+=x0[3*D*n+colstep];
t5+=x1[0*D*n+colstep];
t6+=x1[1*D*n+colstep];
t7+=x1[2*D*n+colstep];
t8+=x1[3*D*n+colstep];
t9+=x2[0*D*n+colstep];
t10+=x2[1*D*n+colstep];
t11+=x2[2*D*n+colstep];
t12+=x2[3*D*n+colstep];
t13+=x3[0*D*n+colstep];
t14+=x3[1*D*n+colstep];
t15+=x3[2*D*n+colstep];
t16+=x3[3*D*n+colstep];
t17+=x4[0*D*n+colstep];
t18+=x4[1*D*n+colstep];
t19+=x4[2*D*n+colstep];
t20+=x4[3*D*n+colstep];
t21+=x5[0*D*n+colstep];
t22+=x5[1*D*n+colstep];
t23+=x5[2*D*n+colstep];
t24+=x5[3*D*n+colstep];
t25+=x6[0*D*n+colstep];
t26+=x6[1*D*n+colstep];
t27+=x6[2*D*n+colstep];
t28+=x6[3*D*n+colstep];
t29+=x7[0*D*n+colstep];
t30+=x7[1*D*n+colstep];
t31+=x7[2*D*n+colstep];
t32+=x7[3*D*n+colstep];
t33+=x8[0*D*n+colstep];
t34+=x8[1*D*n+colstep];
t35+=x8[2*D*n+colstep];
t36+=x8[3*D*n+colstep];
t37+=x9[0*D*n+colstep];
t38+=x9[1*D*n+colstep];
t39+=x9[2*D*n+colstep];
t40+=x9[3*D*n+colstep];
}}else{
if(i>=m/2){
float z0=__shfl_xor_sync(__activemask(),t1,V/2,V);if(tx<V/2)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/2,V);if(tx<V/2)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/2,V);if(tx<V/2)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/2,V);if(tx<V/2)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/2,V);if(tx<V/2)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/2,V);if(tx<V/2)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/2,V);if(tx<V/2)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/2,V);if(tx<V/2)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/2,V);if(tx<V/2)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/2,V);if(tx<V/2)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/2,V);if(tx<V/2)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/2,V);if(tx<V/2)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/2,V);if(tx<V/2)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/2,V);if(tx<V/2)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/2,V);if(tx<V/2)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/2,V);if(tx<V/2)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/2,V);if(tx<V/2)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/2,V);if(tx<V/2)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/2,V);if(tx<V/2)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/2,V);if(tx<V/2)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/2,V);if(tx<V/2)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/2,V);if(tx<V/2)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/2,V);if(tx<V/2)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/2,V);if(tx<V/2)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/2,V);if(tx<V/2)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/2,V);if(tx<V/2)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/2,V);if(tx<V/2)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/2,V);if(tx<V/2)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/2,V);if(tx<V/2)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/2,V);if(tx<V/2)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/2,V);if(tx<V/2)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/2,V);if(tx<V/2)t32+=z31;
float z32=__shfl_xor_sync(__activemask(),t33,V/2,V);if(tx<V/2)t33+=z32;
float z33=__shfl_xor_sync(__activemask(),t34,V/2,V);if(tx<V/2)t34+=z33;
float z34=__shfl_xor_sync(__activemask(),t35,V/2,V);if(tx<V/2)t35+=z34;
float z35=__shfl_xor_sync(__activemask(),t36,V/2,V);if(tx<V/2)t36+=z35;
float z36=__shfl_xor_sync(__activemask(),t37,V/2,V);if(tx<V/2)t37+=z36;
float z37=__shfl_xor_sync(__activemask(),t38,V/2,V);if(tx<V/2)t38+=z37;
float z38=__shfl_xor_sync(__activemask(),t39,V/2,V);if(tx<V/2)t39+=z38;
float z39=__shfl_xor_sync(__activemask(),t40,V/2,V);if(tx<V/2)t40+=z39;
}if((i/(m/4))%2){
float z0=__shfl_xor_sync(__activemask(),t1,V/4,V);if(tx%(V/2)<V/4)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/4,V);if(tx%(V/2)<V/4)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/4,V);if(tx%(V/2)<V/4)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/4,V);if(tx%(V/2)<V/4)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/4,V);if(tx%(V/2)<V/4)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/4,V);if(tx%(V/2)<V/4)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/4,V);if(tx%(V/2)<V/4)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/4,V);if(tx%(V/2)<V/4)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/4,V);if(tx%(V/2)<V/4)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/4,V);if(tx%(V/2)<V/4)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/4,V);if(tx%(V/2)<V/4)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/4,V);if(tx%(V/2)<V/4)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/4,V);if(tx%(V/2)<V/4)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/4,V);if(tx%(V/2)<V/4)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/4,V);if(tx%(V/2)<V/4)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/4,V);if(tx%(V/2)<V/4)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/4,V);if(tx%(V/2)<V/4)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/4,V);if(tx%(V/2)<V/4)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/4,V);if(tx%(V/2)<V/4)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/4,V);if(tx%(V/2)<V/4)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/4,V);if(tx%(V/2)<V/4)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/4,V);if(tx%(V/2)<V/4)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/4,V);if(tx%(V/2)<V/4)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/4,V);if(tx%(V/2)<V/4)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/4,V);if(tx%(V/2)<V/4)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/4,V);if(tx%(V/2)<V/4)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/4,V);if(tx%(V/2)<V/4)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/4,V);if(tx%(V/2)<V/4)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/4,V);if(tx%(V/2)<V/4)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/4,V);if(tx%(V/2)<V/4)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/4,V);if(tx%(V/2)<V/4)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/4,V);if(tx%(V/2)<V/4)t32+=z31;
float z32=__shfl_xor_sync(__activemask(),t33,V/4,V);if(tx%(V/2)<V/4)t33+=z32;
float z33=__shfl_xor_sync(__activemask(),t34,V/4,V);if(tx%(V/2)<V/4)t34+=z33;
float z34=__shfl_xor_sync(__activemask(),t35,V/4,V);if(tx%(V/2)<V/4)t35+=z34;
float z35=__shfl_xor_sync(__activemask(),t36,V/4,V);if(tx%(V/2)<V/4)t36+=z35;
float z36=__shfl_xor_sync(__activemask(),t37,V/4,V);if(tx%(V/2)<V/4)t37+=z36;
float z37=__shfl_xor_sync(__activemask(),t38,V/4,V);if(tx%(V/2)<V/4)t38+=z37;
float z38=__shfl_xor_sync(__activemask(),t39,V/4,V);if(tx%(V/2)<V/4)t39+=z38;
float z39=__shfl_xor_sync(__activemask(),t40,V/4,V);if(tx%(V/2)<V/4)t40+=z39;
}}
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
w[0*(BD+1)*V]=t129;
w[1*(BD+1)*V]=t68;
w[2*(BD+1)*V]=t130;
w[3*(BD+1)*V]=t41;
w[4*(BD+1)*V]=-t101;
w[5*(BD+1)*V]=t102;
w[6*(BD+1)*V]=t132;
w[7*(BD+1)*V]=-t69;
w[8*(BD+1)*V]=t104;
w[9*(BD+1)*V]=-t5;
w[10*(BD+1)*V]=t105;
w[11*(BD+1)*V]=t133;
w[12*(BD+1)*V]=-t42;
w[13*(BD+1)*V]=t13;
w[14*(BD+1)*V]=t116;
w[15*(BD+1)*V]=t134;
w[16*(BD+1)*V]=-t108;
w[17*(BD+1)*V]=-t43;
w[18*(BD+1)*V]=t70;
w[19*(BD+1)*V]=t44;
w[20*(BD+1)*V]=-t109;
w[21*(BD+1)*V]=-t45;
w[22*(BD+1)*V]=t71;
w[23*(BD+1)*V]=-t46;
w[24*(BD+1)*V]=t135;
w[25*(BD+1)*V]=t138;
w[26*(BD+1)*V]=t47;
w[27*(BD+1)*V]=t139;
w[28*(BD+1)*V]=t140;
w[29*(BD+1)*V]=t141;
w[30*(BD+1)*V]=t72;
w[31*(BD+1)*V]=t73;
w[32*(BD+1)*V]=t91;
w[33*(BD+1)*V]=-t128;
w[34*(BD+1)*V]=t142;
w[35*(BD+1)*V]=t92;
w[36*(BD+1)*V]=t19;
w[37*(BD+1)*V]=t143;
w[38*(BD+1)*V]=-t48;
w[39*(BD+1)*V]=t144;
w[40*(BD+1)*V]=-t126;
w[41*(BD+1)*V]=-t49;
w[42*(BD+1)*V]=t74;
w[43*(BD+1)*V]=t145;
w[44*(BD+1)*V]=t146;
w[45*(BD+1)*V]=-t32;
w[46*(BD+1)*V]=t16;
w[47*(BD+1)*V]=-t50;
w[48*(BD+1)*V]=t147;
w[49*(BD+1)*V]=-t110;
w[50*(BD+1)*V]=-t75;
w[51*(BD+1)*V]=t148;
w[52*(BD+1)*V]=t149;
w[53*(BD+1)*V]=t150;
w[54*(BD+1)*V]=t76;
w[55*(BD+1)*V]=t151;
w[56*(BD+1)*V]=t93;
w[57*(BD+1)*V]=t153;
w[58*(BD+1)*V]=t154;
w[59*(BD+1)*V]=-t51;
w[60*(BD+1)*V]=t156;
w[61*(BD+1)*V]=t158;
w[62*(BD+1)*V]=t6;
w[63*(BD+1)*V]=-t117;
w[64*(BD+1)*V]=-t10;
w[65*(BD+1)*V]=t111;
w[66*(BD+1)*V]=-t94;
w[67*(BD+1)*V]=t78;
w[68*(BD+1)*V]=t159;
w[69*(BD+1)*V]=-t95;
w[70*(BD+1)*V]=-t3;
w[71*(BD+1)*V]=t96;
w[72*(BD+1)*V]=-t114;
w[73*(BD+1)*V]=t160;
w[74*(BD+1)*V]=t52;
w[75*(BD+1)*V]=-t53;
w[76*(BD+1)*V]=-t79;
w[77*(BD+1)*V]=-t80;
w[78*(BD+1)*V]=-t97;
w[79*(BD+1)*V]=t81;
w[80*(BD+1)*V]=t28;
w[81*(BD+1)*V]=-t120;
w[82*(BD+1)*V]=t98;
w[83*(BD+1)*V]=t82;
w[84*(BD+1)*V]=t123;
w[85*(BD+1)*V]=-t20;
w[86*(BD+1)*V]=-t54;
w[87*(BD+1)*V]=t55;
w[88*(BD+1)*V]=t21;
w[89*(BD+1)*V]=t40;
w[90*(BD+1)*V]=t56;
w[91*(BD+1)*V]=t57;
w[92*(BD+1)*V]=t161;
w[93*(BD+1)*V]=t83;
w[94*(BD+1)*V]=t58;
w[95*(BD+1)*V]=t9;
w[96*(BD+1)*V]=t39;
w[97*(BD+1)*V]=t162;
w[98*(BD+1)*V]=t26;
w[99*(BD+1)*V]=t84;
w[100*(BD+1)*V]=t163;
w[101*(BD+1)*V]=t59;
w[102*(BD+1)*V]=t2;
w[103*(BD+1)*V]=-t115;
w[104*(BD+1)*V]=t60;
w[105*(BD+1)*V]=t85;
w[106*(BD+1)*V]=t164;
w[107*(BD+1)*V]=t165;
w[108*(BD+1)*V]=t35;
w[109*(BD+1)*V]=-t61;
w[110*(BD+1)*V]=t62;
w[111*(BD+1)*V]=t166;
w[112*(BD+1)*V]=-t127;
w[113*(BD+1)*V]=t63;
w[114*(BD+1)*V]=t87;
}
    __syncthreads();
    for(int e=tid/V;e<R;e+=T/V){
        auto w=sm+e*(BD+1)*V+tx;
        auto y=Y+int64_t(e)*S*pitch+idx;

float t1=w[0*V];
float t2=w[1*V];
float t3=w[2*V];
float t4=w[3*V];
float t5=w[4*V];
float t6=w[5*V];
float t7=w[6*V];
float t8=w[7*V];
float t9=t1+-t5;
float t10=t3+-t4;
float t11=t5+-t7;
float t12=t4+-t8;
float t13=t2+t10;
float t14=t6+t9;
float t15=t2+-t4;
float t16=t8+t10;
float t17=t11+-t6;
float t18=t11+-t15;
float t19=t8+t17;
float t20=t19+-t18;
float t21=t16+-t7;
float t22=t1+-t13;
float t23=t5+-t6;
float t24=t7+t9;
float t25=t9+-t12;
float t26=t14+-t2;
y[0LL*pitch]=t12;
y[1LL*pitch]=t20;
y[2LL*pitch]=t18;
y[3LL*pitch]=t3;
y[4LL*pitch]=t15;
y[5LL*pitch]=t8;
y[6LL*pitch]=t21;
y[7LL*pitch]=t13;
y[8LL*pitch]=t22;
y[9LL*pitch]=t17;
y[10LL*pitch]=t23;
y[11LL*pitch]=t2;
y[12LL*pitch]=t4;
y[13LL*pitch]=t16;
y[14LL*pitch]=t24;
y[15LL*pitch]=t10;
y[16LL*pitch]=t6;
y[17LL*pitch]=t11;
y[18LL*pitch]=t3;
y[19LL*pitch]=t14;
y[20LL*pitch]=t1;
y[21LL*pitch]=t19;
y[22LL*pitch]=t25;
y[23LL*pitch]=t9;
y[24LL*pitch]=t26;
y[25LL*pitch]=t7;

    }
}
int launch143_4(float*x,float*y,int m,int n,int d,int opt,int rows,int s0,int s1,cudaStream_t st){
    constexpr int L=1035*4;
#define LAUNCH(V,T) do {static int rc=cudaFuncSetAttribute(front143_4<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*L); if(rc)return rc; front143_4<V,T><<<m*n/V,T,V*L,st>>>(x,y,m,n,d,rows,s0,s1);} while(0)
    if(opt==0)LAUNCH(4,128);
    if(opt==1)LAUNCH(4,256);
    if(opt==2)LAUNCH(8,256);
    if(opt==3)LAUNCH(8,384);
    if(opt==4)LAUNCH(8,512);
    if(opt==5)LAUNCH(16,512);
#undef LAUNCH
    return cudaGetLastError();
}


template<int V,int T>
__global__ void front143_5(const float* __restrict__ X,float* __restrict__ Y,int m,int n,int depth,int rows,int s0,int s1){
    constexpr int A=4,B=10,C=4,D=4,R=26,S=115,BD=B*D;
    extern __shared__ float sm[];
    int tid=threadIdx.x,tx=tid%V,idx=blockIdx.x*V+tx,i=idx/n,u=idx%n;
    if(depth==2){u=tx%(V/4)+tx/(V/4)*(n/4)+(idx%n)/V*(V/4);idx=i*n+u;}
    int colstep=n>>depth;
    bool adjust=(i/(m>>depth))%2==1 && (u/colstep)%2==0;
    int pitch=m*n;
    for(int e=tid/V;e<BD;e+=T/V){
        int base=e/D*m+i;
        auto w=sm+e*V+tx;

int r0=base+0*B*m;auto x0=X+int64_t(r0/rows)*s0+(r0%rows)*s1+(e%D)*n+u;
float t1=x0[0*D*n];
float t2=x0[1*D*n];
float t3=x0[2*D*n];
float t4=x0[3*D*n];
int r1=base+1*B*m;auto x1=X+int64_t(r1/rows)*s0+(r1%rows)*s1+(e%D)*n+u;
float t5=x1[0*D*n];
float t6=x1[1*D*n];
float t7=x1[2*D*n];
float t8=x1[3*D*n];
int r2=base+2*B*m;auto x2=X+int64_t(r2/rows)*s0+(r2%rows)*s1+(e%D)*n+u;
float t9=x2[0*D*n];
float t10=x2[1*D*n];
float t11=x2[2*D*n];
float t12=x2[3*D*n];
int r3=base+3*B*m;auto x3=X+int64_t(r3/rows)*s0+(r3%rows)*s1+(e%D)*n+u;
float t13=x3[0*D*n];
float t14=x3[1*D*n];
float t15=x3[2*D*n];
float t16=x3[3*D*n];
if(depth==1){if(adjust){
t1+=x0[0*D*n+colstep];
t2+=x0[1*D*n+colstep];
t3+=x0[2*D*n+colstep];
t4+=x0[3*D*n+colstep];
t5+=x1[0*D*n+colstep];
t6+=x1[1*D*n+colstep];
t7+=x1[2*D*n+colstep];
t8+=x1[3*D*n+colstep];
t9+=x2[0*D*n+colstep];
t10+=x2[1*D*n+colstep];
t11+=x2[2*D*n+colstep];
t12+=x2[3*D*n+colstep];
t13+=x3[0*D*n+colstep];
t14+=x3[1*D*n+colstep];
t15+=x3[2*D*n+colstep];
t16+=x3[3*D*n+colstep];
}}else{
if(i>=m/2){
float z0=__shfl_xor_sync(__activemask(),t1,V/2,V);if(tx<V/2)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/2,V);if(tx<V/2)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/2,V);if(tx<V/2)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/2,V);if(tx<V/2)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/2,V);if(tx<V/2)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/2,V);if(tx<V/2)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/2,V);if(tx<V/2)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/2,V);if(tx<V/2)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/2,V);if(tx<V/2)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/2,V);if(tx<V/2)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/2,V);if(tx<V/2)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/2,V);if(tx<V/2)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/2,V);if(tx<V/2)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/2,V);if(tx<V/2)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/2,V);if(tx<V/2)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/2,V);if(tx<V/2)t16+=z15;
}if((i/(m/4))%2){
float z0=__shfl_xor_sync(__activemask(),t1,V/4,V);if(tx%(V/2)<V/4)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/4,V);if(tx%(V/2)<V/4)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/4,V);if(tx%(V/2)<V/4)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/4,V);if(tx%(V/2)<V/4)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/4,V);if(tx%(V/2)<V/4)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/4,V);if(tx%(V/2)<V/4)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/4,V);if(tx%(V/2)<V/4)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/4,V);if(tx%(V/2)<V/4)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/4,V);if(tx%(V/2)<V/4)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/4,V);if(tx%(V/2)<V/4)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/4,V);if(tx%(V/2)<V/4)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/4,V);if(tx%(V/2)<V/4)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/4,V);if(tx%(V/2)<V/4)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/4,V);if(tx%(V/2)<V/4)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/4,V);if(tx%(V/2)<V/4)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/4,V);if(tx%(V/2)<V/4)t16+=z15;
}}
float t17=t13+-t14;
float t18=t6+-t17;
float t19=t12+t16;
float t20=t19+-t13;
float t21=t2+t10;
float t22=t21+-t9;
float t23=t4+t8;
float t24=t23+-t5;
float t25=t3+t11;
float t26=t25+-t4;
float t27=t17+-t15;
float t28=t11+-t27;
float t29=t26+-t27;
float t30=t6+t7;
float t31=t30+-t8;
float t32=t6+t28;
float t33=t25+-t24;
float t34=t6+t14;
float t35=t21+-t20;
float t36=t1+-t24;
float t37=t29+t31;
float t38=t23+-t18;
float t39=t26+-t12;
float t40=t1+-t22;
float t41=t13+-t16;
float t42=t9+-t10;
float t43=t42+-t28;
w[0*(BD+1)*V]=t32;
w[1*(BD+1)*V]=t11;
w[2*(BD+1)*V]=t26;
w[3*(BD+1)*V]=t31;
w[4*(BD+1)*V]=t33;
w[5*(BD+1)*V]=t34;
w[6*(BD+1)*V]=t17;
w[7*(BD+1)*V]=t24;
w[8*(BD+1)*V]=t4;
w[9*(BD+1)*V]=t20;
w[10*(BD+1)*V]=t35;
w[11*(BD+1)*V]=t36;
w[12*(BD+1)*V]=t37;
w[13*(BD+1)*V]=t18;
w[14*(BD+1)*V]=t29;
w[15*(BD+1)*V]=t38;
w[16*(BD+1)*V]=t9;
w[17*(BD+1)*V]=t39;
w[18*(BD+1)*V]=t5;
w[19*(BD+1)*V]=t22;
w[20*(BD+1)*V]=t40;
w[21*(BD+1)*V]=t41;
w[22*(BD+1)*V]=t28;
w[23*(BD+1)*V]=t43;
w[24*(BD+1)*V]=t2;
w[25*(BD+1)*V]=t19;
}
    __syncthreads();
    for(int e=tid/V;e<R;e+=T/V){
        auto w=sm+e*(BD+1)*V+tx;
        auto y=Y+int64_t(e)*S*pitch+idx;

float t1=w[0*V];
float t2=w[1*V];
float t3=w[2*V];
float t4=w[3*V];
float t5=w[4*V];
float t6=w[5*V];
float t7=w[6*V];
float t8=w[7*V];
float t9=w[8*V];
float t10=w[9*V];
float t11=w[10*V];
float t12=w[11*V];
float t13=w[12*V];
float t14=w[13*V];
float t15=w[14*V];
float t16=w[15*V];
float t17=w[16*V];
float t18=w[17*V];
float t19=w[18*V];
float t20=w[19*V];
float t21=w[20*V];
float t22=w[21*V];
float t23=w[22*V];
float t24=w[23*V];
float t25=w[24*V];
float t26=w[25*V];
float t27=w[26*V];
float t28=w[27*V];
float t29=w[28*V];
float t30=w[29*V];
float t31=w[30*V];
float t32=w[31*V];
float t33=w[32*V];
float t34=w[33*V];
float t35=w[34*V];
float t36=w[35*V];
float t37=w[36*V];
float t38=w[37*V];
float t39=w[38*V];
float t40=w[39*V];
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
y[0LL*pitch]=t129;
y[1LL*pitch]=t68;
y[2LL*pitch]=t130;
y[3LL*pitch]=t41;
y[4LL*pitch]=-t101;
y[5LL*pitch]=t102;
y[6LL*pitch]=t132;
y[7LL*pitch]=-t69;
y[8LL*pitch]=t104;
y[9LL*pitch]=-t5;
y[10LL*pitch]=t105;
y[11LL*pitch]=t133;
y[12LL*pitch]=-t42;
y[13LL*pitch]=t13;
y[14LL*pitch]=t116;
y[15LL*pitch]=t134;
y[16LL*pitch]=-t108;
y[17LL*pitch]=-t43;
y[18LL*pitch]=t70;
y[19LL*pitch]=t44;
y[20LL*pitch]=-t109;
y[21LL*pitch]=-t45;
y[22LL*pitch]=t71;
y[23LL*pitch]=-t46;
y[24LL*pitch]=t135;
y[25LL*pitch]=t138;
y[26LL*pitch]=t47;
y[27LL*pitch]=t139;
y[28LL*pitch]=t140;
y[29LL*pitch]=t141;
y[30LL*pitch]=t72;
y[31LL*pitch]=t73;
y[32LL*pitch]=t91;
y[33LL*pitch]=-t128;
y[34LL*pitch]=t142;
y[35LL*pitch]=t92;
y[36LL*pitch]=t19;
y[37LL*pitch]=t143;
y[38LL*pitch]=-t48;
y[39LL*pitch]=t144;
y[40LL*pitch]=-t126;
y[41LL*pitch]=-t49;
y[42LL*pitch]=t74;
y[43LL*pitch]=t145;
y[44LL*pitch]=t146;
y[45LL*pitch]=-t32;
y[46LL*pitch]=t16;
y[47LL*pitch]=-t50;
y[48LL*pitch]=t147;
y[49LL*pitch]=-t110;
y[50LL*pitch]=-t75;
y[51LL*pitch]=t148;
y[52LL*pitch]=t149;
y[53LL*pitch]=t150;
y[54LL*pitch]=t76;
y[55LL*pitch]=t151;
y[56LL*pitch]=t93;
y[57LL*pitch]=t153;
y[58LL*pitch]=t154;
y[59LL*pitch]=-t51;
y[60LL*pitch]=t156;
y[61LL*pitch]=t158;
y[62LL*pitch]=t6;
y[63LL*pitch]=-t117;
y[64LL*pitch]=-t10;
y[65LL*pitch]=t111;
y[66LL*pitch]=-t94;
y[67LL*pitch]=t78;
y[68LL*pitch]=t159;
y[69LL*pitch]=-t95;
y[70LL*pitch]=-t3;
y[71LL*pitch]=t96;
y[72LL*pitch]=-t114;
y[73LL*pitch]=t160;
y[74LL*pitch]=t52;
y[75LL*pitch]=-t53;
y[76LL*pitch]=-t79;
y[77LL*pitch]=-t80;
y[78LL*pitch]=-t97;
y[79LL*pitch]=t81;
y[80LL*pitch]=t28;
y[81LL*pitch]=-t120;
y[82LL*pitch]=t98;
y[83LL*pitch]=t82;
y[84LL*pitch]=t123;
y[85LL*pitch]=-t20;
y[86LL*pitch]=-t54;
y[87LL*pitch]=t55;
y[88LL*pitch]=t21;
y[89LL*pitch]=t40;
y[90LL*pitch]=t56;
y[91LL*pitch]=t57;
y[92LL*pitch]=t161;
y[93LL*pitch]=t83;
y[94LL*pitch]=t58;
y[95LL*pitch]=t9;
y[96LL*pitch]=t39;
y[97LL*pitch]=t162;
y[98LL*pitch]=t26;
y[99LL*pitch]=t84;
y[100LL*pitch]=t163;
y[101LL*pitch]=t59;
y[102LL*pitch]=t2;
y[103LL*pitch]=-t115;
y[104LL*pitch]=t60;
y[105LL*pitch]=t85;
y[106LL*pitch]=t164;
y[107LL*pitch]=t165;
y[108LL*pitch]=t35;
y[109LL*pitch]=-t61;
y[110LL*pitch]=t62;
y[111LL*pitch]=t166;
y[112LL*pitch]=-t127;
y[113LL*pitch]=t63;
y[114LL*pitch]=t87;

    }
}
int launch143_5(float*x,float*y,int m,int n,int d,int opt,int rows,int s0,int s1,cudaStream_t st){
    constexpr int L=1066*4;
#define LAUNCH(V,T) do {static int rc=cudaFuncSetAttribute(front143_5<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*L); if(rc)return rc; front143_5<V,T><<<m*n/V,T,V*L,st>>>(x,y,m,n,d,rows,s0,s1);} while(0)
    if(opt==0)LAUNCH(4,128);
    if(opt==1)LAUNCH(4,256);
    if(opt==2)LAUNCH(8,256);
    if(opt==3)LAUNCH(8,384);
    if(opt==4)LAUNCH(8,512);
    if(opt==5)LAUNCH(16,512);
#undef LAUNCH
    return cudaGetLastError();
}


template<int V,int T>
__global__ void front143_6(const float* __restrict__ X,float* __restrict__ Y,int m,int n,int depth,int rows,int s0,int s1){
    constexpr int A=10,B=6,C=4,D=2,R=115,S=39,BD=B*D;
    extern __shared__ float sm[];
    int tid=threadIdx.x,tx=tid%V,idx=blockIdx.x*V+tx,i=idx/n,u=idx%n;
    if(depth==2){u=tx%(V/4)+tx/(V/4)*(n/4)+(idx%n)/V*(V/4);idx=i*n+u;}
    int colstep=n>>depth;
    bool adjust=(i/(m>>depth))%2==1 && (u/colstep)%2==0;
    int pitch=m*n;
    for(int e=tid/V;e<BD;e+=T/V){
        int base=e/D*m+i;
        auto w=sm+e*V+tx;

int r0=base+0*B*m;auto x0=X+int64_t(r0/rows)*s0+(r0%rows)*s1+(e%D)*n+u;
float t1=x0[0*D*n];
float t2=x0[1*D*n];
float t3=x0[2*D*n];
float t4=x0[3*D*n];
int r1=base+1*B*m;auto x1=X+int64_t(r1/rows)*s0+(r1%rows)*s1+(e%D)*n+u;
float t5=x1[0*D*n];
float t6=x1[1*D*n];
float t7=x1[2*D*n];
float t8=x1[3*D*n];
int r2=base+2*B*m;auto x2=X+int64_t(r2/rows)*s0+(r2%rows)*s1+(e%D)*n+u;
float t9=x2[0*D*n];
float t10=x2[1*D*n];
float t11=x2[2*D*n];
float t12=x2[3*D*n];
int r3=base+3*B*m;auto x3=X+int64_t(r3/rows)*s0+(r3%rows)*s1+(e%D)*n+u;
float t13=x3[0*D*n];
float t14=x3[1*D*n];
float t15=x3[2*D*n];
float t16=x3[3*D*n];
int r4=base+4*B*m;auto x4=X+int64_t(r4/rows)*s0+(r4%rows)*s1+(e%D)*n+u;
float t17=x4[0*D*n];
float t18=x4[1*D*n];
float t19=x4[2*D*n];
float t20=x4[3*D*n];
int r5=base+5*B*m;auto x5=X+int64_t(r5/rows)*s0+(r5%rows)*s1+(e%D)*n+u;
float t21=x5[0*D*n];
float t22=x5[1*D*n];
float t23=x5[2*D*n];
float t24=x5[3*D*n];
int r6=base+6*B*m;auto x6=X+int64_t(r6/rows)*s0+(r6%rows)*s1+(e%D)*n+u;
float t25=x6[0*D*n];
float t26=x6[1*D*n];
float t27=x6[2*D*n];
float t28=x6[3*D*n];
int r7=base+7*B*m;auto x7=X+int64_t(r7/rows)*s0+(r7%rows)*s1+(e%D)*n+u;
float t29=x7[0*D*n];
float t30=x7[1*D*n];
float t31=x7[2*D*n];
float t32=x7[3*D*n];
int r8=base+8*B*m;auto x8=X+int64_t(r8/rows)*s0+(r8%rows)*s1+(e%D)*n+u;
float t33=x8[0*D*n];
float t34=x8[1*D*n];
float t35=x8[2*D*n];
float t36=x8[3*D*n];
int r9=base+9*B*m;auto x9=X+int64_t(r9/rows)*s0+(r9%rows)*s1+(e%D)*n+u;
float t37=x9[0*D*n];
float t38=x9[1*D*n];
float t39=x9[2*D*n];
float t40=x9[3*D*n];
if(depth==1){if(adjust){
t1+=x0[0*D*n+colstep];
t2+=x0[1*D*n+colstep];
t3+=x0[2*D*n+colstep];
t4+=x0[3*D*n+colstep];
t5+=x1[0*D*n+colstep];
t6+=x1[1*D*n+colstep];
t7+=x1[2*D*n+colstep];
t8+=x1[3*D*n+colstep];
t9+=x2[0*D*n+colstep];
t10+=x2[1*D*n+colstep];
t11+=x2[2*D*n+colstep];
t12+=x2[3*D*n+colstep];
t13+=x3[0*D*n+colstep];
t14+=x3[1*D*n+colstep];
t15+=x3[2*D*n+colstep];
t16+=x3[3*D*n+colstep];
t17+=x4[0*D*n+colstep];
t18+=x4[1*D*n+colstep];
t19+=x4[2*D*n+colstep];
t20+=x4[3*D*n+colstep];
t21+=x5[0*D*n+colstep];
t22+=x5[1*D*n+colstep];
t23+=x5[2*D*n+colstep];
t24+=x5[3*D*n+colstep];
t25+=x6[0*D*n+colstep];
t26+=x6[1*D*n+colstep];
t27+=x6[2*D*n+colstep];
t28+=x6[3*D*n+colstep];
t29+=x7[0*D*n+colstep];
t30+=x7[1*D*n+colstep];
t31+=x7[2*D*n+colstep];
t32+=x7[3*D*n+colstep];
t33+=x8[0*D*n+colstep];
t34+=x8[1*D*n+colstep];
t35+=x8[2*D*n+colstep];
t36+=x8[3*D*n+colstep];
t37+=x9[0*D*n+colstep];
t38+=x9[1*D*n+colstep];
t39+=x9[2*D*n+colstep];
t40+=x9[3*D*n+colstep];
}}else{
if(i>=m/2){
float z0=__shfl_xor_sync(__activemask(),t1,V/2,V);if(tx<V/2)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/2,V);if(tx<V/2)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/2,V);if(tx<V/2)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/2,V);if(tx<V/2)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/2,V);if(tx<V/2)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/2,V);if(tx<V/2)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/2,V);if(tx<V/2)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/2,V);if(tx<V/2)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/2,V);if(tx<V/2)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/2,V);if(tx<V/2)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/2,V);if(tx<V/2)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/2,V);if(tx<V/2)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/2,V);if(tx<V/2)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/2,V);if(tx<V/2)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/2,V);if(tx<V/2)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/2,V);if(tx<V/2)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/2,V);if(tx<V/2)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/2,V);if(tx<V/2)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/2,V);if(tx<V/2)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/2,V);if(tx<V/2)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/2,V);if(tx<V/2)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/2,V);if(tx<V/2)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/2,V);if(tx<V/2)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/2,V);if(tx<V/2)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/2,V);if(tx<V/2)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/2,V);if(tx<V/2)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/2,V);if(tx<V/2)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/2,V);if(tx<V/2)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/2,V);if(tx<V/2)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/2,V);if(tx<V/2)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/2,V);if(tx<V/2)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/2,V);if(tx<V/2)t32+=z31;
float z32=__shfl_xor_sync(__activemask(),t33,V/2,V);if(tx<V/2)t33+=z32;
float z33=__shfl_xor_sync(__activemask(),t34,V/2,V);if(tx<V/2)t34+=z33;
float z34=__shfl_xor_sync(__activemask(),t35,V/2,V);if(tx<V/2)t35+=z34;
float z35=__shfl_xor_sync(__activemask(),t36,V/2,V);if(tx<V/2)t36+=z35;
float z36=__shfl_xor_sync(__activemask(),t37,V/2,V);if(tx<V/2)t37+=z36;
float z37=__shfl_xor_sync(__activemask(),t38,V/2,V);if(tx<V/2)t38+=z37;
float z38=__shfl_xor_sync(__activemask(),t39,V/2,V);if(tx<V/2)t39+=z38;
float z39=__shfl_xor_sync(__activemask(),t40,V/2,V);if(tx<V/2)t40+=z39;
}if((i/(m/4))%2){
float z0=__shfl_xor_sync(__activemask(),t1,V/4,V);if(tx%(V/2)<V/4)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/4,V);if(tx%(V/2)<V/4)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/4,V);if(tx%(V/2)<V/4)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/4,V);if(tx%(V/2)<V/4)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/4,V);if(tx%(V/2)<V/4)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/4,V);if(tx%(V/2)<V/4)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/4,V);if(tx%(V/2)<V/4)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/4,V);if(tx%(V/2)<V/4)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/4,V);if(tx%(V/2)<V/4)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/4,V);if(tx%(V/2)<V/4)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/4,V);if(tx%(V/2)<V/4)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/4,V);if(tx%(V/2)<V/4)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/4,V);if(tx%(V/2)<V/4)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/4,V);if(tx%(V/2)<V/4)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/4,V);if(tx%(V/2)<V/4)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/4,V);if(tx%(V/2)<V/4)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/4,V);if(tx%(V/2)<V/4)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/4,V);if(tx%(V/2)<V/4)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/4,V);if(tx%(V/2)<V/4)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/4,V);if(tx%(V/2)<V/4)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/4,V);if(tx%(V/2)<V/4)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/4,V);if(tx%(V/2)<V/4)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/4,V);if(tx%(V/2)<V/4)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/4,V);if(tx%(V/2)<V/4)t24+=z23;
float z24=__shfl_xor_sync(__activemask(),t25,V/4,V);if(tx%(V/2)<V/4)t25+=z24;
float z25=__shfl_xor_sync(__activemask(),t26,V/4,V);if(tx%(V/2)<V/4)t26+=z25;
float z26=__shfl_xor_sync(__activemask(),t27,V/4,V);if(tx%(V/2)<V/4)t27+=z26;
float z27=__shfl_xor_sync(__activemask(),t28,V/4,V);if(tx%(V/2)<V/4)t28+=z27;
float z28=__shfl_xor_sync(__activemask(),t29,V/4,V);if(tx%(V/2)<V/4)t29+=z28;
float z29=__shfl_xor_sync(__activemask(),t30,V/4,V);if(tx%(V/2)<V/4)t30+=z29;
float z30=__shfl_xor_sync(__activemask(),t31,V/4,V);if(tx%(V/2)<V/4)t31+=z30;
float z31=__shfl_xor_sync(__activemask(),t32,V/4,V);if(tx%(V/2)<V/4)t32+=z31;
float z32=__shfl_xor_sync(__activemask(),t33,V/4,V);if(tx%(V/2)<V/4)t33+=z32;
float z33=__shfl_xor_sync(__activemask(),t34,V/4,V);if(tx%(V/2)<V/4)t34+=z33;
float z34=__shfl_xor_sync(__activemask(),t35,V/4,V);if(tx%(V/2)<V/4)t35+=z34;
float z35=__shfl_xor_sync(__activemask(),t36,V/4,V);if(tx%(V/2)<V/4)t36+=z35;
float z36=__shfl_xor_sync(__activemask(),t37,V/4,V);if(tx%(V/2)<V/4)t37+=z36;
float z37=__shfl_xor_sync(__activemask(),t38,V/4,V);if(tx%(V/2)<V/4)t38+=z37;
float z38=__shfl_xor_sync(__activemask(),t39,V/4,V);if(tx%(V/2)<V/4)t39+=z38;
float z39=__shfl_xor_sync(__activemask(),t40,V/4,V);if(tx%(V/2)<V/4)t40+=z39;
}}
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
w[0*(BD+1)*V]=t129;
w[1*(BD+1)*V]=t68;
w[2*(BD+1)*V]=t130;
w[3*(BD+1)*V]=t41;
w[4*(BD+1)*V]=-t101;
w[5*(BD+1)*V]=t102;
w[6*(BD+1)*V]=t132;
w[7*(BD+1)*V]=-t69;
w[8*(BD+1)*V]=t104;
w[9*(BD+1)*V]=-t5;
w[10*(BD+1)*V]=t105;
w[11*(BD+1)*V]=t133;
w[12*(BD+1)*V]=-t42;
w[13*(BD+1)*V]=t13;
w[14*(BD+1)*V]=t116;
w[15*(BD+1)*V]=t134;
w[16*(BD+1)*V]=-t108;
w[17*(BD+1)*V]=-t43;
w[18*(BD+1)*V]=t70;
w[19*(BD+1)*V]=t44;
w[20*(BD+1)*V]=-t109;
w[21*(BD+1)*V]=-t45;
w[22*(BD+1)*V]=t71;
w[23*(BD+1)*V]=-t46;
w[24*(BD+1)*V]=t135;
w[25*(BD+1)*V]=t138;
w[26*(BD+1)*V]=t47;
w[27*(BD+1)*V]=t139;
w[28*(BD+1)*V]=t140;
w[29*(BD+1)*V]=t141;
w[30*(BD+1)*V]=t72;
w[31*(BD+1)*V]=t73;
w[32*(BD+1)*V]=t91;
w[33*(BD+1)*V]=-t128;
w[34*(BD+1)*V]=t142;
w[35*(BD+1)*V]=t92;
w[36*(BD+1)*V]=t19;
w[37*(BD+1)*V]=t143;
w[38*(BD+1)*V]=-t48;
w[39*(BD+1)*V]=t144;
w[40*(BD+1)*V]=-t126;
w[41*(BD+1)*V]=-t49;
w[42*(BD+1)*V]=t74;
w[43*(BD+1)*V]=t145;
w[44*(BD+1)*V]=t146;
w[45*(BD+1)*V]=-t32;
w[46*(BD+1)*V]=t16;
w[47*(BD+1)*V]=-t50;
w[48*(BD+1)*V]=t147;
w[49*(BD+1)*V]=-t110;
w[50*(BD+1)*V]=-t75;
w[51*(BD+1)*V]=t148;
w[52*(BD+1)*V]=t149;
w[53*(BD+1)*V]=t150;
w[54*(BD+1)*V]=t76;
w[55*(BD+1)*V]=t151;
w[56*(BD+1)*V]=t93;
w[57*(BD+1)*V]=t153;
w[58*(BD+1)*V]=t154;
w[59*(BD+1)*V]=-t51;
w[60*(BD+1)*V]=t156;
w[61*(BD+1)*V]=t158;
w[62*(BD+1)*V]=t6;
w[63*(BD+1)*V]=-t117;
w[64*(BD+1)*V]=-t10;
w[65*(BD+1)*V]=t111;
w[66*(BD+1)*V]=-t94;
w[67*(BD+1)*V]=t78;
w[68*(BD+1)*V]=t159;
w[69*(BD+1)*V]=-t95;
w[70*(BD+1)*V]=-t3;
w[71*(BD+1)*V]=t96;
w[72*(BD+1)*V]=-t114;
w[73*(BD+1)*V]=t160;
w[74*(BD+1)*V]=t52;
w[75*(BD+1)*V]=-t53;
w[76*(BD+1)*V]=-t79;
w[77*(BD+1)*V]=-t80;
w[78*(BD+1)*V]=-t97;
w[79*(BD+1)*V]=t81;
w[80*(BD+1)*V]=t28;
w[81*(BD+1)*V]=-t120;
w[82*(BD+1)*V]=t98;
w[83*(BD+1)*V]=t82;
w[84*(BD+1)*V]=t123;
w[85*(BD+1)*V]=-t20;
w[86*(BD+1)*V]=-t54;
w[87*(BD+1)*V]=t55;
w[88*(BD+1)*V]=t21;
w[89*(BD+1)*V]=t40;
w[90*(BD+1)*V]=t56;
w[91*(BD+1)*V]=t57;
w[92*(BD+1)*V]=t161;
w[93*(BD+1)*V]=t83;
w[94*(BD+1)*V]=t58;
w[95*(BD+1)*V]=t9;
w[96*(BD+1)*V]=t39;
w[97*(BD+1)*V]=t162;
w[98*(BD+1)*V]=t26;
w[99*(BD+1)*V]=t84;
w[100*(BD+1)*V]=t163;
w[101*(BD+1)*V]=t59;
w[102*(BD+1)*V]=t2;
w[103*(BD+1)*V]=-t115;
w[104*(BD+1)*V]=t60;
w[105*(BD+1)*V]=t85;
w[106*(BD+1)*V]=t164;
w[107*(BD+1)*V]=t165;
w[108*(BD+1)*V]=t35;
w[109*(BD+1)*V]=-t61;
w[110*(BD+1)*V]=t62;
w[111*(BD+1)*V]=t166;
w[112*(BD+1)*V]=-t127;
w[113*(BD+1)*V]=t63;
w[114*(BD+1)*V]=t87;
}
    __syncthreads();
    for(int e=tid/V;e<R;e+=T/V){
        auto w=sm+e*(BD+1)*V+tx;
        auto y=Y+int64_t(e)*S*pitch+idx;

float t1=w[0*V];
float t2=w[1*V];
float t3=w[2*V];
float t4=w[3*V];
float t5=w[4*V];
float t6=w[5*V];
float t7=w[6*V];
float t8=w[7*V];
float t9=w[8*V];
float t10=w[9*V];
float t11=w[10*V];
float t12=w[11*V];
float t13=-t7+t5;
float t14=t11+t5;
float t15=-t12+t11;
float t16=t4+-t3;
float t17=t12+t6;
float t18=t10+-t4;
float t19=-t9+t1;
float t20=t3+t18;
float t21=-t8+t15;
float t22=-t2+t19;
float t23=t8+-t16;
float t24=t6+-t13;
float t25=t1+t14;
float t26=t10+t15;
float t27=t2+-t25;
float t28=t6+-t5;
float t29=-t7+t23;
float t30=-t8+t24;
float t31=-t12+t10;
float t32=-t8+t4;
float t33=t10+t22;
float t34=-t3+t2;
float t35=t7+t21;
float t36=t17+t27;
float t37=t12+t8;
float t38=-t9+t26;
float t39=-t2+t1;
float t40=-t3+t1;
float t41=t11+t6;
float t42=-t9+t20;
float t43=-t4+t2;
y[0LL*pitch]=t28;
y[1LL*pitch]=-t3;
y[2LL*pitch]=t29;
y[3LL*pitch]=t14;
y[4LL*pitch]=t19;
y[5LL*pitch]=-t15;
y[6LL*pitch]=t30;
y[7LL*pitch]=t21;
y[8LL*pitch]=t24;
y[9LL*pitch]=t31;
y[10LL*pitch]=t16;
y[11LL*pitch]=t22;
y[12LL*pitch]=t13;
y[13LL*pitch]=t32;
y[14LL*pitch]=t8;
y[15LL*pitch]=t27;
y[16LL*pitch]=t18;
y[17LL*pitch]=t20;
y[18LL*pitch]=t17;
y[19LL*pitch]=t33;
y[20LL*pitch]=t9;
y[21LL*pitch]=t2;
y[22LL*pitch]=t34;
y[23LL*pitch]=t35;
y[24LL*pitch]=t36;
y[25LL*pitch]=t10;
y[26LL*pitch]=t37;
y[27LL*pitch]=t38;
y[28LL*pitch]=t26;
y[29LL*pitch]=t39;
y[30LL*pitch]=t7;
y[31LL*pitch]=t40;
y[32LL*pitch]=t41;
y[33LL*pitch]=t42;
y[34LL*pitch]=-t23;
y[35LL*pitch]=t25;
y[36LL*pitch]=t11;
y[37LL*pitch]=t6;
y[38LL*pitch]=t43;

    }
}
int launch143_6(float*x,float*y,int m,int n,int d,int opt,int rows,int s0,int s1,cudaStream_t st){
    constexpr int L=1495*4;
#define LAUNCH(V,T) do {static int rc=cudaFuncSetAttribute(front143_6<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*L); if(rc)return rc; front143_6<V,T><<<m*n/V,T,V*L,st>>>(x,y,m,n,d,rows,s0,s1);} while(0)
    if(opt==0)LAUNCH(4,128);
    if(opt==1)LAUNCH(4,256);
    if(opt==2)LAUNCH(8,256);
    if(opt==3)LAUNCH(8,384);
    if(opt==4)LAUNCH(8,512);
    if(opt==5)LAUNCH(16,512);
#undef LAUNCH
    return cudaGetLastError();
}


template<int V,int T>
__global__ void front143_7(const float* __restrict__ X,float* __restrict__ Y,int m,int n,int depth,int rows,int s0,int s1){
    constexpr int A=6,B=10,C=4,D=4,R=39,S=115,BD=B*D;
    extern __shared__ float sm[];
    int tid=threadIdx.x,tx=tid%V,idx=blockIdx.x*V+tx,i=idx/n,u=idx%n;
    if(depth==2){u=tx%(V/4)+tx/(V/4)*(n/4)+(idx%n)/V*(V/4);idx=i*n+u;}
    int colstep=n>>depth;
    bool adjust=(i/(m>>depth))%2==1 && (u/colstep)%2==0;
    int pitch=m*n;
    for(int e=tid/V;e<BD;e+=T/V){
        int base=e/D*m+i;
        auto w=sm+e*V+tx;

int r0=base+0*B*m;auto x0=X+int64_t(r0/rows)*s0+(r0%rows)*s1+(e%D)*n+u;
float t1=x0[0*D*n];
float t2=x0[1*D*n];
float t3=x0[2*D*n];
float t4=x0[3*D*n];
int r1=base+1*B*m;auto x1=X+int64_t(r1/rows)*s0+(r1%rows)*s1+(e%D)*n+u;
float t5=x1[0*D*n];
float t6=x1[1*D*n];
float t7=x1[2*D*n];
float t8=x1[3*D*n];
int r2=base+2*B*m;auto x2=X+int64_t(r2/rows)*s0+(r2%rows)*s1+(e%D)*n+u;
float t9=x2[0*D*n];
float t10=x2[1*D*n];
float t11=x2[2*D*n];
float t12=x2[3*D*n];
int r3=base+3*B*m;auto x3=X+int64_t(r3/rows)*s0+(r3%rows)*s1+(e%D)*n+u;
float t13=x3[0*D*n];
float t14=x3[1*D*n];
float t15=x3[2*D*n];
float t16=x3[3*D*n];
int r4=base+4*B*m;auto x4=X+int64_t(r4/rows)*s0+(r4%rows)*s1+(e%D)*n+u;
float t17=x4[0*D*n];
float t18=x4[1*D*n];
float t19=x4[2*D*n];
float t20=x4[3*D*n];
int r5=base+5*B*m;auto x5=X+int64_t(r5/rows)*s0+(r5%rows)*s1+(e%D)*n+u;
float t21=x5[0*D*n];
float t22=x5[1*D*n];
float t23=x5[2*D*n];
float t24=x5[3*D*n];
if(depth==1){if(adjust){
t1+=x0[0*D*n+colstep];
t2+=x0[1*D*n+colstep];
t3+=x0[2*D*n+colstep];
t4+=x0[3*D*n+colstep];
t5+=x1[0*D*n+colstep];
t6+=x1[1*D*n+colstep];
t7+=x1[2*D*n+colstep];
t8+=x1[3*D*n+colstep];
t9+=x2[0*D*n+colstep];
t10+=x2[1*D*n+colstep];
t11+=x2[2*D*n+colstep];
t12+=x2[3*D*n+colstep];
t13+=x3[0*D*n+colstep];
t14+=x3[1*D*n+colstep];
t15+=x3[2*D*n+colstep];
t16+=x3[3*D*n+colstep];
t17+=x4[0*D*n+colstep];
t18+=x4[1*D*n+colstep];
t19+=x4[2*D*n+colstep];
t20+=x4[3*D*n+colstep];
t21+=x5[0*D*n+colstep];
t22+=x5[1*D*n+colstep];
t23+=x5[2*D*n+colstep];
t24+=x5[3*D*n+colstep];
}}else{
if(i>=m/2){
float z0=__shfl_xor_sync(__activemask(),t1,V/2,V);if(tx<V/2)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/2,V);if(tx<V/2)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/2,V);if(tx<V/2)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/2,V);if(tx<V/2)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/2,V);if(tx<V/2)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/2,V);if(tx<V/2)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/2,V);if(tx<V/2)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/2,V);if(tx<V/2)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/2,V);if(tx<V/2)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/2,V);if(tx<V/2)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/2,V);if(tx<V/2)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/2,V);if(tx<V/2)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/2,V);if(tx<V/2)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/2,V);if(tx<V/2)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/2,V);if(tx<V/2)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/2,V);if(tx<V/2)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/2,V);if(tx<V/2)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/2,V);if(tx<V/2)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/2,V);if(tx<V/2)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/2,V);if(tx<V/2)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/2,V);if(tx<V/2)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/2,V);if(tx<V/2)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/2,V);if(tx<V/2)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/2,V);if(tx<V/2)t24+=z23;
}if((i/(m/4))%2){
float z0=__shfl_xor_sync(__activemask(),t1,V/4,V);if(tx%(V/2)<V/4)t1+=z0;
float z1=__shfl_xor_sync(__activemask(),t2,V/4,V);if(tx%(V/2)<V/4)t2+=z1;
float z2=__shfl_xor_sync(__activemask(),t3,V/4,V);if(tx%(V/2)<V/4)t3+=z2;
float z3=__shfl_xor_sync(__activemask(),t4,V/4,V);if(tx%(V/2)<V/4)t4+=z3;
float z4=__shfl_xor_sync(__activemask(),t5,V/4,V);if(tx%(V/2)<V/4)t5+=z4;
float z5=__shfl_xor_sync(__activemask(),t6,V/4,V);if(tx%(V/2)<V/4)t6+=z5;
float z6=__shfl_xor_sync(__activemask(),t7,V/4,V);if(tx%(V/2)<V/4)t7+=z6;
float z7=__shfl_xor_sync(__activemask(),t8,V/4,V);if(tx%(V/2)<V/4)t8+=z7;
float z8=__shfl_xor_sync(__activemask(),t9,V/4,V);if(tx%(V/2)<V/4)t9+=z8;
float z9=__shfl_xor_sync(__activemask(),t10,V/4,V);if(tx%(V/2)<V/4)t10+=z9;
float z10=__shfl_xor_sync(__activemask(),t11,V/4,V);if(tx%(V/2)<V/4)t11+=z10;
float z11=__shfl_xor_sync(__activemask(),t12,V/4,V);if(tx%(V/2)<V/4)t12+=z11;
float z12=__shfl_xor_sync(__activemask(),t13,V/4,V);if(tx%(V/2)<V/4)t13+=z12;
float z13=__shfl_xor_sync(__activemask(),t14,V/4,V);if(tx%(V/2)<V/4)t14+=z13;
float z14=__shfl_xor_sync(__activemask(),t15,V/4,V);if(tx%(V/2)<V/4)t15+=z14;
float z15=__shfl_xor_sync(__activemask(),t16,V/4,V);if(tx%(V/2)<V/4)t16+=z15;
float z16=__shfl_xor_sync(__activemask(),t17,V/4,V);if(tx%(V/2)<V/4)t17+=z16;
float z17=__shfl_xor_sync(__activemask(),t18,V/4,V);if(tx%(V/2)<V/4)t18+=z17;
float z18=__shfl_xor_sync(__activemask(),t19,V/4,V);if(tx%(V/2)<V/4)t19+=z18;
float z19=__shfl_xor_sync(__activemask(),t20,V/4,V);if(tx%(V/2)<V/4)t20+=z19;
float z20=__shfl_xor_sync(__activemask(),t21,V/4,V);if(tx%(V/2)<V/4)t21+=z20;
float z21=__shfl_xor_sync(__activemask(),t22,V/4,V);if(tx%(V/2)<V/4)t22+=z21;
float z22=__shfl_xor_sync(__activemask(),t23,V/4,V);if(tx%(V/2)<V/4)t23+=z22;
float z23=__shfl_xor_sync(__activemask(),t24,V/4,V);if(tx%(V/2)<V/4)t24+=z23;
}}
float t25=t2+t8;
float t26=t9+-t11;
float t27=t14+-t15;
float t28=t13+-t15;
float t29=t10+t15;
float t30=t1+-t26;
float t31=t10+-t16;
float t32=t3+-t25;
float t33=t7+t25;
float t34=t5+t28;
float t35=t22+-t27;
float t36=t10+-t11;
float t37=t23+t36;
float t38=t24+-t36;
float t39=t30+t36;
float t40=t11+t12;
float t41=t31+-t40;
float t42=t38+-t40;
float t43=t21+-t26;
float t44=t23+-t43;
float t45=t17+-t44;
float t46=t4+t8;
float t47=t32+t46;
float t48=t20+t47;
float t49=t19+t48;
float t50=t6+-t8;
float t51=t7+-t50;
float t52=t18+-t51;
float t53=t34+-t50;
float t54=t18+-t53;
float t55=t19+-t45;
float t56=t52+-t55;
float t57=t3+-t30;
float t58=t48+-t57;
float t59=t35+-t43;
float t60=t17+-t59;
float t61=t24+t60;
float t62=t13+-t35;
float t63=t16+t62;
float t64=t5+t63;
w[0*(BD+1)*V]=t41;
w[1*(BD+1)*V]=t33;
w[2*(BD+1)*V]=-t28;
w[3*(BD+1)*V]=t39;
w[4*(BD+1)*V]=t47;
w[5*(BD+1)*V]=t61;
w[6*(BD+1)*V]=t16;
w[7*(BD+1)*V]=t35;
w[8*(BD+1)*V]=t31;
w[9*(BD+1)*V]=-t44;
w[10*(BD+1)*V]=-t54;
w[11*(BD+1)*V]=-t48;
w[12*(BD+1)*V]=t10;
w[13*(BD+1)*V]=-t5;
w[14*(BD+1)*V]=t64;
w[15*(BD+1)*V]=t30;
w[16*(BD+1)*V]=-t51;
w[17*(BD+1)*V]=-t52;
w[18*(BD+1)*V]=-t24;
w[19*(BD+1)*V]=t20;
w[20*(BD+1)*V]=t49;
w[21*(BD+1)*V]=t32;
w[22*(BD+1)*V]=-t25;
w[23*(BD+1)*V]=-t27;
w[24*(BD+1)*V]=t26;
w[25*(BD+1)*V]=t56;
w[26*(BD+1)*V]=-t22;
w[27*(BD+1)*V]=-t17;
w[28*(BD+1)*V]=-t45;
w[29*(BD+1)*V]=-t58;
w[30*(BD+1)*V]=-t29;
w[31*(BD+1)*V]=-t2;
w[32*(BD+1)*V]=-t38;
w[33*(BD+1)*V]=t18;
w[34*(BD+1)*V]=-t34;
w[35*(BD+1)*V]=t1;
w[36*(BD+1)*V]=t37;
w[37*(BD+1)*V]=-t42;
w[38*(BD+1)*V]=t8;
}
    __syncthreads();
    for(int e=tid/V;e<R;e+=T/V){
        auto w=sm+e*(BD+1)*V+tx;
        auto y=Y+int64_t(e)*S*pitch+idx;

float t1=w[0*V];
float t2=w[1*V];
float t3=w[2*V];
float t4=w[3*V];
float t5=w[4*V];
float t6=w[5*V];
float t7=w[6*V];
float t8=w[7*V];
float t9=w[8*V];
float t10=w[9*V];
float t11=w[10*V];
float t12=w[11*V];
float t13=w[12*V];
float t14=w[13*V];
float t15=w[14*V];
float t16=w[15*V];
float t17=w[16*V];
float t18=w[17*V];
float t19=w[18*V];
float t20=w[19*V];
float t21=w[20*V];
float t22=w[21*V];
float t23=w[22*V];
float t24=w[23*V];
float t25=w[24*V];
float t26=w[25*V];
float t27=w[26*V];
float t28=w[27*V];
float t29=w[28*V];
float t30=w[29*V];
float t31=w[30*V];
float t32=w[31*V];
float t33=w[32*V];
float t34=w[33*V];
float t35=w[34*V];
float t36=w[35*V];
float t37=w[36*V];
float t38=w[37*V];
float t39=w[38*V];
float t40=w[39*V];
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
y[0LL*pitch]=t129;
y[1LL*pitch]=t68;
y[2LL*pitch]=t130;
y[3LL*pitch]=t41;
y[4LL*pitch]=-t101;
y[5LL*pitch]=t102;
y[6LL*pitch]=t132;
y[7LL*pitch]=-t69;
y[8LL*pitch]=t104;
y[9LL*pitch]=-t5;
y[10LL*pitch]=t105;
y[11LL*pitch]=t133;
y[12LL*pitch]=-t42;
y[13LL*pitch]=t13;
y[14LL*pitch]=t116;
y[15LL*pitch]=t134;
y[16LL*pitch]=-t108;
y[17LL*pitch]=-t43;
y[18LL*pitch]=t70;
y[19LL*pitch]=t44;
y[20LL*pitch]=-t109;
y[21LL*pitch]=-t45;
y[22LL*pitch]=t71;
y[23LL*pitch]=-t46;
y[24LL*pitch]=t135;
y[25LL*pitch]=t138;
y[26LL*pitch]=t47;
y[27LL*pitch]=t139;
y[28LL*pitch]=t140;
y[29LL*pitch]=t141;
y[30LL*pitch]=t72;
y[31LL*pitch]=t73;
y[32LL*pitch]=t91;
y[33LL*pitch]=-t128;
y[34LL*pitch]=t142;
y[35LL*pitch]=t92;
y[36LL*pitch]=t19;
y[37LL*pitch]=t143;
y[38LL*pitch]=-t48;
y[39LL*pitch]=t144;
y[40LL*pitch]=-t126;
y[41LL*pitch]=-t49;
y[42LL*pitch]=t74;
y[43LL*pitch]=t145;
y[44LL*pitch]=t146;
y[45LL*pitch]=-t32;
y[46LL*pitch]=t16;
y[47LL*pitch]=-t50;
y[48LL*pitch]=t147;
y[49LL*pitch]=-t110;
y[50LL*pitch]=-t75;
y[51LL*pitch]=t148;
y[52LL*pitch]=t149;
y[53LL*pitch]=t150;
y[54LL*pitch]=t76;
y[55LL*pitch]=t151;
y[56LL*pitch]=t93;
y[57LL*pitch]=t153;
y[58LL*pitch]=t154;
y[59LL*pitch]=-t51;
y[60LL*pitch]=t156;
y[61LL*pitch]=t158;
y[62LL*pitch]=t6;
y[63LL*pitch]=-t117;
y[64LL*pitch]=-t10;
y[65LL*pitch]=t111;
y[66LL*pitch]=-t94;
y[67LL*pitch]=t78;
y[68LL*pitch]=t159;
y[69LL*pitch]=-t95;
y[70LL*pitch]=-t3;
y[71LL*pitch]=t96;
y[72LL*pitch]=-t114;
y[73LL*pitch]=t160;
y[74LL*pitch]=t52;
y[75LL*pitch]=-t53;
y[76LL*pitch]=-t79;
y[77LL*pitch]=-t80;
y[78LL*pitch]=-t97;
y[79LL*pitch]=t81;
y[80LL*pitch]=t28;
y[81LL*pitch]=-t120;
y[82LL*pitch]=t98;
y[83LL*pitch]=t82;
y[84LL*pitch]=t123;
y[85LL*pitch]=-t20;
y[86LL*pitch]=-t54;
y[87LL*pitch]=t55;
y[88LL*pitch]=t21;
y[89LL*pitch]=t40;
y[90LL*pitch]=t56;
y[91LL*pitch]=t57;
y[92LL*pitch]=t161;
y[93LL*pitch]=t83;
y[94LL*pitch]=t58;
y[95LL*pitch]=t9;
y[96LL*pitch]=t39;
y[97LL*pitch]=t162;
y[98LL*pitch]=t26;
y[99LL*pitch]=t84;
y[100LL*pitch]=t163;
y[101LL*pitch]=t59;
y[102LL*pitch]=t2;
y[103LL*pitch]=-t115;
y[104LL*pitch]=t60;
y[105LL*pitch]=t85;
y[106LL*pitch]=t164;
y[107LL*pitch]=t165;
y[108LL*pitch]=t35;
y[109LL*pitch]=-t61;
y[110LL*pitch]=t62;
y[111LL*pitch]=t166;
y[112LL*pitch]=-t127;
y[113LL*pitch]=t63;
y[114LL*pitch]=t87;

    }
}
int launch143_7(float*x,float*y,int m,int n,int d,int opt,int rows,int s0,int s1,cudaStream_t st){
    constexpr int L=1599*4;
#define LAUNCH(V,T) do {static int rc=cudaFuncSetAttribute(front143_7<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*L); if(rc)return rc; front143_7<V,T><<<m*n/V,T,V*L,st>>>(x,y,m,n,d,rows,s0,s1);} while(0)
    if(opt==0)LAUNCH(4,128);
    if(opt==1)LAUNCH(4,256);
    if(opt==2)LAUNCH(8,256);
    if(opt==3)LAUNCH(8,384);
    if(opt==4)LAUNCH(8,512);
    if(opt==5)LAUNCH(16,512);
#undef LAUNCH
    return cudaGetLastError();
}

extern "C" int run143(float*x,float*y,int m,int n,int d,int idx,int opt,int rows,int s0,int s1,cudaStream_t st){if(m*n%16)return -1;switch(idx){
case 0:return launch143_0(x,y,m,n,d,opt,rows,s0,s1,st);
case 1:return launch143_1(x,y,m,n,d,opt,rows,s0,s1,st);
case 2:return launch143_2(x,y,m,n,d,opt,rows,s0,s1,st);
case 3:return launch143_3(x,y,m,n,d,opt,rows,s0,s1,st);
case 4:return launch143_4(x,y,m,n,d,opt,rows,s0,s1,st);
case 5:return launch143_5(x,y,m,n,d,opt,rows,s0,s1,st);
case 6:return launch143_6(x,y,m,n,d,opt,rows,s0,s1,st);
case 7:return launch143_7(x,y,m,n,d,opt,rows,s0,s1,st);
default:return -1;}}""",
    'libgf153.so': r"""#include <type_traits>

#include <cuda_runtime.h>
#include <stdint.h>
template<int K,int N,int L,int Trans>
__global__ void stripe153(const float *__restrict__ x,const float *__restrict__ w,const float *__restrict__ b,float *__restrict__ y,int m){
    int tid=threadIdx.x,g=blockIdx.y,base=blockIdx.x*L;
    constexpr int Rows=L,R=1,S=2*K+1,T=2*N+1;
    x+=int64_t(g)*4*m*K+base*2*K;
    y+=int64_t(g)*4*m*N+base*2*N;
    w+=g*7*K*N;
    b+=g*2*N;
    constexpr int DS=(S>T?S:T)*2*L;
    __shared__ __align__(16) float sm[DS+7*K*N];
    float *coeff=sm+DS;

    static_assert(K*N%4==0);
    for(int i=tid;i<7*K*N/4;i+=L){
        unsigned addr=unsigned(__cvta_generic_to_shared(coeff+4*i));
        asm volatile("cp.async.ca.shared.global [%0],[%1],16;"::"r"(addr),"l"(w+4*i):"memory");
    }
    asm volatile("cp.async.commit_group;");
    constexpr int U0=N%4==0?1:N%2==0?2:4;

    constexpr int V=(K%2==0)?4:2;
    for(int j=tid;j<L*2*K/V;j+=L){
        int idx=V*j;
        int r=idx/(2*K),k=idx%(2*K);
        if(base+r<m){
            using Vec=typename std::conditional<V==4,float4,float2>::type;
            Vec aa=*(const Vec*)(x+idx),bb=*(const Vec*)(x+idx+2*m*K);
            #pragma unroll
            for(int i=0;i<V;i++){
                sm[r*S+k+i]=((float*)&aa)[i];
                sm[r*S+k+i+S*L]=((float*)&bb)[i];
            }
        }
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    auto f=coeff;
    auto a=sm+tid*S;
    
    float P[R][N],Q[R][N],Z[R][N],H[R][N],D[R][K],E[R][K];
    if(base+tid<m){
    #pragma unroll
    for(int i=0;i<R;i++)for(int j=0;j<N;j++){
        P[i][j]=b[j];Q[i][j]=b[N+j];
    }

    #pragma unroll
    for(int kk=0;kk<K;kk+=U0){
        float z0[U0*N];
        #pragma unroll
        for(int q=0;q<(U0*N)/4;q++){
            float4 v=reinterpret_cast<const float4*>(f+(0*K+kk)*N)[q];
            z0[4*q]=v.x;z0[4*q+1]=v.y;z0[4*q+2]=v.z;z0[4*q+3]=v.w;
        }
        float z4[U0*N];
        #pragma unroll
        for(int q=0;q<(U0*N)/4;q++){
            float4 v=reinterpret_cast<const float4*>(f+(4*K+kk)*N)[q];
            z4[4*q]=v.x;z4[4*q+1]=v.y;z4[4*q+2]=v.z;z4[4*q+3]=v.w;
        }
        #pragma unroll
        for(int k=kk;k<kk+U0;k++){
        #pragma unroll
        for(int i=0;i<R;i++){
            float u=a[i*L*S+k],v=a[i*L*S+k+S*Rows];
            D[i][k]=v-u;
            #pragma unroll
            for(int j=0;j<N;j++){
                P[i][j]=__fmaf_rn(u,z0[(k-kk)*N+j],P[i][j]);
                Q[i][j]=__fmaf_rn(v,z4[(k-kk)*N+j],Q[i][j]);
            }
        }
        }
    }
    #pragma unroll
    for(int i=0;i<R;i++)for(int j=0;j<N;j++)Z[i][j]=P[i][j]+Q[i][j];
    #pragma unroll
    for(int kk=0;kk<K;kk+=U0){
        float z1[U0*N];
        #pragma unroll
        for(int q=0;q<(U0*N)/4;q++){
            float4 v=reinterpret_cast<const float4*>(f+(1*K+kk)*N)[q];
            z1[4*q]=v.x;z1[4*q+1]=v.y;z1[4*q+2]=v.z;z1[4*q+3]=v.w;
        }
        float z3[U0*N];
        #pragma unroll
        for(int q=0;q<(U0*N)/4;q++){
            float4 v=reinterpret_cast<const float4*>(f+(3*K+kk)*N)[q];
            z3[4*q]=v.x;z3[4*q+1]=v.y;z3[4*q+2]=v.z;z3[4*q+3]=v.w;
        }
        float z5[U0*N];
        #pragma unroll
        for(int q=0;q<(U0*N)/4;q++){
            float4 v=reinterpret_cast<const float4*>(f+(5*K+kk)*N)[q];
            z5[4*q]=v.x;z5[4*q+1]=v.y;z5[4*q+2]=v.z;z5[4*q+3]=v.w;
        }
        #pragma unroll
        for(int k=kk;k<kk+U0;k++){
        #pragma unroll
        for(int i=0;i<R;i++){
            float u=a[i*L*S+k+K],v=a[i*L*S+k+S*Rows+K],c=D[i][k];
            D[i][k]=u-c;E[i][k]=v-c;
            #pragma unroll
            for(int j=0;j<N;j++){
                P[i][j]=__fmaf_rn(u,z1[(k-kk)*N+j],P[i][j]);
                Q[i][j]=__fmaf_rn(v,z3[(k-kk)*N+j],Q[i][j]);
                Z[i][j]=__fmaf_rn(c,z5[(k-kk)*N+j],Z[i][j]);
            }
        }
        }
    }
    #pragma unroll
    for(int i=0;i<R;i++)for(int j=0;j<N;j++)H[i][j]=Z[i][j];
    #pragma unroll
    for(int kk=0;kk<K;kk+=U0){
        float z2[U0*N];
        #pragma unroll
        for(int q=0;q<(U0*N)/4;q++){
            float4 v=reinterpret_cast<const float4*>(f+(2*K+kk)*N)[q];
            z2[4*q]=v.x;z2[4*q+1]=v.y;z2[4*q+2]=v.z;z2[4*q+3]=v.w;
        }
        float z6[U0*N];
        #pragma unroll
        for(int q=0;q<(U0*N)/4;q++){
            float4 v=reinterpret_cast<const float4*>(f+(6*K+kk)*N)[q];
            z6[4*q]=v.x;z6[4*q+1]=v.y;z6[4*q+2]=v.z;z6[4*q+3]=v.w;
        }
        #pragma unroll
        for(int k=kk;k<kk+U0;k++){
        #pragma unroll
        for(int i=0;i<R;i++)for(int j=0;j<N;j++){
            Z[i][j]=__fmaf_rn(D[i][k],z2[(k-kk)*N+j],Z[i][j]);
            H[i][j]=__fmaf_rn(E[i][k],z6[(k-kk)*N+j],H[i][j]);
        }
        }
    }

    }
    if constexpr(Trans){
        __syncthreads();
        if(base+tid<m){
            #pragma unroll
            for(int i=0;i<N;i++){
                sm[T*tid+i]=P[0][i];sm[T*tid+N+i]=Z[0][i];
                sm[T*tid+i+T*L]=Q[0][i];sm[T*tid+N+i+T*L]=H[0][i];
            }
        }
        __syncthreads();
        constexpr int U=(N%2==0)?4:2;
        for(int j=tid;j<L*2*N/U;j+=L){
            int idx=U*j;
            int r=idx/(2*N),k=idx%(2*N);
            if(base+r<m){
                using Vec=typename std::conditional<U==4,float4,float2>::type;
                Vec aa,bb;
                #pragma unroll
                for(int i=0;i<U;i++){
                    ((float*)&aa)[i]=sm[r*T+k+i];
                    ((float*)&bb)[i]=sm[r*T+k+i+T*L];
                }
                *(Vec*)(y+idx)=aa;*(Vec*)(y+idx+2*m*N)=bb;
            }
        }
    }else{
        if(base+tid>=m)return;
        auto out=y+tid*2*N;
        constexpr int U=N%4==0?4:(N%2==0?2:1);
        using Vec=typename std::conditional<U==4,float4,typename std::conditional<U==2,float2,float>::type>::type;
        #pragma unroll
        for(int i=0;i<N;i+=U){
            *(Vec*)(out+i)=*(Vec*)(P[0]+i);*(Vec*)(out+N+i)=*(Vec*)(Z[0]+i);
            *(Vec*)(out+2*m*N+i)=*(Vec*)(Q[0]+i);*(Vec*)(out+2*m*N+N+i)=*(Vec*)(H[0]+i);
        }
    }
}
extern "C" int run153(float*x,float*w,float*b,float*y,int m,int g,int k,int n,int opt,cudaStream_t st){
if(k==24 && n==6 && opt==0){stripe153<24,6,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==24 && n==6 && opt==1){stripe153<24,6,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==24 && n==6 && opt==2){stripe153<24,6,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==24 && n==6 && opt==3){stripe153<24,6,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==24 && n==6 && opt==4){stripe153<24,6,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==24 && n==6 && opt==5){stripe153<24,6,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==28 && n==7 && opt==0){stripe153<28,7,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==28 && n==7 && opt==1){stripe153<28,7,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==28 && n==7 && opt==2){stripe153<28,7,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==28 && n==7 && opt==3){stripe153<28,7,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==11 && opt==0){stripe153<16,11,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==11 && opt==1){stripe153<16,11,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==11 && opt==2){stripe153<16,11,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==11 && opt==3){stripe153<16,11,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==11 && opt==4){stripe153<16,11,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==11 && opt==5){stripe153<16,11,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==11 && opt==6){stripe153<16,11,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==11 && opt==7){stripe153<16,11,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==10 && opt==0){stripe153<16,10,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==10 && opt==1){stripe153<16,10,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==10 && opt==2){stripe153<16,10,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==10 && opt==3){stripe153<16,10,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==10 && opt==4){stripe153<16,10,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==10 && opt==5){stripe153<16,10,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==10 && opt==6){stripe153<16,10,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==16 && n==10 && opt==7){stripe153<16,10,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==16 && opt==0){stripe153<10,16,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==16 && opt==1){stripe153<10,16,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==16 && opt==2){stripe153<10,16,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==16 && opt==3){stripe153<10,16,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==16 && opt==4){stripe153<10,16,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==16 && opt==5){stripe153<10,16,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==16 && opt==6){stripe153<10,16,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==16 && opt==7){stripe153<10,16,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==11 && n==16 && opt==0){stripe153<11,16,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==11 && n==16 && opt==1){stripe153<11,16,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==11 && n==16 && opt==2){stripe153<11,16,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==11 && n==16 && opt==3){stripe153<11,16,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==11 && n==16 && opt==4){stripe153<11,16,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==11 && n==16 && opt==5){stripe153<11,16,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==11 && n==16 && opt==6){stripe153<11,16,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==11 && n==16 && opt==7){stripe153<11,16,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==33 && n==8 && opt==0){stripe153<33,8,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==33 && n==8 && opt==1){stripe153<33,8,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==33 && n==8 && opt==2){stripe153<33,8,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==33 && n==8 && opt==3){stripe153<33,8,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==18 && n==6 && opt==0){stripe153<18,6,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==18 && n==6 && opt==1){stripe153<18,6,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==18 && n==6 && opt==2){stripe153<18,6,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==18 && n==6 && opt==3){stripe153<18,6,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==18 && n==6 && opt==4){stripe153<18,6,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==18 && n==6 && opt==5){stripe153<18,6,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==18 && n==6 && opt==6){stripe153<18,6,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==18 && n==6 && opt==7){stripe153<18,6,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==6 && n==18 && opt==0){stripe153<6,18,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==6 && n==18 && opt==1){stripe153<6,18,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==6 && n==18 && opt==2){stripe153<6,18,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==6 && n==18 && opt==3){stripe153<6,18,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==6 && n==18 && opt==4){stripe153<6,18,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==6 && n==18 && opt==5){stripe153<6,18,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==6 && n==18 && opt==6){stripe153<6,18,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==6 && n==18 && opt==7){stripe153<6,18,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==12 && n==6 && opt==0){stripe153<12,6,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==12 && n==6 && opt==1){stripe153<12,6,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==12 && n==6 && opt==2){stripe153<12,6,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==12 && n==6 && opt==3){stripe153<12,6,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==12 && n==6 && opt==4){stripe153<12,6,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==12 && n==6 && opt==5){stripe153<12,6,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==12 && n==6 && opt==6){stripe153<12,6,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==12 && n==6 && opt==7){stripe153<12,6,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==20 && opt==0){stripe153<10,20,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==20 && opt==1){stripe153<10,20,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==20 && opt==2){stripe153<10,20,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==20 && opt==3){stripe153<10,20,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==20 && opt==4){stripe153<10,20,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==20 && opt==5){stripe153<10,20,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==20 && opt==6){stripe153<10,20,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==10 && n==20 && opt==7){stripe153<10,20,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==8 && n==25 && opt==0){stripe153<8,25,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==8 && n==25 && opt==1){stripe153<8,25,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==8 && n==25 && opt==2){stripe153<8,25,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==8 && n==25 && opt==3){stripe153<8,25,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==8 && n==25 && opt==4){stripe153<8,25,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==8 && n==25 && opt==5){stripe153<8,25,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==25 && n==8 && opt==0){stripe153<25,8,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==25 && n==8 && opt==1){stripe153<25,8,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==25 && n==8 && opt==2){stripe153<25,8,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==25 && n==8 && opt==3){stripe153<25,8,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==25 && n==8 && opt==4){stripe153<25,8,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==25 && n==8 && opt==5){stripe153<25,8,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==20 && n==5 && opt==0){stripe153<20,5,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==20 && n==5 && opt==1){stripe153<20,5,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==20 && n==5 && opt==2){stripe153<20,5,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==20 && n==5 && opt==3){stripe153<20,5,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==20 && n==5 && opt==4){stripe153<20,5,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==20 && n==5 && opt==5){stripe153<20,5,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==20 && n==5 && opt==6){stripe153<20,5,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==20 && n==5 && opt==7){stripe153<20,5,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==14 && n==8 && opt==0){stripe153<14,8,32,0><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==14 && n==8 && opt==1){stripe153<14,8,32,1><<<dim3((m+31)/32,g),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==14 && n==8 && opt==2){stripe153<14,8,64,0><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==14 && n==8 && opt==3){stripe153<14,8,64,1><<<dim3((m+63)/64,g),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==14 && n==8 && opt==4){stripe153<14,8,96,0><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==14 && n==8 && opt==5){stripe153<14,8,96,1><<<dim3((m+95)/96,g),96,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==14 && n==8 && opt==6){stripe153<14,8,128,0><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(k==14 && n==8 && opt==7){stripe153<14,8,128,1><<<dim3((m+127)/128,g),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
return -1;}
""",
    'libgf159.so': r"""#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ void make7(const float *x,float *y){
    float t=x[2]-x[0];
    y[0]=x[0];y[1]=x[1];y[2]=x[1]-t;y[3]=x[3];y[4]=x[2];y[5]=t;y[6]=x[3]-t;
}

template<int K,int N,int T,int Cache,int Pad>
__global__ void dual159(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ B,float* __restrict__ Y,int M,int r){
    constexpr int lanes=T*7,ld=(K|1),L=(N|1),S=4*T*L;
    int tid=threadIdx.x,base=blockIdx.x*T,g=blockIdx.y;
    X+=int64_t(g)*M*16*K;
    W+=g*49*K*N;
    B+=g*14*N;
    Y+=int64_t(g)*M*16*N;
    extern __shared__ __align__(16) float buf[];
    auto coeff=buf+28*ld*T;
    
    constexpr int V=K*N%4==0?4:2;
    for(int j=tid;j<49*K*N/V;j+=lanes){
        auto a=unsigned(__cvta_generic_to_shared(coeff+V*j));
        if constexpr(V==4)asm volatile("cp.async.ca.shared.global [%0],[%1],16;"::"r"(a),"l"(W+4*j):"memory");
        else asm volatile("cp.async.ca.shared.global [%0],[%1],8;"::"r"(a),"l"(W+2*j):"memory");
    }
    asm volatile("cp.async.commit_group;");

    #pragma unroll
    for(int t=tid;t<T*K;t+=lanes){
        int h=t/K,k=t%K,i=base+h;
        int x=i*4*K+k;
        #pragma unroll
        for(int j=0;j<4;j++){
            float z[4],b[7];
            #pragma unroll
            for(int l=0;l<4;l++)z[l]=X[x+(j/2+2*(l/2))*4*r*K+(j%2+2*(l%2))*K];
            make7(z,b);
            #pragma unroll
            for(int l=0;l<7;l++)buf[((l*4+j)*T+h)*ld+k]=b[l];
        }
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    int row=tid%T,outer=tid/T;
    auto w=(Cache?coeff:W)+outer*7*K*N;
    auto a=buf+outer*4*T*ld+row*ld;
    float P[N],Q[N],Z[N],H[N],D[K],E[K];
    #pragma unroll
    for(int j=0;j<N;j++){
        P[j]=B[outer*2*N+j];Q[j]=B[outer*2*N+j+N];
    }
    #pragma unroll
    for(int k=0;k<K;k++){
        float z2[N];
        if constexpr(N%4==0 && Cache==4){
            #pragma unroll
            for(int q=0;q<N/4;q++){
                float4 v=reinterpret_cast<const float4*>(w+(2*K+k)*N)[q];
                z2[q*4]=v.x;z2[q*4+1]=v.y;z2[q*4+2]=v.z;z2[q*4+3]=v.w;
            }
        }else{
            #pragma unroll
            for(int q=0;q<N/2;q++){
                float2 v=reinterpret_cast<const float2*>(w+(2*K+k)*N)[q];
                z2[q*2]=v.x;z2[q*2+1]=v.y;
            }
        }
        float z6[N];
        if constexpr(N%4==0 && Cache==4){
            #pragma unroll
            for(int q=0;q<N/4;q++){
                float4 v=reinterpret_cast<const float4*>(w+(6*K+k)*N)[q];
                z6[q*4]=v.x;z6[q*4+1]=v.y;z6[q*4+2]=v.z;z6[q*4+3]=v.w;
            }
        }else{
            #pragma unroll
            for(int q=0;q<N/2;q++){
                float2 v=reinterpret_cast<const float2*>(w+(6*K+k)*N)[q];
                z6[q*2]=v.x;z6[q*2+1]=v.y;
            }
        }
        float z1[N];
        if constexpr(N%4==0 && Cache==4){
            #pragma unroll
            for(int q=0;q<N/4;q++){
                float4 v=reinterpret_cast<const float4*>(w+(1*K+k)*N)[q];
                z1[q*4]=v.x;z1[q*4+1]=v.y;z1[q*4+2]=v.z;z1[q*4+3]=v.w;
            }
        }else{
            #pragma unroll
            for(int q=0;q<N/2;q++){
                float2 v=reinterpret_cast<const float2*>(w+(1*K+k)*N)[q];
                z1[q*2]=v.x;z1[q*2+1]=v.y;
            }
        }
        float z3[N];
        if constexpr(N%4==0 && Cache==4){
            #pragma unroll
            for(int q=0;q<N/4;q++){
                float4 v=reinterpret_cast<const float4*>(w+(3*K+k)*N)[q];
                z3[q*4]=v.x;z3[q*4+1]=v.y;z3[q*4+2]=v.z;z3[q*4+3]=v.w;
            }
        }else{
            #pragma unroll
            for(int q=0;q<N/2;q++){
                float2 v=reinterpret_cast<const float2*>(w+(3*K+k)*N)[q];
                z3[q*2]=v.x;z3[q*2+1]=v.y;
            }
        }
        float z5[N];
        if constexpr(N%4==0 && Cache==4){
            #pragma unroll
            for(int q=0;q<N/4;q++){
                float4 v=reinterpret_cast<const float4*>(w+(5*K+k)*N)[q];
                z5[q*4]=v.x;z5[q*4+1]=v.y;z5[q*4+2]=v.z;z5[q*4+3]=v.w;
            }
        }else{
            #pragma unroll
            for(int q=0;q<N/2;q++){
                float2 v=reinterpret_cast<const float2*>(w+(5*K+k)*N)[q];
                z5[q*2]=v.x;z5[q*2+1]=v.y;
            }
        }
        float z0[N];
        if constexpr(N%4==0 && Cache==4){
            #pragma unroll
            for(int q=0;q<N/4;q++){
                float4 v=reinterpret_cast<const float4*>(w+(0*K+k)*N)[q];
                z0[q*4]=v.x;z0[q*4+1]=v.y;z0[q*4+2]=v.z;z0[q*4+3]=v.w;
            }
        }else{
            #pragma unroll
            for(int q=0;q<N/2;q++){
                float2 v=reinterpret_cast<const float2*>(w+(0*K+k)*N)[q];
                z0[q*2]=v.x;z0[q*2+1]=v.y;
            }
        }
        float z4[N];
        if constexpr(N%4==0 && Cache==4){
            #pragma unroll
            for(int q=0;q<N/4;q++){
                float4 v=reinterpret_cast<const float4*>(w+(4*K+k)*N)[q];
                z4[q*4]=v.x;z4[q*4+1]=v.y;z4[q*4+2]=v.z;z4[q*4+3]=v.w;
            }
        }else{
            #pragma unroll
            for(int q=0;q<N/2;q++){
                float2 v=reinterpret_cast<const float2*>(w+(4*K+k)*N)[q];
                z4[q*2]=v.x;z4[q*2+1]=v.y;
            }
        }
        float u=a[k],v=a[2*T*ld+k];
        D[k]=v-u;
        #pragma unroll
        for(int j=0;j<N;j++){
            P[j]=__fmaf_rn(u,z0[j],P[j]);
            Q[j]=__fmaf_rn(v,z4[j],Q[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<N;j++)Z[j]=P[j]+Q[j];
    #pragma unroll
    for(int k=0;k<K;k++){
        float u=a[T*ld+k],v=a[3*T*ld+k],c=D[k];
        D[k]=u-c;E[k]=v-c;
        #pragma unroll
        for(int j=0;j<N;j++){
            P[j]=__fmaf_rn(u,w[(K+k)*N+j],P[j]);
            Q[j]=__fmaf_rn(v,w[(3*K+k)*N+j],Q[j]);
            Z[j]=__fmaf_rn(c,w[(5*K+k)*N+j],Z[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<N;j++)H[j]=Z[j];
    #pragma unroll
    for(int k=0;k<K;k++){
        #pragma unroll
        for(int j=0;j<N;j++){
            Z[j]=__fmaf_rn(D[k],w[(2*K+k)*N+j],Z[j]);
            H[j]=__fmaf_rn(E[k],w[(6*K+k)*N+j],H[j]);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<N;j++){
        auto p=buf+outer*S+row*L+j;
        p[0]=P[j];p[T*L]=Z[j];p[2*T*L]=Q[j];p[3*T*L]=H[j];
    }
    __syncthreads();
    
    #pragma unroll
    for(int id=tid;id<4*T*N;id+=lanes){
        int l,off,n;
        if constexpr(Pad==0){l=id/(T*N);off=id/N%T;n=id%N;}
        if constexpr(Pad==1){l=id/(2*T*N)*2+id/N%2;off=id/(2*N)%T;n=id%N;}
        if constexpr(Pad==2){l=id/(T*N);off=id%T;n=id/T%N;}
        int i=(l*T+off)*L+n;
        off+=base;
        float z=buf[i]+buf[4*S+i]+buf[5*S+i];
        int y=(off+(l/2)*r)*4*N+(l%2)*N+n;
        Y[y]=buf[i]+buf[S+i];
        Y[y+2*N]=buf[2*S+i]+z;
        Y[y+8*r*N]=buf[3*S+i]+buf[4*S+i];
        Y[y+8*r*N+2*N]=z+buf[6*S+i];
    }
}
template<int K,int N,int T,int Cache,int Pad>
int launch(float*x,float*w,float*b,float*y,int m,int r,int g,cudaStream_t st){
    constexpr int P=28*T*(K|1)+(Cache?49*K*N:0),S=(P>28*T*(N|1)?P:28*T*(N|1))*4;
    if(m!=r||m%T)return -1;
    static int rc=cudaFuncSetAttribute(dual159<K,N,T,Cache,Pad>,cudaFuncAttributeMaxDynamicSharedMemorySize,S);
    if(rc)return rc;
    dual159<K,N,T,Cache,Pad><<<dim3(m/T,g),T*7,S,st>>>(x,w,b,y,m,r);
    return cudaGetLastError();
}
extern "C" int twin(float*x,float*w,float*b,float*y,int m,int r,int g,int k,int n,int opt,cudaStream_t st){
if(k==7 && n==14 && opt==0)return launch<7,14,16,2,0>(x,w,b,y,m,r,g,st);
if(k==7 && n==14 && opt==2)return launch<7,14,16,2,1>(x,w,b,y,m,r,g,st);
if(k==7 && n==14 && opt==4)return launch<7,14,32,2,0>(x,w,b,y,m,r,g,st);
if(k==7 && n==14 && opt==6)return launch<7,14,32,2,1>(x,w,b,y,m,r,g,st);
if(k==14 && n==14 && opt==0)return launch<14,14,16,2,0>(x,w,b,y,m,r,g,st);
if(k==14 && n==14 && opt==2)return launch<14,14,16,2,1>(x,w,b,y,m,r,g,st);
if(k==14 && n==14 && opt==4)return launch<14,14,32,2,0>(x,w,b,y,m,r,g,st);
if(k==14 && n==14 && opt==6)return launch<14,14,32,2,1>(x,w,b,y,m,r,g,st);
if(k==10 && n==10 && opt==0)return launch<10,10,16,2,0>(x,w,b,y,m,r,g,st);
if(k==10 && n==10 && opt==2)return launch<10,10,16,2,1>(x,w,b,y,m,r,g,st);
if(k==10 && n==10 && opt==4)return launch<10,10,32,2,0>(x,w,b,y,m,r,g,st);
if(k==10 && n==10 && opt==6)return launch<10,10,32,2,1>(x,w,b,y,m,r,g,st);
if(k==16 && n==10 && opt==0)return launch<16,10,16,2,0>(x,w,b,y,m,r,g,st);
if(k==16 && n==10 && opt==2)return launch<16,10,16,2,1>(x,w,b,y,m,r,g,st);
if(k==16 && n==10 && opt==4)return launch<16,10,32,2,0>(x,w,b,y,m,r,g,st);
if(k==16 && n==10 && opt==6)return launch<16,10,32,2,1>(x,w,b,y,m,r,g,st);
if(k==20 && n==10 && opt==0)return launch<20,10,16,2,0>(x,w,b,y,m,r,g,st);
if(k==20 && n==10 && opt==2)return launch<20,10,16,2,1>(x,w,b,y,m,r,g,st);
if(k==20 && n==10 && opt==4)return launch<20,10,32,2,0>(x,w,b,y,m,r,g,st);
if(k==20 && n==10 && opt==6)return launch<20,10,32,2,1>(x,w,b,y,m,r,g,st);
if(k==16 && n==8 && opt==0)return launch<16,8,16,2,0>(x,w,b,y,m,r,g,st);
if(k==16 && n==8 && opt==1)return launch<16,8,16,4,0>(x,w,b,y,m,r,g,st);
if(k==16 && n==8 && opt==2)return launch<16,8,16,2,1>(x,w,b,y,m,r,g,st);
if(k==16 && n==8 && opt==3)return launch<16,8,16,4,1>(x,w,b,y,m,r,g,st);
if(k==16 && n==8 && opt==4)return launch<16,8,32,2,0>(x,w,b,y,m,r,g,st);
if(k==16 && n==8 && opt==5)return launch<16,8,32,4,0>(x,w,b,y,m,r,g,st);
if(k==16 && n==8 && opt==6)return launch<16,8,32,2,1>(x,w,b,y,m,r,g,st);
if(k==16 && n==8 && opt==7)return launch<16,8,32,4,1>(x,w,b,y,m,r,g,st);
if(k==8 && n==16 && opt==0)return launch<8,16,16,2,0>(x,w,b,y,m,r,g,st);
if(k==8 && n==16 && opt==1)return launch<8,16,16,4,0>(x,w,b,y,m,r,g,st);
if(k==8 && n==16 && opt==2)return launch<8,16,16,2,1>(x,w,b,y,m,r,g,st);
if(k==8 && n==16 && opt==3)return launch<8,16,16,4,1>(x,w,b,y,m,r,g,st);
if(k==8 && n==16 && opt==4)return launch<8,16,32,2,0>(x,w,b,y,m,r,g,st);
if(k==8 && n==16 && opt==5)return launch<8,16,32,4,0>(x,w,b,y,m,r,g,st);
if(k==8 && n==16 && opt==6)return launch<8,16,32,2,1>(x,w,b,y,m,r,g,st);
if(k==8 && n==16 && opt==7)return launch<8,16,32,4,1>(x,w,b,y,m,r,g,st);
if(k==10 && n==16 && opt==0)return launch<10,16,16,2,0>(x,w,b,y,m,r,g,st);
if(k==10 && n==16 && opt==1)return launch<10,16,16,4,0>(x,w,b,y,m,r,g,st);
if(k==10 && n==16 && opt==2)return launch<10,16,16,2,1>(x,w,b,y,m,r,g,st);
if(k==10 && n==16 && opt==3)return launch<10,16,16,4,1>(x,w,b,y,m,r,g,st);
if(k==10 && n==16 && opt==4)return launch<10,16,32,2,0>(x,w,b,y,m,r,g,st);
if(k==10 && n==16 && opt==5)return launch<10,16,32,4,0>(x,w,b,y,m,r,g,st);
if(k==10 && n==16 && opt==6)return launch<10,16,32,2,1>(x,w,b,y,m,r,g,st);
if(k==10 && n==16 && opt==7)return launch<10,16,32,4,1>(x,w,b,y,m,r,g,st);
if(k==8 && n==8 && opt==0)return launch<8,8,16,2,0>(x,w,b,y,m,r,g,st);
if(k==8 && n==8 && opt==1)return launch<8,8,16,4,0>(x,w,b,y,m,r,g,st);
if(k==8 && n==8 && opt==2)return launch<8,8,16,2,1>(x,w,b,y,m,r,g,st);
if(k==8 && n==8 && opt==3)return launch<8,8,16,4,1>(x,w,b,y,m,r,g,st);
if(k==8 && n==8 && opt==4)return launch<8,8,32,2,0>(x,w,b,y,m,r,g,st);
if(k==8 && n==8 && opt==5)return launch<8,8,32,4,0>(x,w,b,y,m,r,g,st);
if(k==8 && n==8 && opt==6)return launch<8,8,32,2,1>(x,w,b,y,m,r,g,st);
if(k==8 && n==8 && opt==7)return launch<8,8,32,4,1>(x,w,b,y,m,r,g,st);
return -1;}
""",
    'libgf178.so': r"""
#include <cuda_runtime.h>
#include <stdint.h>
template<int L> __device__ __forceinline__ void transform(const float *a, float *s, int step) {
    float r=a[4]-a[2],z=a[6]-a[4];
    float x=__fmaf_rn(a[4],-4.25f,a[2]+a[6]);
    float y=__fmaf_rn(a[3],-4.25f,a[1]+a[5]);
    float d=__fmaf_rn(r,-.25f,z),f=__fmaf_rn(r,-4.f,z);
    float e=__fmaf_rn(a[1],.5f,__fmaf_rn(a[3],-2.5f,2.f*a[5]));
    float p=__fmaf_rn(a[1]-a[5],1.5f,e);
    s[0]=__fmaf_rn(r,5.25f,a[0]-a[6]);
    s[step]=x+y;s[2*step]=x-y;s[3*step]=d+e;s[4*step]=d-e;
    s[5*step]=f+p;s[6*step]=f-p;
    if constexpr(L==8)s[7*step]=__fmaf_rn(a[3]-a[5],5.25f,a[7]-a[1]);
}
template<int K,int G,int L,bool Carry,bool Prefetch>
__global__ void col178(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ B,float* __restrict__ Y,int H,int A,int D,int C){
    extern __shared__ float S[];
    int id=threadIdx.y, b=blockIdx.z,c=blockIdx.x*blockDim.x+threadIdx.x, h=blockIdx.y;
    int T=(D+G-1)*L*C;
    X+=int64_t(b)*H*T+(id*L+h)*C+c;
    Y+=int64_t(b)*H*D*L*C+(id*L+h)*C+c;
    W+=h*C+c;
    int idx=id*blockDim.x+threadIdx.x;
    int pitch=blockDim.x*blockDim.y;
    constexpr int P=L==7?0:7, threshold=L==7?1:G-1;
    constexpr int R=(K/2)+(L==7);
    float buf[8]={},prev[G][L]={},wt[G][G][L];
    if constexpr(Prefetch){
        #pragma unroll
        for(int t=0;t<G;t++){
            #pragma unroll
            for(int k=0;k<G;k++){
                #pragma unroll
                for(int q=0;q<L;q++)if(q!=P || t>=threshold)wt[t][k][q]=W[((t*G+k)*8+q)*8*C];
            }
        }
    }
    if constexpr(Carry){
        #pragma unroll
        for(int j=0;j<4;j++)if(j>=R && j-R<H)buf[j+4]=X[(j-R)*T];
    }
    float bias=B[c];
    #pragma unroll 1
    for(int a=0;a<A+G-1;a++){
        int start=a*4-R;
        if constexpr(Carry){
            #pragma unroll
            for(int j=0;j<4;j++)buf[j]=buf[4+j];
        }
        #pragma unroll
        for(int j=Carry?4:0;j<8;j++)buf[j]=(start+j>=0 && start+j<H)?X[(start+j)*T]:0.f;
        float *sh=S+(a%2)*pitch*L+idx;
        transform<L>(buf,sh,pitch);
        __syncthreads();
        if(id<D){
            #pragma unroll
            for(int d=G-1;d>=0;d--){
                #pragma unroll
                for(int q=0;q<L;q++)prev[d][q]=d==0?(h==1 && q==1?bias:0.f):prev[d-1][q];
            }
            #pragma unroll
            for(int k=0;k<G;k++)if(k>=threshold || h!=P){
                #pragma unroll
                for(int q=0;q<L;q++){
                    float x=sh[k*blockDim.x+q*pitch];
                    #pragma unroll
                    for(int t=0;t<G;t++){
                        if((q!=P || t>=threshold) && a>=t && a-t<A){
                            float w=Prefetch?wt[t][k][q]:W[((t*G+k)*8+q)*8*C];
                            prev[t][q]=__fmaf_rn(x,w,prev[t][q]);
                        }
                    }
                }
            }
            if(a>=G-1){
                float *z=prev[G-1];
                float s=z[1]+z[2],p=z[1]-z[2],q=z[3]+z[4],e=z[3]-z[4],g=z[5]+z[6],f=z[5]-z[6];
                float v[4]={(z[0]+s)+(q+g),__fmaf_rn(f,.5f,__fmaf_rn(e,2.f,p)),__fmaf_rn(g,.25f,__fmaf_rn(q,4.f,s)),__fmaf_rn(f,.125f,__fmaf_rn(e,8.f,p))};
                if constexpr(L==8)v[3]+=z[7];
                #pragma unroll
                for(int j=0;j<4;j++){
                    int row=4*(a-G+1)+j;
                    if(row<H)Y[row*D*L*C]=v[j];
                }
            }
        }
    }
}
template<int K,int G,int L,bool R,bool V>
int launch178(float*x,float*w,float*b,float*y,int batch,int h,int a,int d,int c,int opt,cudaStream_t stream){
    int z=8<<(opt%3);
    if(c%z || (d+G-1)*z>768)return -1;
    int sm=2*L*(d+G-1)*z*4;
    col178<K,G,L,R,V><<<dim3(c/z,L,batch),dim3(z,d+G-1),sm,stream>>>(x,w,b,y,h,a,d,c);
    return cudaGetLastError();
}
extern "C" int run178(float*x,float*w,float*b,float*y,int k,int batch,int h,int a,int d,int c,int opt,cudaStream_t stream){
if(k==7 && opt/3==0)return launch178<7,2,7,0,0>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==7 && opt/3==1)return launch178<7,2,7,1,0>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==7 && opt/3==2)return launch178<7,2,7,0,1>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==7 && opt/3==3)return launch178<7,2,7,1,1>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==9 && opt/3==0)return launch178<9,2,8,0,0>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==9 && opt/3==1)return launch178<9,2,8,1,0>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==9 && opt/3==2)return launch178<9,2,8,0,1>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==9 && opt/3==3)return launch178<9,2,8,1,1>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==11 && opt/3==0)return launch178<11,3,7,0,0>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==11 && opt/3==1)return launch178<11,3,7,1,0>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==11 && opt/3==2)return launch178<11,3,7,0,1>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==11 && opt/3==3)return launch178<11,3,7,1,1>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==13 && opt/3==0)return launch178<13,3,8,0,0>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==13 && opt/3==1)return launch178<13,3,8,1,0>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==13 && opt/3==2)return launch178<13,3,8,0,1>(x,w,b,y,batch,h,a,d,c,opt,stream);
if(k==13 && opt/3==3)return launch178<13,3,8,1,1>(x,w,b,y,batch,h,a,d,c,opt,stream);
return -2;}
""",
    'libgf225.so': r"""
#include <cuda_runtime.h>
#include <stdint.h>
template<int L> __device__ __forceinline__ void transform(const float *a, float *s, int step) {
    float r=a[4]-a[2],z=a[6]-a[4];
    float x=__fmaf_rn(a[4],-4.25f,a[2]+a[6]);
    float y=__fmaf_rn(a[3],-4.25f,a[1]+a[5]);
    float d=__fmaf_rn(r,-.25f,z),f=__fmaf_rn(r,-4.f,z);
    float e=__fmaf_rn(a[1],.5f,__fmaf_rn(a[3],-2.5f,2.f*a[5]));
    float p=__fmaf_rn(a[1]-a[5],1.5f,e);
    s[0]=__fmaf_rn(r,5.25f,a[0]-a[6]);
    s[step]=x+y;s[2*step]=x-y;s[3*step]=d+e;s[4*step]=d-e;
    s[5*step]=f+p;s[6*step]=f-p;
    if constexpr(L==8)s[7*step]=__fmaf_rn(a[3]-a[5],5.25f,a[7]-a[1]);
}
template<int K,int G,int L,int H,int C,int Z,int U>
__global__ void col225(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ B,float* __restrict__ Y){
    constexpr int A=H/4,D=H/4;
    constexpr bool Carry=true,Prefetch=true;
    extern __shared__ float S[];
    int id=threadIdx.y, b=blockIdx.z,c=blockIdx.x*Z+threadIdx.x, h=blockIdx.y;
    int T=(D+G-1)*L*C;
    X+=int64_t(b)*H*T+((h*(C/Z)+blockIdx.x)*(D+G-1)+id)*Z+threadIdx.x;
    Y+=int64_t(b)*H*D*L*C+((h*(C/Z)+blockIdx.x)*D+id)*Z+threadIdx.x;
    W+=h*C+c;
    int idx=id*Z+threadIdx.x;
    int pitch=Z*(D+G-1);
    constexpr int P=L==7?0:7, threshold=L==7?1:G-1;
    constexpr int R=(K/2)+(L==7);
    float buf[8]={},prev[G][L]={},wt[G][G][L];
    if constexpr(Prefetch){
        #pragma unroll
        for(int t=0;t<G;t++){
            #pragma unroll
            for(int k=0;k<G;k++){
                #pragma unroll
                for(int q=0;q<L;q++)if(q!=P || t>=threshold)wt[t][k][q]=W[((t*G+k)*8+q)*8*C];
            }
        }
    }
    if constexpr(Carry){
        #pragma unroll
        for(int j=0;j<4;j++)if(j>=R && j-R<H)buf[j+4]=X[(j-R)*T];
    }
    float bias=B[c];

    constexpr int F=G-1;
    #pragma unroll
    for(int a=0;a<F;a++){
        int start=a*4-R;
        if constexpr(Carry){
            #pragma unroll
            for(int j=0;j<4;j++)buf[j]=buf[4+j];
        }
        #pragma unroll
        for(int j=Carry?4:0;j<8;j++)buf[j]=(start+j>=0 && start+j<H)?X[(start+j)*T]:0.f;
        float *sh=S+(a%2)*pitch*L+idx;
        transform<L>(buf,sh,pitch);
        __syncthreads();
        if(id<D){
            #pragma unroll
            for(int d=G-1;d>=0;d--){
                #pragma unroll
                for(int q=0;q<L;q++)prev[d][q]=d==0?(h==1 && q==1?bias:0.f):prev[d-1][q];
            }
            #pragma unroll
            for(int k=0;k<G;k++)if(k>=threshold || h!=P){
                #pragma unroll
                for(int q=0;q<L;q++){
                    float x=sh[k*Z+q*pitch];
                    #pragma unroll
                    for(int t=0;t<G;t++){
                        if((q!=P || t>=threshold) && a>=t && a-t<A){
                            float w=Prefetch?wt[t][k][q]:W[((t*G+k)*8+q)*8*C];
                            prev[t][q]=__fmaf_rn(x,w,prev[t][q]);
                        }
                    }
                }
            }
            if(a>=G-1){
                float *z=prev[G-1];
                float s=z[1]+z[2],p=z[1]-z[2],q=z[3]+z[4],e=z[3]-z[4],g=z[5]+z[6],f=z[5]-z[6];
                float v[4]={(z[0]+s)+(q+g),__fmaf_rn(f,.5f,__fmaf_rn(e,2.f,p)),__fmaf_rn(g,.25f,__fmaf_rn(q,4.f,s)),__fmaf_rn(f,.125f,__fmaf_rn(e,8.f,p))};
                if constexpr(L==8)v[3]+=z[7];
                #pragma unroll
                for(int j=0;j<4;j++){
                    int row=4*(a-G+1)+j;
                    if(row<H)Y[row*D*L*C]=v[j];
                }
            }
        }
    }
    #pragma unroll U
    for(int a=F;a<A;a++){
        int start=a*4-R;
        if constexpr(Carry){
            #pragma unroll
            for(int j=0;j<4;j++)buf[j]=buf[4+j];
        }
        #pragma unroll
        for(int j=Carry?4:0;j<8;j++)buf[j]=X[(start+j)*T];
        float *sh=S+(a%2)*pitch*L+idx;
        transform<L>(buf,sh,pitch);
        __syncthreads();
        if(id<D){
            #pragma unroll
            for(int d=G-1;d>=0;d--){
                #pragma unroll
                for(int q=0;q<L;q++)prev[d][q]=d==0?(h==1 && q==1?bias:0.f):prev[d-1][q];
            }
            #pragma unroll
            for(int k=0;k<G;k++)if(k>=threshold || h!=P){
                #pragma unroll
                for(int q=0;q<L;q++){
                    float x=sh[k*Z+q*pitch];
                    #pragma unroll
                    for(int t=0;t<G;t++){
                        if((q!=P || t>=threshold)){
                            float w=Prefetch?wt[t][k][q]:W[((t*G+k)*8+q)*8*C];
                            prev[t][q]=__fmaf_rn(x,w,prev[t][q]);
                        }
                    }
                }
            }
            {
                float *z=prev[G-1];
                float s=z[1]+z[2],p=z[1]-z[2],q=z[3]+z[4],e=z[3]-z[4],g=z[5]+z[6],f=z[5]-z[6];
                float v[4]={(z[0]+s)+(q+g),__fmaf_rn(f,.5f,__fmaf_rn(e,2.f,p)),__fmaf_rn(g,.25f,__fmaf_rn(q,4.f,s)),__fmaf_rn(f,.125f,__fmaf_rn(e,8.f,p))};
                if constexpr(L==8)v[3]+=z[7];
                #pragma unroll
                for(int j=0;j<4;j++){
                    int row=4*(a-G+1)+j;
                    Y[row*D*L*C]=v[j];
                }
            }
        }
    }
    #pragma unroll
    for(int a=A;a<A+F;a++){
        int start=a*4-R;
        if constexpr(Carry){
            #pragma unroll
            for(int j=0;j<4;j++)buf[j]=buf[4+j];
        }
        #pragma unroll
        for(int j=Carry?4:0;j<8;j++)buf[j]=(start+j>=0 && start+j<H)?X[(start+j)*T]:0.f;
        float *sh=S+(a%2)*pitch*L+idx;
        transform<L>(buf,sh,pitch);
        __syncthreads();
        if(id<D){
            #pragma unroll
            for(int d=G-1;d>=0;d--){
                #pragma unroll
                for(int q=0;q<L;q++)prev[d][q]=d==0?(h==1 && q==1?bias:0.f):prev[d-1][q];
            }
            #pragma unroll
            for(int k=0;k<G;k++)if(k>=threshold || h!=P){
                #pragma unroll
                for(int q=0;q<L;q++){
                    float x=sh[k*Z+q*pitch];
                    #pragma unroll
                    for(int t=0;t<G;t++){
                        if((q!=P || t>=threshold) && a>=t && a-t<A){
                            float w=Prefetch?wt[t][k][q]:W[((t*G+k)*8+q)*8*C];
                            prev[t][q]=__fmaf_rn(x,w,prev[t][q]);
                        }
                    }
                }
            }
            if(a>=G-1){
                float *z=prev[G-1];
                float s=z[1]+z[2],p=z[1]-z[2],q=z[3]+z[4],e=z[3]-z[4],g=z[5]+z[6],f=z[5]-z[6];
                float v[4]={(z[0]+s)+(q+g),__fmaf_rn(f,.5f,__fmaf_rn(e,2.f,p)),__fmaf_rn(g,.25f,__fmaf_rn(q,4.f,s)),__fmaf_rn(f,.125f,__fmaf_rn(e,8.f,p))};
                if constexpr(L==8)v[3]+=z[7];
                #pragma unroll
                for(int j=0;j<4;j++){
                    int row=4*(a-G+1)+j;
                    if(row<H)Y[row*D*L*C]=v[j];
                }
            }
        }
    }
}

template<int L,int Z,int Order,bool Out>
__global__ void plane225(const float *__restrict__ X,float *__restrict__ Y,int H,int C,int D,int R,int stride,int size){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=size)return;
    int c,ix,row=tid/(C*D);
    if constexpr(Order){
        c=tid%Z+(tid/(Z*D))%(C/Z)*Z;
        ix=tid/Z%D;
    }else{
        c=tid%C;
        ix=tid/C%D;
    }
    int off=((row*L*(C/Z)+c/Z)*D+ix)*Z+c%Z,step=C*D;
    if constexpr(!Out){
        float a[8]={};
        int pos=ix*4-R;
        #pragma unroll
        for(int i=0;i<L;i++)if(pos+i>=0 && pos+i<H)a[i]=X[(int64_t(row)*H+pos+i)*stride+c];
        transform<L>(a,Y+off,step);
    }else{
        float a[8]={};
        #pragma unroll
        for(int i=0;i<L;i++)a[i]=X[off+i*step];
        float s=a[1]+a[2],d=a[1]-a[2],q=a[3]+a[4],e=a[3]-a[4],g=a[5]+a[6],f=a[5]-a[6];
        float y[4]={(a[0]+s)+(q+g),__fmaf_rn(f,.5f,__fmaf_rn(e,2.f,d)),__fmaf_rn(g,.25f,__fmaf_rn(q,4.f,s)),__fmaf_rn(f,.125f,__fmaf_rn(e,8.f,d))};
        if constexpr(L==8)y[3]+=a[7];
        #pragma unroll
        for(int i=0;i<4;i++)Y[(int64_t(row)*H+ix*4+i)*C+c]=y[i];
    }
}
template<int K,int G,int L,int H,int C,int Z>
int launch225(float*x,float*w,float*b,float*y,float*tmp,float*o,int bs,int stride,int t,int order,cudaStream_t st){
    constexpr int D=H/4,M=D+G-1,R=K/2+(L==7);
    int n=bs*H*M*C,m=bs*H*D*C;
    if(!order)plane225<L,Z,0,false><<<(n+t-1)/t,t,0,st>>>(x,tmp,H,C,M,R,stride,n);
    else plane225<L,Z,1,false><<<(n+t-1)/t,t,0,st>>>(x,tmp,H,C,M,R,stride,n);
    int err=cudaGetLastError();if(err)return err;
    col225<K,G,L,H,C,Z,2><<<dim3(C/Z,L,bs),dim3(Z,M),2*L*M*Z*4,st>>>(tmp,w,b,o);
    err=cudaGetLastError();if(err)return err;
    if(!order)plane225<L,Z,0,true><<<(m+t-1)/t,t,0,st>>>(o,y,H,C,D,R,C,m);
    else plane225<L,Z,1,true><<<(m+t-1)/t,t,0,st>>>(o,y,H,C,D,R,C,m);
    return cudaGetLastError();
}
extern "C" int run225(float*x,float*w,float*b,float*y,float*tmp,float*o,int k,int bs,int h,int c,int stride,int opt,cudaStream_t st){
    int t=64<<(opt/2%3);
if(k==13&&h==128&&c==64&&opt/6==0)return launch225<13,3,8,128,64,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==13&&h==128&&c==64&&opt/6==1)return launch225<13,3,8,128,64,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==13&&h==64&&c==128&&opt/6==0)return launch225<13,3,8,64,128,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==13&&h==64&&c==128&&opt/6==1)return launch225<13,3,8,64,128,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==13&&h==64&&c==128&&opt/6==2)return launch225<13,3,8,64,128,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==13&&h==32&&c==224&&opt/6==0)return launch225<13,3,8,32,224,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==13&&h==32&&c==224&&opt/6==1)return launch225<13,3,8,32,224,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==13&&h==32&&c==224&&opt/6==2)return launch225<13,3,8,32,224,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==16&&c==80&&opt/6==0)return launch225<11,3,7,16,80,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==16&&c==80&&opt/6==1)return launch225<11,3,7,16,80,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==16&&c==80&&opt/6==2)return launch225<11,3,7,16,80,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==32&&c==64&&opt/6==0)return launch225<11,3,7,32,64,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==32&&c==64&&opt/6==1)return launch225<11,3,7,32,64,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==32&&c==64&&opt/6==2)return launch225<11,3,7,32,64,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==16&&c==192&&opt/6==0)return launch225<11,3,7,16,192,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==16&&c==192&&opt/6==1)return launch225<11,3,7,16,192,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==11&&h==16&&c==192&&opt/6==2)return launch225<11,3,7,16,192,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==64&&c==128&&opt/6==0)return launch225<9,2,8,64,128,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==64&&c==128&&opt/6==1)return launch225<9,2,8,64,128,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==64&&c==128&&opt/6==2)return launch225<9,2,8,64,128,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==32&&c==192&&opt/6==0)return launch225<9,2,8,32,192,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==32&&c==192&&opt/6==1)return launch225<9,2,8,32,192,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==32&&c==192&&opt/6==2)return launch225<9,2,8,32,192,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==32&&c==64&&opt/6==0)return launch225<9,2,8,32,64,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==32&&c==64&&opt/6==1)return launch225<9,2,8,32,64,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==9&&h==32&&c==64&&opt/6==2)return launch225<9,2,8,32,64,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==7&&h==16&&c==64&&opt/6==0)return launch225<7,2,7,16,64,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==7&&h==16&&c==64&&opt/6==1)return launch225<7,2,7,16,64,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==7&&h==16&&c==64&&opt/6==2)return launch225<7,2,7,16,64,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==7&&h==16&&c==192&&opt/6==0)return launch225<7,2,7,16,192,4>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==7&&h==16&&c==192&&opt/6==1)return launch225<7,2,7,16,192,8>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
if(k==7&&h==16&&c==192&&opt/6==2)return launch225<7,2,7,16,192,16>(x,w,b,y,tmp,o,bs,stride,t,opt%2,st);
return -1;}
""",
    'libgf418.so': r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
template<int Type>
__device__ __forceinline__ float basis(float x, int row, int col){
    constexpr int A=Type==0?2:1,B=Type==0?1:2;
    float y=__shfl_xor_sync(0xffffffff,x,A*8);
    if((row&A)&&!(col&A))x=Type==0?x+y:y-x;
    y=__shfl_xor_sync(0xffffffff,x,B*8);
    if((row&B)&&!(col&B))x=Type==0?x+y:y-x;
    return x;
}

template<int V,int T>
__global__ void transform0(const float* __restrict__ X, __half* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/88)%m,row=pos/(88*m),col=pos%88;
    for(int t=threadIdx.x/V;t<16;t+=T/V){
{
float t1=X[(((0*8+t/2)*4+row)*m+g)*352+(0*2+t%2)*88+col];
float t2=X[(((0*8+t/2)*4+row)*m+g)*352+(1*2+t%2)*88+col];
float t3=X[(((1*8+t/2)*4+row)*m+g)*352+(0*2+t%2)*88+col];
float t4=X[(((1*8+t/2)*4+row)*m+g)*352+(1*2+t%2)*88+col];
float t5=X[(((2*8+t/2)*4+row)*m+g)*352+(0*2+t%2)*88+col];
float t6=X[(((2*8+t/2)*4+row)*m+g)*352+(1*2+t%2)*88+col];
float t7=X[(((3*8+t/2)*4+row)*m+g)*352+(0*2+t%2)*88+col];
float t8=X[(((3*8+t/2)*4+row)*m+g)*352+(1*2+t%2)*88+col];
float t9=X[(((4*8+t/2)*4+row)*m+g)*352+(0*2+t%2)*88+col];
float t10=X[(((4*8+t/2)*4+row)*m+g)*352+(1*2+t%2)*88+col];
float t11=X[(((5*8+t/2)*4+row)*m+g)*352+(0*2+t%2)*88+col];
float t12=X[(((5*8+t/2)*4+row)*m+g)*352+(1*2+t%2)*88+col];
float t13=X[(((6*8+t/2)*4+row)*m+g)*352+(0*2+t%2)*88+col];
float t14=X[(((6*8+t/2)*4+row)*m+g)*352+(1*2+t%2)*88+col];
float t15=X[(((7*8+t/2)*4+row)*m+g)*352+(0*2+t%2)*88+col];
float t16=X[(((7*8+t/2)*4+row)*m+g)*352+(1*2+t%2)*88+col];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
buf[(0*17+t)*V+lane]=-t17;
buf[(1*17+t)*V+lane]=-t36;
buf[(2*17+t)*V+lane]=t43;
buf[(3*17+t)*V+lane]=t8;
buf[(4*17+t)*V+lane]=-t14;
buf[(5*17+t)*V+lane]=-t1;
buf[(6*17+t)*V+lane]=t44;
buf[(7*17+t)*V+lane]=t45;
buf[(8*17+t)*V+lane]=-t18;
buf[(9*17+t)*V+lane]=-t9;
buf[(10*17+t)*V+lane]=t37;
buf[(11*17+t)*V+lane]=-t7;
buf[(12*17+t)*V+lane]=t46;
buf[(13*17+t)*V+lane]=-t12;
buf[(14*17+t)*V+lane]=-t3;
buf[(15*17+t)*V+lane]=t19;
buf[(16*17+t)*V+lane]=t11;
buf[(17*17+t)*V+lane]=t47;
buf[(18*17+t)*V+lane]=t16;
buf[(19*17+t)*V+lane]=t38;
buf[(20*17+t)*V+lane]=t2;
buf[(21*17+t)*V+lane]=-t20;
buf[(22*17+t)*V+lane]=t48;
buf[(23*17+t)*V+lane]=t21;
buf[(24*17+t)*V+lane]=t49;
buf[(25*17+t)*V+lane]=t50;
buf[(26*17+t)*V+lane]=t22;
buf[(27*17+t)*V+lane]=t15;
buf[(28*17+t)*V+lane]=t41;
buf[(29*17+t)*V+lane]=-t23;
buf[(30*17+t)*V+lane]=t24;
buf[(31*17+t)*V+lane]=-t25;
buf[(32*17+t)*V+lane]=t26;
buf[(33*17+t)*V+lane]=-t39;
buf[(34*17+t)*V+lane]=-t27;
buf[(35*17+t)*V+lane]=t42;
buf[(36*17+t)*V+lane]=t51;
buf[(37*17+t)*V+lane]=t29;
buf[(38*17+t)*V+lane]=-t30;
buf[(39*17+t)*V+lane]=-t31;
buf[(40*17+t)*V+lane]=-t32;
buf[(41*17+t)*V+lane]=t33;
buf[(42*17+t)*V+lane]=t52;
buf[(43*17+t)*V+lane]=t34;
buf[(44*17+t)*V+lane]=t6;
buf[(45*17+t)*V+lane]=t28;
buf[(46*17+t)*V+lane]=t53;
buf[(47*17+t)*V+lane]=t40;
buf[(48*17+t)*V+lane]=t54;
buf[(49*17+t)*V+lane]=t55;
buf[(50*17+t)*V+lane]=t35;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=buf[(t*17+0)*V+lane];
float t2=buf[(t*17+1)*V+lane];
float t3=buf[(t*17+2)*V+lane];
float t4=buf[(t*17+3)*V+lane];
float t5=buf[(t*17+4)*V+lane];
float t6=buf[(t*17+5)*V+lane];
float t7=buf[(t*17+6)*V+lane];
float t8=buf[(t*17+7)*V+lane];
float t9=buf[(t*17+8)*V+lane];
float t10=buf[(t*17+9)*V+lane];
float t11=buf[(t*17+10)*V+lane];
float t12=buf[(t*17+11)*V+lane];
float t13=buf[(t*17+12)*V+lane];
float t14=buf[(t*17+13)*V+lane];
float t15=buf[(t*17+14)*V+lane];
float t16=buf[(t*17+15)*V+lane];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
Y[(t*51+0)*m*352+pos]=-t17;
Y[(t*51+1)*m*352+pos]=-t36;
Y[(t*51+2)*m*352+pos]=t43;
Y[(t*51+3)*m*352+pos]=t8;
Y[(t*51+4)*m*352+pos]=-t14;
Y[(t*51+5)*m*352+pos]=-t1;
Y[(t*51+6)*m*352+pos]=t44;
Y[(t*51+7)*m*352+pos]=t45;
Y[(t*51+8)*m*352+pos]=-t18;
Y[(t*51+9)*m*352+pos]=-t9;
Y[(t*51+10)*m*352+pos]=t37;
Y[(t*51+11)*m*352+pos]=-t7;
Y[(t*51+12)*m*352+pos]=t46;
Y[(t*51+13)*m*352+pos]=-t12;
Y[(t*51+14)*m*352+pos]=-t3;
Y[(t*51+15)*m*352+pos]=t19;
Y[(t*51+16)*m*352+pos]=t11;
Y[(t*51+17)*m*352+pos]=t47;
Y[(t*51+18)*m*352+pos]=t16;
Y[(t*51+19)*m*352+pos]=t38;
Y[(t*51+20)*m*352+pos]=t2;
Y[(t*51+21)*m*352+pos]=-t20;
Y[(t*51+22)*m*352+pos]=t48;
Y[(t*51+23)*m*352+pos]=t21;
Y[(t*51+24)*m*352+pos]=t49;
Y[(t*51+25)*m*352+pos]=t50;
Y[(t*51+26)*m*352+pos]=t22;
Y[(t*51+27)*m*352+pos]=t15;
Y[(t*51+28)*m*352+pos]=t41;
Y[(t*51+29)*m*352+pos]=-t23;
Y[(t*51+30)*m*352+pos]=t24;
Y[(t*51+31)*m*352+pos]=-t25;
Y[(t*51+32)*m*352+pos]=t26;
Y[(t*51+33)*m*352+pos]=-t39;
Y[(t*51+34)*m*352+pos]=-t27;
Y[(t*51+35)*m*352+pos]=t42;
Y[(t*51+36)*m*352+pos]=t51;
Y[(t*51+37)*m*352+pos]=t29;
Y[(t*51+38)*m*352+pos]=-t30;
Y[(t*51+39)*m*352+pos]=-t31;
Y[(t*51+40)*m*352+pos]=-t32;
Y[(t*51+41)*m*352+pos]=t33;
Y[(t*51+42)*m*352+pos]=t52;
Y[(t*51+43)*m*352+pos]=t34;
Y[(t*51+44)*m*352+pos]=t6;
Y[(t*51+45)*m*352+pos]=t28;
Y[(t*51+46)*m*352+pos]=t53;
Y[(t*51+47)*m*352+pos]=t40;
Y[(t*51+48)*m*352+pos]=t54;
Y[(t*51+49)*m*352+pos]=t55;
Y[(t*51+50)*m*352+pos]=t35;
}
    }
}

template<int V,int T>
__global__ void transform1(const __half* __restrict__ X, float* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/96)%m,row=pos/(96*m),col=pos%96;
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=X[(0*51+t)*m*384+pos];
float t2=X[(1*51+t)*m*384+pos];
float t3=X[(2*51+t)*m*384+pos];
float t4=X[(3*51+t)*m*384+pos];
float t5=X[(4*51+t)*m*384+pos];
float t6=X[(5*51+t)*m*384+pos];
float t7=X[(6*51+t)*m*384+pos];
float t8=X[(7*51+t)*m*384+pos];
float t9=X[(8*51+t)*m*384+pos];
float t10=X[(9*51+t)*m*384+pos];
float t11=X[(10*51+t)*m*384+pos];
float t12=X[(11*51+t)*m*384+pos];
float t13=X[(12*51+t)*m*384+pos];
float t14=X[(13*51+t)*m*384+pos];
float t15=X[(14*51+t)*m*384+pos];
float t16=X[(15*51+t)*m*384+pos];
float t17=X[(16*51+t)*m*384+pos];
float t18=X[(17*51+t)*m*384+pos];
float t19=X[(18*51+t)*m*384+pos];
float t20=X[(19*51+t)*m*384+pos];
float t21=X[(20*51+t)*m*384+pos];
float t22=X[(21*51+t)*m*384+pos];
float t23=X[(22*51+t)*m*384+pos];
float t24=X[(23*51+t)*m*384+pos];
float t25=X[(24*51+t)*m*384+pos];
float t26=X[(25*51+t)*m*384+pos];
float t27=X[(26*51+t)*m*384+pos];
float t28=X[(27*51+t)*m*384+pos];
float t29=X[(28*51+t)*m*384+pos];
float t30=X[(29*51+t)*m*384+pos];
float t31=X[(30*51+t)*m*384+pos];
float t32=X[(31*51+t)*m*384+pos];
float t33=X[(32*51+t)*m*384+pos];
float t34=X[(33*51+t)*m*384+pos];
float t35=X[(34*51+t)*m*384+pos];
float t36=X[(35*51+t)*m*384+pos];
float t37=X[(36*51+t)*m*384+pos];
float t38=X[(37*51+t)*m*384+pos];
float t39=X[(38*51+t)*m*384+pos];
float t40=X[(39*51+t)*m*384+pos];
float t41=X[(40*51+t)*m*384+pos];
float t42=X[(41*51+t)*m*384+pos];
float t43=X[(42*51+t)*m*384+pos];
float t44=X[(43*51+t)*m*384+pos];
float t45=X[(44*51+t)*m*384+pos];
float t46=X[(45*51+t)*m*384+pos];
float t47=X[(46*51+t)*m*384+pos];
float t48=X[(47*51+t)*m*384+pos];
float t49=X[(48*51+t)*m*384+pos];
float t50=X[(49*51+t)*m*384+pos];
float t51=X[(50*51+t)*m*384+pos];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
buf[(t*33+0)*V+lane]=t98;
buf[(t*33+1)*V+lane]=t90;
buf[(t*33+2)*V+lane]=t99;
buf[(t*33+3)*V+lane]=t71;
buf[(t*33+4)*V+lane]=t101;
buf[(t*33+5)*V+lane]=t102;
buf[(t*33+6)*V+lane]=t103;
buf[(t*33+7)*V+lane]=t104;
buf[(t*33+8)*V+lane]=t105;
buf[(t*33+9)*V+lane]=t106;
buf[(t*33+10)*V+lane]=t107;
buf[(t*33+11)*V+lane]=t65;
buf[(t*33+12)*V+lane]=t109;
buf[(t*33+13)*V+lane]=t112;
buf[(t*33+14)*V+lane]=t113;
buf[(t*33+15)*V+lane]=t66;
buf[(t*33+16)*V+lane]=t114;
buf[(t*33+17)*V+lane]=t116;
buf[(t*33+18)*V+lane]=t117;
buf[(t*33+19)*V+lane]=t119;
buf[(t*33+20)*V+lane]=t63;
buf[(t*33+21)*V+lane]=t75;
buf[(t*33+22)*V+lane]=t120;
buf[(t*33+23)*V+lane]=t121;
buf[(t*33+24)*V+lane]=t122;
buf[(t*33+25)*V+lane]=-t79;
buf[(t*33+26)*V+lane]=t86;
buf[(t*33+27)*V+lane]=t123;
buf[(t*33+28)*V+lane]=t124;
buf[(t*33+29)*V+lane]=t125;
buf[(t*33+30)*V+lane]=t127;
buf[(t*33+31)*V+lane]=t128;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<32;t+=T/V){
{
float t1=buf[(0*33+t)*V+lane];
float t2=buf[(1*33+t)*V+lane];
float t3=buf[(2*33+t)*V+lane];
float t4=buf[(3*33+t)*V+lane];
float t5=buf[(4*33+t)*V+lane];
float t6=buf[(5*33+t)*V+lane];
float t7=buf[(6*33+t)*V+lane];
float t8=buf[(7*33+t)*V+lane];
float t9=buf[(8*33+t)*V+lane];
float t10=buf[(9*33+t)*V+lane];
float t11=buf[(10*33+t)*V+lane];
float t12=buf[(11*33+t)*V+lane];
float t13=buf[(12*33+t)*V+lane];
float t14=buf[(13*33+t)*V+lane];
float t15=buf[(14*33+t)*V+lane];
float t16=buf[(15*33+t)*V+lane];
float t17=buf[(16*33+t)*V+lane];
float t18=buf[(17*33+t)*V+lane];
float t19=buf[(18*33+t)*V+lane];
float t20=buf[(19*33+t)*V+lane];
float t21=buf[(20*33+t)*V+lane];
float t22=buf[(21*33+t)*V+lane];
float t23=buf[(22*33+t)*V+lane];
float t24=buf[(23*33+t)*V+lane];
float t25=buf[(24*33+t)*V+lane];
float t26=buf[(25*33+t)*V+lane];
float t27=buf[(26*33+t)*V+lane];
float t28=buf[(27*33+t)*V+lane];
float t29=buf[(28*33+t)*V+lane];
float t30=buf[(29*33+t)*V+lane];
float t31=buf[(30*33+t)*V+lane];
float t32=buf[(31*33+t)*V+lane];
float t33=buf[(32*33+t)*V+lane];
float t34=buf[(33*33+t)*V+lane];
float t35=buf[(34*33+t)*V+lane];
float t36=buf[(35*33+t)*V+lane];
float t37=buf[(36*33+t)*V+lane];
float t38=buf[(37*33+t)*V+lane];
float t39=buf[(38*33+t)*V+lane];
float t40=buf[(39*33+t)*V+lane];
float t41=buf[(40*33+t)*V+lane];
float t42=buf[(41*33+t)*V+lane];
float t43=buf[(42*33+t)*V+lane];
float t44=buf[(43*33+t)*V+lane];
float t45=buf[(44*33+t)*V+lane];
float t46=buf[(45*33+t)*V+lane];
float t47=buf[(46*33+t)*V+lane];
float t48=buf[(47*33+t)*V+lane];
float t49=buf[(48*33+t)*V+lane];
float t50=buf[(49*33+t)*V+lane];
float t51=buf[(50*33+t)*V+lane];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
Y[(((t/4*8+0)*4+row)*m+g)*1536+(t%4*4+0)*96+col]=t98;
Y[(((t/4*8+0)*4+row)*m+g)*1536+(t%4*4+1)*96+col]=t90;
Y[(((t/4*8+0)*4+row)*m+g)*1536+(t%4*4+2)*96+col]=t99;
Y[(((t/4*8+0)*4+row)*m+g)*1536+(t%4*4+3)*96+col]=t71;
Y[(((t/4*8+1)*4+row)*m+g)*1536+(t%4*4+0)*96+col]=t101;
Y[(((t/4*8+1)*4+row)*m+g)*1536+(t%4*4+1)*96+col]=t102;
Y[(((t/4*8+1)*4+row)*m+g)*1536+(t%4*4+2)*96+col]=t103;
Y[(((t/4*8+1)*4+row)*m+g)*1536+(t%4*4+3)*96+col]=t104;
Y[(((t/4*8+2)*4+row)*m+g)*1536+(t%4*4+0)*96+col]=t105;
Y[(((t/4*8+2)*4+row)*m+g)*1536+(t%4*4+1)*96+col]=t106;
Y[(((t/4*8+2)*4+row)*m+g)*1536+(t%4*4+2)*96+col]=t107;
Y[(((t/4*8+2)*4+row)*m+g)*1536+(t%4*4+3)*96+col]=t65;
Y[(((t/4*8+3)*4+row)*m+g)*1536+(t%4*4+0)*96+col]=t109;
Y[(((t/4*8+3)*4+row)*m+g)*1536+(t%4*4+1)*96+col]=t112;
Y[(((t/4*8+3)*4+row)*m+g)*1536+(t%4*4+2)*96+col]=t113;
Y[(((t/4*8+3)*4+row)*m+g)*1536+(t%4*4+3)*96+col]=t66;
Y[(((t/4*8+4)*4+row)*m+g)*1536+(t%4*4+0)*96+col]=t114;
Y[(((t/4*8+4)*4+row)*m+g)*1536+(t%4*4+1)*96+col]=t116;
Y[(((t/4*8+4)*4+row)*m+g)*1536+(t%4*4+2)*96+col]=t117;
Y[(((t/4*8+4)*4+row)*m+g)*1536+(t%4*4+3)*96+col]=t119;
Y[(((t/4*8+5)*4+row)*m+g)*1536+(t%4*4+0)*96+col]=t63;
Y[(((t/4*8+5)*4+row)*m+g)*1536+(t%4*4+1)*96+col]=t75;
Y[(((t/4*8+5)*4+row)*m+g)*1536+(t%4*4+2)*96+col]=t120;
Y[(((t/4*8+5)*4+row)*m+g)*1536+(t%4*4+3)*96+col]=t121;
Y[(((t/4*8+6)*4+row)*m+g)*1536+(t%4*4+0)*96+col]=t122;
Y[(((t/4*8+6)*4+row)*m+g)*1536+(t%4*4+1)*96+col]=-t79;
Y[(((t/4*8+6)*4+row)*m+g)*1536+(t%4*4+2)*96+col]=t86;
Y[(((t/4*8+6)*4+row)*m+g)*1536+(t%4*4+3)*96+col]=t123;
Y[(((t/4*8+7)*4+row)*m+g)*1536+(t%4*4+0)*96+col]=t124;
Y[(((t/4*8+7)*4+row)*m+g)*1536+(t%4*4+1)*96+col]=t125;
Y[(((t/4*8+7)*4+row)*m+g)*1536+(t%4*4+2)*96+col]=t127;
Y[(((t/4*8+7)*4+row)*m+g)*1536+(t%4*4+3)*96+col]=t128;
}
    }
}

template<int V,int T>
__global__ void transform2(const float* __restrict__ X, __half* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/96)%m,row=pos/(96*m),col=pos%96;
    for(int t=threadIdx.x/V;t<32;t+=T/V){
{
float t1=X[(((0*8+t/4)*4+row)*m+g)*1536+(0*4+t%4)*96+col];
float t2=X[(((0*8+t/4)*4+row)*m+g)*1536+(1*4+t%4)*96+col];
float t3=X[(((0*8+t/4)*4+row)*m+g)*1536+(2*4+t%4)*96+col];
float t4=X[(((0*8+t/4)*4+row)*m+g)*1536+(3*4+t%4)*96+col];
float t5=X[(((1*8+t/4)*4+row)*m+g)*1536+(0*4+t%4)*96+col];
float t6=X[(((1*8+t/4)*4+row)*m+g)*1536+(1*4+t%4)*96+col];
float t7=X[(((1*8+t/4)*4+row)*m+g)*1536+(2*4+t%4)*96+col];
float t8=X[(((1*8+t/4)*4+row)*m+g)*1536+(3*4+t%4)*96+col];
float t9=X[(((2*8+t/4)*4+row)*m+g)*1536+(0*4+t%4)*96+col];
float t10=X[(((2*8+t/4)*4+row)*m+g)*1536+(1*4+t%4)*96+col];
float t11=X[(((2*8+t/4)*4+row)*m+g)*1536+(2*4+t%4)*96+col];
float t12=X[(((2*8+t/4)*4+row)*m+g)*1536+(3*4+t%4)*96+col];
float t13=X[(((3*8+t/4)*4+row)*m+g)*1536+(0*4+t%4)*96+col];
float t14=X[(((3*8+t/4)*4+row)*m+g)*1536+(1*4+t%4)*96+col];
float t15=X[(((3*8+t/4)*4+row)*m+g)*1536+(2*4+t%4)*96+col];
float t16=X[(((3*8+t/4)*4+row)*m+g)*1536+(3*4+t%4)*96+col];
float t17=X[(((4*8+t/4)*4+row)*m+g)*1536+(0*4+t%4)*96+col];
float t18=X[(((4*8+t/4)*4+row)*m+g)*1536+(1*4+t%4)*96+col];
float t19=X[(((4*8+t/4)*4+row)*m+g)*1536+(2*4+t%4)*96+col];
float t20=X[(((4*8+t/4)*4+row)*m+g)*1536+(3*4+t%4)*96+col];
float t21=X[(((5*8+t/4)*4+row)*m+g)*1536+(0*4+t%4)*96+col];
float t22=X[(((5*8+t/4)*4+row)*m+g)*1536+(1*4+t%4)*96+col];
float t23=X[(((5*8+t/4)*4+row)*m+g)*1536+(2*4+t%4)*96+col];
float t24=X[(((5*8+t/4)*4+row)*m+g)*1536+(3*4+t%4)*96+col];
float t25=X[(((6*8+t/4)*4+row)*m+g)*1536+(0*4+t%4)*96+col];
float t26=X[(((6*8+t/4)*4+row)*m+g)*1536+(1*4+t%4)*96+col];
float t27=X[(((6*8+t/4)*4+row)*m+g)*1536+(2*4+t%4)*96+col];
float t28=X[(((6*8+t/4)*4+row)*m+g)*1536+(3*4+t%4)*96+col];
float t29=X[(((7*8+t/4)*4+row)*m+g)*1536+(0*4+t%4)*96+col];
float t30=X[(((7*8+t/4)*4+row)*m+g)*1536+(1*4+t%4)*96+col];
float t31=X[(((7*8+t/4)*4+row)*m+g)*1536+(2*4+t%4)*96+col];
float t32=X[(((7*8+t/4)*4+row)*m+g)*1536+(3*4+t%4)*96+col];
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
buf[(0*33+t)*V+lane]=t88;
buf[(1*33+t)*V+lane]=-t67;
buf[(2*33+t)*V+lane]=-t68;
buf[(3*33+t)*V+lane]=-t15;
buf[(4*33+t)*V+lane]=t28;
buf[(5*33+t)*V+lane]=-t1;
buf[(6*33+t)*V+lane]=t61;
buf[(7*33+t)*V+lane]=-t48;
buf[(8*33+t)*V+lane]=-t80;
buf[(9*33+t)*V+lane]=t20;
buf[(10*33+t)*V+lane]=t29;
buf[(11*33+t)*V+lane]=t84;
buf[(12*33+t)*V+lane]=t72;
buf[(13*33+t)*V+lane]=t33;
buf[(14*33+t)*V+lane]=t76;
buf[(15*33+t)*V+lane]=t34;
buf[(16*33+t)*V+lane]=-t90;
buf[(17*33+t)*V+lane]=-t14;
buf[(18*33+t)*V+lane]=t82;
buf[(19*33+t)*V+lane]=-t74;
buf[(20*33+t)*V+lane]=t41;
buf[(21*33+t)*V+lane]=-t86;
buf[(22*33+t)*V+lane]=-t18;
buf[(23*33+t)*V+lane]=-t52;
buf[(24*33+t)*V+lane]=t62;
buf[(25*33+t)*V+lane]=t63;
buf[(26*33+t)*V+lane]=t59;
buf[(27*33+t)*V+lane]=t46;
buf[(28*33+t)*V+lane]=-t42;
buf[(29*33+t)*V+lane]=-t70;
buf[(30*33+t)*V+lane]=t81;
buf[(31*33+t)*V+lane]=-t49;
buf[(32*33+t)*V+lane]=-t50;
buf[(33*33+t)*V+lane]=-t43;
buf[(34*33+t)*V+lane]=t35;
buf[(35*33+t)*V+lane]=t64;
buf[(36*33+t)*V+lane]=-t56;
buf[(37*33+t)*V+lane]=t36;
buf[(38*33+t)*V+lane]=t58;
buf[(39*33+t)*V+lane]=t37;
buf[(40*33+t)*V+lane]=-t45;
buf[(41*33+t)*V+lane]=t53;
buf[(42*33+t)*V+lane]=t77;
buf[(43*33+t)*V+lane]=-t38;
buf[(44*33+t)*V+lane]=t78;
buf[(45*33+t)*V+lane]=t39;
buf[(46*33+t)*V+lane]=-t65;
buf[(47*33+t)*V+lane]=t73;
buf[(48*33+t)*V+lane]=t31;
buf[(49*33+t)*V+lane]=-t69;
buf[(50*33+t)*V+lane]=t57;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=buf[(t*33+0)*V+lane];
float t2=buf[(t*33+1)*V+lane];
float t3=buf[(t*33+2)*V+lane];
float t4=buf[(t*33+3)*V+lane];
float t5=buf[(t*33+4)*V+lane];
float t6=buf[(t*33+5)*V+lane];
float t7=buf[(t*33+6)*V+lane];
float t8=buf[(t*33+7)*V+lane];
float t9=buf[(t*33+8)*V+lane];
float t10=buf[(t*33+9)*V+lane];
float t11=buf[(t*33+10)*V+lane];
float t12=buf[(t*33+11)*V+lane];
float t13=buf[(t*33+12)*V+lane];
float t14=buf[(t*33+13)*V+lane];
float t15=buf[(t*33+14)*V+lane];
float t16=buf[(t*33+15)*V+lane];
float t17=buf[(t*33+16)*V+lane];
float t18=buf[(t*33+17)*V+lane];
float t19=buf[(t*33+18)*V+lane];
float t20=buf[(t*33+19)*V+lane];
float t21=buf[(t*33+20)*V+lane];
float t22=buf[(t*33+21)*V+lane];
float t23=buf[(t*33+22)*V+lane];
float t24=buf[(t*33+23)*V+lane];
float t25=buf[(t*33+24)*V+lane];
float t26=buf[(t*33+25)*V+lane];
float t27=buf[(t*33+26)*V+lane];
float t28=buf[(t*33+27)*V+lane];
float t29=buf[(t*33+28)*V+lane];
float t30=buf[(t*33+29)*V+lane];
float t31=buf[(t*33+30)*V+lane];
float t32=buf[(t*33+31)*V+lane];
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
Y[(t*51+0)*m*384+pos]=t88;
Y[(t*51+1)*m*384+pos]=-t67;
Y[(t*51+2)*m*384+pos]=-t68;
Y[(t*51+3)*m*384+pos]=-t15;
Y[(t*51+4)*m*384+pos]=t28;
Y[(t*51+5)*m*384+pos]=-t1;
Y[(t*51+6)*m*384+pos]=t61;
Y[(t*51+7)*m*384+pos]=-t48;
Y[(t*51+8)*m*384+pos]=-t80;
Y[(t*51+9)*m*384+pos]=t20;
Y[(t*51+10)*m*384+pos]=t29;
Y[(t*51+11)*m*384+pos]=t84;
Y[(t*51+12)*m*384+pos]=t72;
Y[(t*51+13)*m*384+pos]=t33;
Y[(t*51+14)*m*384+pos]=t76;
Y[(t*51+15)*m*384+pos]=t34;
Y[(t*51+16)*m*384+pos]=-t90;
Y[(t*51+17)*m*384+pos]=-t14;
Y[(t*51+18)*m*384+pos]=t82;
Y[(t*51+19)*m*384+pos]=-t74;
Y[(t*51+20)*m*384+pos]=t41;
Y[(t*51+21)*m*384+pos]=-t86;
Y[(t*51+22)*m*384+pos]=-t18;
Y[(t*51+23)*m*384+pos]=-t52;
Y[(t*51+24)*m*384+pos]=t62;
Y[(t*51+25)*m*384+pos]=t63;
Y[(t*51+26)*m*384+pos]=t59;
Y[(t*51+27)*m*384+pos]=t46;
Y[(t*51+28)*m*384+pos]=-t42;
Y[(t*51+29)*m*384+pos]=-t70;
Y[(t*51+30)*m*384+pos]=t81;
Y[(t*51+31)*m*384+pos]=-t49;
Y[(t*51+32)*m*384+pos]=-t50;
Y[(t*51+33)*m*384+pos]=-t43;
Y[(t*51+34)*m*384+pos]=t35;
Y[(t*51+35)*m*384+pos]=t64;
Y[(t*51+36)*m*384+pos]=-t56;
Y[(t*51+37)*m*384+pos]=t36;
Y[(t*51+38)*m*384+pos]=t58;
Y[(t*51+39)*m*384+pos]=t37;
Y[(t*51+40)*m*384+pos]=-t45;
Y[(t*51+41)*m*384+pos]=t53;
Y[(t*51+42)*m*384+pos]=t77;
Y[(t*51+43)*m*384+pos]=-t38;
Y[(t*51+44)*m*384+pos]=t78;
Y[(t*51+45)*m*384+pos]=t39;
Y[(t*51+46)*m*384+pos]=-t65;
Y[(t*51+47)*m*384+pos]=t73;
Y[(t*51+48)*m*384+pos]=t31;
Y[(t*51+49)*m*384+pos]=-t69;
Y[(t*51+50)*m*384+pos]=t57;
}
    }
}

template<int V,int T>
__global__ void transform3(const __half* __restrict__ X, float* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/88)%m,row=pos/(88*m),col=pos%88;
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=X[(0*51+t)*m*352+pos];
float t2=X[(1*51+t)*m*352+pos];
float t3=X[(2*51+t)*m*352+pos];
float t4=X[(3*51+t)*m*352+pos];
float t5=X[(4*51+t)*m*352+pos];
float t6=X[(5*51+t)*m*352+pos];
float t7=X[(6*51+t)*m*352+pos];
float t8=X[(7*51+t)*m*352+pos];
float t9=X[(8*51+t)*m*352+pos];
float t10=X[(9*51+t)*m*352+pos];
float t11=X[(10*51+t)*m*352+pos];
float t12=X[(11*51+t)*m*352+pos];
float t13=X[(12*51+t)*m*352+pos];
float t14=X[(13*51+t)*m*352+pos];
float t15=X[(14*51+t)*m*352+pos];
float t16=X[(15*51+t)*m*352+pos];
float t17=X[(16*51+t)*m*352+pos];
float t18=X[(17*51+t)*m*352+pos];
float t19=X[(18*51+t)*m*352+pos];
float t20=X[(19*51+t)*m*352+pos];
float t21=X[(20*51+t)*m*352+pos];
float t22=X[(21*51+t)*m*352+pos];
float t23=X[(22*51+t)*m*352+pos];
float t24=X[(23*51+t)*m*352+pos];
float t25=X[(24*51+t)*m*352+pos];
float t26=X[(25*51+t)*m*352+pos];
float t27=X[(26*51+t)*m*352+pos];
float t28=X[(27*51+t)*m*352+pos];
float t29=X[(28*51+t)*m*352+pos];
float t30=X[(29*51+t)*m*352+pos];
float t31=X[(30*51+t)*m*352+pos];
float t32=X[(31*51+t)*m*352+pos];
float t33=X[(32*51+t)*m*352+pos];
float t34=X[(33*51+t)*m*352+pos];
float t35=X[(34*51+t)*m*352+pos];
float t36=X[(35*51+t)*m*352+pos];
float t37=X[(36*51+t)*m*352+pos];
float t38=X[(37*51+t)*m*352+pos];
float t39=X[(38*51+t)*m*352+pos];
float t40=X[(39*51+t)*m*352+pos];
float t41=X[(40*51+t)*m*352+pos];
float t42=X[(41*51+t)*m*352+pos];
float t43=X[(42*51+t)*m*352+pos];
float t44=X[(43*51+t)*m*352+pos];
float t45=X[(44*51+t)*m*352+pos];
float t46=X[(45*51+t)*m*352+pos];
float t47=X[(46*51+t)*m*352+pos];
float t48=X[(47*51+t)*m*352+pos];
float t49=X[(48*51+t)*m*352+pos];
float t50=X[(49*51+t)*m*352+pos];
float t51=X[(50*51+t)*m*352+pos];
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
buf[(t*17+0)*V+lane]=t85;
buf[(t*17+1)*V+lane]=t88;
buf[(t*17+2)*V+lane]=t91;
buf[(t*17+3)*V+lane]=t93;
buf[(t*17+4)*V+lane]=t96;
buf[(t*17+5)*V+lane]=t100;
buf[(t*17+6)*V+lane]=t102;
buf[(t*17+7)*V+lane]=t104;
buf[(t*17+8)*V+lane]=t106;
buf[(t*17+9)*V+lane]=t108;
buf[(t*17+10)*V+lane]=t112;
buf[(t*17+11)*V+lane]=t116;
buf[(t*17+12)*V+lane]=t118;
buf[(t*17+13)*V+lane]=t120;
buf[(t*17+14)*V+lane]=t123;
buf[(t*17+15)*V+lane]=t125;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<16;t+=T/V){
{
float t1=buf[(0*17+t)*V+lane];
float t2=buf[(1*17+t)*V+lane];
float t3=buf[(2*17+t)*V+lane];
float t4=buf[(3*17+t)*V+lane];
float t5=buf[(4*17+t)*V+lane];
float t6=buf[(5*17+t)*V+lane];
float t7=buf[(6*17+t)*V+lane];
float t8=buf[(7*17+t)*V+lane];
float t9=buf[(8*17+t)*V+lane];
float t10=buf[(9*17+t)*V+lane];
float t11=buf[(10*17+t)*V+lane];
float t12=buf[(11*17+t)*V+lane];
float t13=buf[(12*17+t)*V+lane];
float t14=buf[(13*17+t)*V+lane];
float t15=buf[(14*17+t)*V+lane];
float t16=buf[(15*17+t)*V+lane];
float t17=buf[(16*17+t)*V+lane];
float t18=buf[(17*17+t)*V+lane];
float t19=buf[(18*17+t)*V+lane];
float t20=buf[(19*17+t)*V+lane];
float t21=buf[(20*17+t)*V+lane];
float t22=buf[(21*17+t)*V+lane];
float t23=buf[(22*17+t)*V+lane];
float t24=buf[(23*17+t)*V+lane];
float t25=buf[(24*17+t)*V+lane];
float t26=buf[(25*17+t)*V+lane];
float t27=buf[(26*17+t)*V+lane];
float t28=buf[(27*17+t)*V+lane];
float t29=buf[(28*17+t)*V+lane];
float t30=buf[(29*17+t)*V+lane];
float t31=buf[(30*17+t)*V+lane];
float t32=buf[(31*17+t)*V+lane];
float t33=buf[(32*17+t)*V+lane];
float t34=buf[(33*17+t)*V+lane];
float t35=buf[(34*17+t)*V+lane];
float t36=buf[(35*17+t)*V+lane];
float t37=buf[(36*17+t)*V+lane];
float t38=buf[(37*17+t)*V+lane];
float t39=buf[(38*17+t)*V+lane];
float t40=buf[(39*17+t)*V+lane];
float t41=buf[(40*17+t)*V+lane];
float t42=buf[(41*17+t)*V+lane];
float t43=buf[(42*17+t)*V+lane];
float t44=buf[(43*17+t)*V+lane];
float t45=buf[(44*17+t)*V+lane];
float t46=buf[(45*17+t)*V+lane];
float t47=buf[(46*17+t)*V+lane];
float t48=buf[(47*17+t)*V+lane];
float t49=buf[(48*17+t)*V+lane];
float t50=buf[(49*17+t)*V+lane];
float t51=buf[(50*17+t)*V+lane];
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
Y[(((t/2*8+0)*4+row)*m+g)*352+(t%2*2+0)*88+col]=t85;
Y[(((t/2*8+0)*4+row)*m+g)*352+(t%2*2+1)*88+col]=t88;
Y[(((t/2*8+1)*4+row)*m+g)*352+(t%2*2+0)*88+col]=t91;
Y[(((t/2*8+1)*4+row)*m+g)*352+(t%2*2+1)*88+col]=t93;
Y[(((t/2*8+2)*4+row)*m+g)*352+(t%2*2+0)*88+col]=t96;
Y[(((t/2*8+2)*4+row)*m+g)*352+(t%2*2+1)*88+col]=t100;
Y[(((t/2*8+3)*4+row)*m+g)*352+(t%2*2+0)*88+col]=t102;
Y[(((t/2*8+3)*4+row)*m+g)*352+(t%2*2+1)*88+col]=t104;
Y[(((t/2*8+4)*4+row)*m+g)*352+(t%2*2+0)*88+col]=t106;
Y[(((t/2*8+4)*4+row)*m+g)*352+(t%2*2+1)*88+col]=t108;
Y[(((t/2*8+5)*4+row)*m+g)*352+(t%2*2+0)*88+col]=t112;
Y[(((t/2*8+5)*4+row)*m+g)*352+(t%2*2+1)*88+col]=t116;
Y[(((t/2*8+6)*4+row)*m+g)*352+(t%2*2+0)*88+col]=t118;
Y[(((t/2*8+6)*4+row)*m+g)*352+(t%2*2+1)*88+col]=t120;
Y[(((t/2*8+7)*4+row)*m+g)*352+(t%2*2+0)*88+col]=t123;
Y[(((t/2*8+7)*4+row)*m+g)*352+(t%2*2+1)*88+col]=t125;
}
    }
}

template<int V,int T>
__global__ void transform4(const float* __restrict__ X, __half* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/40)%m,row=pos/(40*m),col=pos%40;
    for(int t=threadIdx.x/V;t<16;t+=T/V){
{
float t1=X[(((0*8+t/2)*4+row)*m+g)*160+(0*2+t%2)*40+col];
float t2=X[(((0*8+t/2)*4+row)*m+g)*160+(1*2+t%2)*40+col];
float t3=X[(((1*8+t/2)*4+row)*m+g)*160+(0*2+t%2)*40+col];
float t4=X[(((1*8+t/2)*4+row)*m+g)*160+(1*2+t%2)*40+col];
float t5=X[(((2*8+t/2)*4+row)*m+g)*160+(0*2+t%2)*40+col];
float t6=X[(((2*8+t/2)*4+row)*m+g)*160+(1*2+t%2)*40+col];
float t7=X[(((3*8+t/2)*4+row)*m+g)*160+(0*2+t%2)*40+col];
float t8=X[(((3*8+t/2)*4+row)*m+g)*160+(1*2+t%2)*40+col];
float t9=X[(((4*8+t/2)*4+row)*m+g)*160+(0*2+t%2)*40+col];
float t10=X[(((4*8+t/2)*4+row)*m+g)*160+(1*2+t%2)*40+col];
float t11=X[(((5*8+t/2)*4+row)*m+g)*160+(0*2+t%2)*40+col];
float t12=X[(((5*8+t/2)*4+row)*m+g)*160+(1*2+t%2)*40+col];
float t13=X[(((6*8+t/2)*4+row)*m+g)*160+(0*2+t%2)*40+col];
float t14=X[(((6*8+t/2)*4+row)*m+g)*160+(1*2+t%2)*40+col];
float t15=X[(((7*8+t/2)*4+row)*m+g)*160+(0*2+t%2)*40+col];
float t16=X[(((7*8+t/2)*4+row)*m+g)*160+(1*2+t%2)*40+col];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
buf[(0*17+t)*V+lane]=-t17;
buf[(1*17+t)*V+lane]=-t36;
buf[(2*17+t)*V+lane]=t43;
buf[(3*17+t)*V+lane]=t8;
buf[(4*17+t)*V+lane]=-t14;
buf[(5*17+t)*V+lane]=-t1;
buf[(6*17+t)*V+lane]=t44;
buf[(7*17+t)*V+lane]=t45;
buf[(8*17+t)*V+lane]=-t18;
buf[(9*17+t)*V+lane]=-t9;
buf[(10*17+t)*V+lane]=t37;
buf[(11*17+t)*V+lane]=-t7;
buf[(12*17+t)*V+lane]=t46;
buf[(13*17+t)*V+lane]=-t12;
buf[(14*17+t)*V+lane]=-t3;
buf[(15*17+t)*V+lane]=t19;
buf[(16*17+t)*V+lane]=t11;
buf[(17*17+t)*V+lane]=t47;
buf[(18*17+t)*V+lane]=t16;
buf[(19*17+t)*V+lane]=t38;
buf[(20*17+t)*V+lane]=t2;
buf[(21*17+t)*V+lane]=-t20;
buf[(22*17+t)*V+lane]=t48;
buf[(23*17+t)*V+lane]=t21;
buf[(24*17+t)*V+lane]=t49;
buf[(25*17+t)*V+lane]=t50;
buf[(26*17+t)*V+lane]=t22;
buf[(27*17+t)*V+lane]=t15;
buf[(28*17+t)*V+lane]=t41;
buf[(29*17+t)*V+lane]=-t23;
buf[(30*17+t)*V+lane]=t24;
buf[(31*17+t)*V+lane]=-t25;
buf[(32*17+t)*V+lane]=t26;
buf[(33*17+t)*V+lane]=-t39;
buf[(34*17+t)*V+lane]=-t27;
buf[(35*17+t)*V+lane]=t42;
buf[(36*17+t)*V+lane]=t51;
buf[(37*17+t)*V+lane]=t29;
buf[(38*17+t)*V+lane]=-t30;
buf[(39*17+t)*V+lane]=-t31;
buf[(40*17+t)*V+lane]=-t32;
buf[(41*17+t)*V+lane]=t33;
buf[(42*17+t)*V+lane]=t52;
buf[(43*17+t)*V+lane]=t34;
buf[(44*17+t)*V+lane]=t6;
buf[(45*17+t)*V+lane]=t28;
buf[(46*17+t)*V+lane]=t53;
buf[(47*17+t)*V+lane]=t40;
buf[(48*17+t)*V+lane]=t54;
buf[(49*17+t)*V+lane]=t55;
buf[(50*17+t)*V+lane]=t35;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=buf[(t*17+0)*V+lane];
float t2=buf[(t*17+1)*V+lane];
float t3=buf[(t*17+2)*V+lane];
float t4=buf[(t*17+3)*V+lane];
float t5=buf[(t*17+4)*V+lane];
float t6=buf[(t*17+5)*V+lane];
float t7=buf[(t*17+6)*V+lane];
float t8=buf[(t*17+7)*V+lane];
float t9=buf[(t*17+8)*V+lane];
float t10=buf[(t*17+9)*V+lane];
float t11=buf[(t*17+10)*V+lane];
float t12=buf[(t*17+11)*V+lane];
float t13=buf[(t*17+12)*V+lane];
float t14=buf[(t*17+13)*V+lane];
float t15=buf[(t*17+14)*V+lane];
float t16=buf[(t*17+15)*V+lane];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
Y[(t*51+0)*m*160+pos]=-t17;
Y[(t*51+1)*m*160+pos]=-t36;
Y[(t*51+2)*m*160+pos]=t43;
Y[(t*51+3)*m*160+pos]=t8;
Y[(t*51+4)*m*160+pos]=-t14;
Y[(t*51+5)*m*160+pos]=-t1;
Y[(t*51+6)*m*160+pos]=t44;
Y[(t*51+7)*m*160+pos]=t45;
Y[(t*51+8)*m*160+pos]=-t18;
Y[(t*51+9)*m*160+pos]=-t9;
Y[(t*51+10)*m*160+pos]=t37;
Y[(t*51+11)*m*160+pos]=-t7;
Y[(t*51+12)*m*160+pos]=t46;
Y[(t*51+13)*m*160+pos]=-t12;
Y[(t*51+14)*m*160+pos]=-t3;
Y[(t*51+15)*m*160+pos]=t19;
Y[(t*51+16)*m*160+pos]=t11;
Y[(t*51+17)*m*160+pos]=t47;
Y[(t*51+18)*m*160+pos]=t16;
Y[(t*51+19)*m*160+pos]=t38;
Y[(t*51+20)*m*160+pos]=t2;
Y[(t*51+21)*m*160+pos]=-t20;
Y[(t*51+22)*m*160+pos]=t48;
Y[(t*51+23)*m*160+pos]=t21;
Y[(t*51+24)*m*160+pos]=t49;
Y[(t*51+25)*m*160+pos]=t50;
Y[(t*51+26)*m*160+pos]=t22;
Y[(t*51+27)*m*160+pos]=t15;
Y[(t*51+28)*m*160+pos]=t41;
Y[(t*51+29)*m*160+pos]=-t23;
Y[(t*51+30)*m*160+pos]=t24;
Y[(t*51+31)*m*160+pos]=-t25;
Y[(t*51+32)*m*160+pos]=t26;
Y[(t*51+33)*m*160+pos]=-t39;
Y[(t*51+34)*m*160+pos]=-t27;
Y[(t*51+35)*m*160+pos]=t42;
Y[(t*51+36)*m*160+pos]=t51;
Y[(t*51+37)*m*160+pos]=t29;
Y[(t*51+38)*m*160+pos]=-t30;
Y[(t*51+39)*m*160+pos]=-t31;
Y[(t*51+40)*m*160+pos]=-t32;
Y[(t*51+41)*m*160+pos]=t33;
Y[(t*51+42)*m*160+pos]=t52;
Y[(t*51+43)*m*160+pos]=t34;
Y[(t*51+44)*m*160+pos]=t6;
Y[(t*51+45)*m*160+pos]=t28;
Y[(t*51+46)*m*160+pos]=t53;
Y[(t*51+47)*m*160+pos]=t40;
Y[(t*51+48)*m*160+pos]=t54;
Y[(t*51+49)*m*160+pos]=t55;
Y[(t*51+50)*m*160+pos]=t35;
}
    }
}

template<int V,int T>
__global__ void transform5(const __half* __restrict__ X, float* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/40)%m,row=pos/(40*m),col=pos%40;
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=X[(0*51+t)*m*160+pos];
float t2=X[(1*51+t)*m*160+pos];
float t3=X[(2*51+t)*m*160+pos];
float t4=X[(3*51+t)*m*160+pos];
float t5=X[(4*51+t)*m*160+pos];
float t6=X[(5*51+t)*m*160+pos];
float t7=X[(6*51+t)*m*160+pos];
float t8=X[(7*51+t)*m*160+pos];
float t9=X[(8*51+t)*m*160+pos];
float t10=X[(9*51+t)*m*160+pos];
float t11=X[(10*51+t)*m*160+pos];
float t12=X[(11*51+t)*m*160+pos];
float t13=X[(12*51+t)*m*160+pos];
float t14=X[(13*51+t)*m*160+pos];
float t15=X[(14*51+t)*m*160+pos];
float t16=X[(15*51+t)*m*160+pos];
float t17=X[(16*51+t)*m*160+pos];
float t18=X[(17*51+t)*m*160+pos];
float t19=X[(18*51+t)*m*160+pos];
float t20=X[(19*51+t)*m*160+pos];
float t21=X[(20*51+t)*m*160+pos];
float t22=X[(21*51+t)*m*160+pos];
float t23=X[(22*51+t)*m*160+pos];
float t24=X[(23*51+t)*m*160+pos];
float t25=X[(24*51+t)*m*160+pos];
float t26=X[(25*51+t)*m*160+pos];
float t27=X[(26*51+t)*m*160+pos];
float t28=X[(27*51+t)*m*160+pos];
float t29=X[(28*51+t)*m*160+pos];
float t30=X[(29*51+t)*m*160+pos];
float t31=X[(30*51+t)*m*160+pos];
float t32=X[(31*51+t)*m*160+pos];
float t33=X[(32*51+t)*m*160+pos];
float t34=X[(33*51+t)*m*160+pos];
float t35=X[(34*51+t)*m*160+pos];
float t36=X[(35*51+t)*m*160+pos];
float t37=X[(36*51+t)*m*160+pos];
float t38=X[(37*51+t)*m*160+pos];
float t39=X[(38*51+t)*m*160+pos];
float t40=X[(39*51+t)*m*160+pos];
float t41=X[(40*51+t)*m*160+pos];
float t42=X[(41*51+t)*m*160+pos];
float t43=X[(42*51+t)*m*160+pos];
float t44=X[(43*51+t)*m*160+pos];
float t45=X[(44*51+t)*m*160+pos];
float t46=X[(45*51+t)*m*160+pos];
float t47=X[(46*51+t)*m*160+pos];
float t48=X[(47*51+t)*m*160+pos];
float t49=X[(48*51+t)*m*160+pos];
float t50=X[(49*51+t)*m*160+pos];
float t51=X[(50*51+t)*m*160+pos];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
buf[(t*33+0)*V+lane]=t98;
buf[(t*33+1)*V+lane]=t90;
buf[(t*33+2)*V+lane]=t99;
buf[(t*33+3)*V+lane]=t71;
buf[(t*33+4)*V+lane]=t101;
buf[(t*33+5)*V+lane]=t102;
buf[(t*33+6)*V+lane]=t103;
buf[(t*33+7)*V+lane]=t104;
buf[(t*33+8)*V+lane]=t105;
buf[(t*33+9)*V+lane]=t106;
buf[(t*33+10)*V+lane]=t107;
buf[(t*33+11)*V+lane]=t65;
buf[(t*33+12)*V+lane]=t109;
buf[(t*33+13)*V+lane]=t112;
buf[(t*33+14)*V+lane]=t113;
buf[(t*33+15)*V+lane]=t66;
buf[(t*33+16)*V+lane]=t114;
buf[(t*33+17)*V+lane]=t116;
buf[(t*33+18)*V+lane]=t117;
buf[(t*33+19)*V+lane]=t119;
buf[(t*33+20)*V+lane]=t63;
buf[(t*33+21)*V+lane]=t75;
buf[(t*33+22)*V+lane]=t120;
buf[(t*33+23)*V+lane]=t121;
buf[(t*33+24)*V+lane]=t122;
buf[(t*33+25)*V+lane]=-t79;
buf[(t*33+26)*V+lane]=t86;
buf[(t*33+27)*V+lane]=t123;
buf[(t*33+28)*V+lane]=t124;
buf[(t*33+29)*V+lane]=t125;
buf[(t*33+30)*V+lane]=t127;
buf[(t*33+31)*V+lane]=t128;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<32;t+=T/V){
{
float t1=buf[(0*33+t)*V+lane];
float t2=buf[(1*33+t)*V+lane];
float t3=buf[(2*33+t)*V+lane];
float t4=buf[(3*33+t)*V+lane];
float t5=buf[(4*33+t)*V+lane];
float t6=buf[(5*33+t)*V+lane];
float t7=buf[(6*33+t)*V+lane];
float t8=buf[(7*33+t)*V+lane];
float t9=buf[(8*33+t)*V+lane];
float t10=buf[(9*33+t)*V+lane];
float t11=buf[(10*33+t)*V+lane];
float t12=buf[(11*33+t)*V+lane];
float t13=buf[(12*33+t)*V+lane];
float t14=buf[(13*33+t)*V+lane];
float t15=buf[(14*33+t)*V+lane];
float t16=buf[(15*33+t)*V+lane];
float t17=buf[(16*33+t)*V+lane];
float t18=buf[(17*33+t)*V+lane];
float t19=buf[(18*33+t)*V+lane];
float t20=buf[(19*33+t)*V+lane];
float t21=buf[(20*33+t)*V+lane];
float t22=buf[(21*33+t)*V+lane];
float t23=buf[(22*33+t)*V+lane];
float t24=buf[(23*33+t)*V+lane];
float t25=buf[(24*33+t)*V+lane];
float t26=buf[(25*33+t)*V+lane];
float t27=buf[(26*33+t)*V+lane];
float t28=buf[(27*33+t)*V+lane];
float t29=buf[(28*33+t)*V+lane];
float t30=buf[(29*33+t)*V+lane];
float t31=buf[(30*33+t)*V+lane];
float t32=buf[(31*33+t)*V+lane];
float t33=buf[(32*33+t)*V+lane];
float t34=buf[(33*33+t)*V+lane];
float t35=buf[(34*33+t)*V+lane];
float t36=buf[(35*33+t)*V+lane];
float t37=buf[(36*33+t)*V+lane];
float t38=buf[(37*33+t)*V+lane];
float t39=buf[(38*33+t)*V+lane];
float t40=buf[(39*33+t)*V+lane];
float t41=buf[(40*33+t)*V+lane];
float t42=buf[(41*33+t)*V+lane];
float t43=buf[(42*33+t)*V+lane];
float t44=buf[(43*33+t)*V+lane];
float t45=buf[(44*33+t)*V+lane];
float t46=buf[(45*33+t)*V+lane];
float t47=buf[(46*33+t)*V+lane];
float t48=buf[(47*33+t)*V+lane];
float t49=buf[(48*33+t)*V+lane];
float t50=buf[(49*33+t)*V+lane];
float t51=buf[(50*33+t)*V+lane];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
Y[(((t/4*8+0)*4+row)*m+g)*640+(t%4*4+0)*40+col]=t98;
Y[(((t/4*8+0)*4+row)*m+g)*640+(t%4*4+1)*40+col]=t90;
Y[(((t/4*8+0)*4+row)*m+g)*640+(t%4*4+2)*40+col]=t99;
Y[(((t/4*8+0)*4+row)*m+g)*640+(t%4*4+3)*40+col]=t71;
Y[(((t/4*8+1)*4+row)*m+g)*640+(t%4*4+0)*40+col]=t101;
Y[(((t/4*8+1)*4+row)*m+g)*640+(t%4*4+1)*40+col]=t102;
Y[(((t/4*8+1)*4+row)*m+g)*640+(t%4*4+2)*40+col]=t103;
Y[(((t/4*8+1)*4+row)*m+g)*640+(t%4*4+3)*40+col]=t104;
Y[(((t/4*8+2)*4+row)*m+g)*640+(t%4*4+0)*40+col]=t105;
Y[(((t/4*8+2)*4+row)*m+g)*640+(t%4*4+1)*40+col]=t106;
Y[(((t/4*8+2)*4+row)*m+g)*640+(t%4*4+2)*40+col]=t107;
Y[(((t/4*8+2)*4+row)*m+g)*640+(t%4*4+3)*40+col]=t65;
Y[(((t/4*8+3)*4+row)*m+g)*640+(t%4*4+0)*40+col]=t109;
Y[(((t/4*8+3)*4+row)*m+g)*640+(t%4*4+1)*40+col]=t112;
Y[(((t/4*8+3)*4+row)*m+g)*640+(t%4*4+2)*40+col]=t113;
Y[(((t/4*8+3)*4+row)*m+g)*640+(t%4*4+3)*40+col]=t66;
Y[(((t/4*8+4)*4+row)*m+g)*640+(t%4*4+0)*40+col]=t114;
Y[(((t/4*8+4)*4+row)*m+g)*640+(t%4*4+1)*40+col]=t116;
Y[(((t/4*8+4)*4+row)*m+g)*640+(t%4*4+2)*40+col]=t117;
Y[(((t/4*8+4)*4+row)*m+g)*640+(t%4*4+3)*40+col]=t119;
Y[(((t/4*8+5)*4+row)*m+g)*640+(t%4*4+0)*40+col]=t63;
Y[(((t/4*8+5)*4+row)*m+g)*640+(t%4*4+1)*40+col]=t75;
Y[(((t/4*8+5)*4+row)*m+g)*640+(t%4*4+2)*40+col]=t120;
Y[(((t/4*8+5)*4+row)*m+g)*640+(t%4*4+3)*40+col]=t121;
Y[(((t/4*8+6)*4+row)*m+g)*640+(t%4*4+0)*40+col]=t122;
Y[(((t/4*8+6)*4+row)*m+g)*640+(t%4*4+1)*40+col]=-t79;
Y[(((t/4*8+6)*4+row)*m+g)*640+(t%4*4+2)*40+col]=t86;
Y[(((t/4*8+6)*4+row)*m+g)*640+(t%4*4+3)*40+col]=t123;
Y[(((t/4*8+7)*4+row)*m+g)*640+(t%4*4+0)*40+col]=t124;
Y[(((t/4*8+7)*4+row)*m+g)*640+(t%4*4+1)*40+col]=t125;
Y[(((t/4*8+7)*4+row)*m+g)*640+(t%4*4+2)*40+col]=t127;
Y[(((t/4*8+7)*4+row)*m+g)*640+(t%4*4+3)*40+col]=t128;
}
    }
}

template<int V,int T>
__global__ void transform6(const float* __restrict__ X, __half* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/32)%m,row=pos/(32*m),col=pos%32;
    for(int t=threadIdx.x/V;t<16;t+=T/V){
{
float t1=X[(((0*8+t/2)*4+row)*m+g)*128+(0*2+t%2)*32+col];
float t2=X[(((0*8+t/2)*4+row)*m+g)*128+(1*2+t%2)*32+col];
float t3=X[(((1*8+t/2)*4+row)*m+g)*128+(0*2+t%2)*32+col];
float t4=X[(((1*8+t/2)*4+row)*m+g)*128+(1*2+t%2)*32+col];
float t5=X[(((2*8+t/2)*4+row)*m+g)*128+(0*2+t%2)*32+col];
float t6=X[(((2*8+t/2)*4+row)*m+g)*128+(1*2+t%2)*32+col];
float t7=X[(((3*8+t/2)*4+row)*m+g)*128+(0*2+t%2)*32+col];
float t8=X[(((3*8+t/2)*4+row)*m+g)*128+(1*2+t%2)*32+col];
float t9=X[(((4*8+t/2)*4+row)*m+g)*128+(0*2+t%2)*32+col];
float t10=X[(((4*8+t/2)*4+row)*m+g)*128+(1*2+t%2)*32+col];
float t11=X[(((5*8+t/2)*4+row)*m+g)*128+(0*2+t%2)*32+col];
float t12=X[(((5*8+t/2)*4+row)*m+g)*128+(1*2+t%2)*32+col];
float t13=X[(((6*8+t/2)*4+row)*m+g)*128+(0*2+t%2)*32+col];
float t14=X[(((6*8+t/2)*4+row)*m+g)*128+(1*2+t%2)*32+col];
float t15=X[(((7*8+t/2)*4+row)*m+g)*128+(0*2+t%2)*32+col];
float t16=X[(((7*8+t/2)*4+row)*m+g)*128+(1*2+t%2)*32+col];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
buf[(0*17+t)*V+lane]=-t17;
buf[(1*17+t)*V+lane]=-t36;
buf[(2*17+t)*V+lane]=t43;
buf[(3*17+t)*V+lane]=t8;
buf[(4*17+t)*V+lane]=-t14;
buf[(5*17+t)*V+lane]=-t1;
buf[(6*17+t)*V+lane]=t44;
buf[(7*17+t)*V+lane]=t45;
buf[(8*17+t)*V+lane]=-t18;
buf[(9*17+t)*V+lane]=-t9;
buf[(10*17+t)*V+lane]=t37;
buf[(11*17+t)*V+lane]=-t7;
buf[(12*17+t)*V+lane]=t46;
buf[(13*17+t)*V+lane]=-t12;
buf[(14*17+t)*V+lane]=-t3;
buf[(15*17+t)*V+lane]=t19;
buf[(16*17+t)*V+lane]=t11;
buf[(17*17+t)*V+lane]=t47;
buf[(18*17+t)*V+lane]=t16;
buf[(19*17+t)*V+lane]=t38;
buf[(20*17+t)*V+lane]=t2;
buf[(21*17+t)*V+lane]=-t20;
buf[(22*17+t)*V+lane]=t48;
buf[(23*17+t)*V+lane]=t21;
buf[(24*17+t)*V+lane]=t49;
buf[(25*17+t)*V+lane]=t50;
buf[(26*17+t)*V+lane]=t22;
buf[(27*17+t)*V+lane]=t15;
buf[(28*17+t)*V+lane]=t41;
buf[(29*17+t)*V+lane]=-t23;
buf[(30*17+t)*V+lane]=t24;
buf[(31*17+t)*V+lane]=-t25;
buf[(32*17+t)*V+lane]=t26;
buf[(33*17+t)*V+lane]=-t39;
buf[(34*17+t)*V+lane]=-t27;
buf[(35*17+t)*V+lane]=t42;
buf[(36*17+t)*V+lane]=t51;
buf[(37*17+t)*V+lane]=t29;
buf[(38*17+t)*V+lane]=-t30;
buf[(39*17+t)*V+lane]=-t31;
buf[(40*17+t)*V+lane]=-t32;
buf[(41*17+t)*V+lane]=t33;
buf[(42*17+t)*V+lane]=t52;
buf[(43*17+t)*V+lane]=t34;
buf[(44*17+t)*V+lane]=t6;
buf[(45*17+t)*V+lane]=t28;
buf[(46*17+t)*V+lane]=t53;
buf[(47*17+t)*V+lane]=t40;
buf[(48*17+t)*V+lane]=t54;
buf[(49*17+t)*V+lane]=t55;
buf[(50*17+t)*V+lane]=t35;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=buf[(t*17+0)*V+lane];
float t2=buf[(t*17+1)*V+lane];
float t3=buf[(t*17+2)*V+lane];
float t4=buf[(t*17+3)*V+lane];
float t5=buf[(t*17+4)*V+lane];
float t6=buf[(t*17+5)*V+lane];
float t7=buf[(t*17+6)*V+lane];
float t8=buf[(t*17+7)*V+lane];
float t9=buf[(t*17+8)*V+lane];
float t10=buf[(t*17+9)*V+lane];
float t11=buf[(t*17+10)*V+lane];
float t12=buf[(t*17+11)*V+lane];
float t13=buf[(t*17+12)*V+lane];
float t14=buf[(t*17+13)*V+lane];
float t15=buf[(t*17+14)*V+lane];
float t16=buf[(t*17+15)*V+lane];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
Y[(t*51+0)*m*128+pos]=-t17;
Y[(t*51+1)*m*128+pos]=-t36;
Y[(t*51+2)*m*128+pos]=t43;
Y[(t*51+3)*m*128+pos]=t8;
Y[(t*51+4)*m*128+pos]=-t14;
Y[(t*51+5)*m*128+pos]=-t1;
Y[(t*51+6)*m*128+pos]=t44;
Y[(t*51+7)*m*128+pos]=t45;
Y[(t*51+8)*m*128+pos]=-t18;
Y[(t*51+9)*m*128+pos]=-t9;
Y[(t*51+10)*m*128+pos]=t37;
Y[(t*51+11)*m*128+pos]=-t7;
Y[(t*51+12)*m*128+pos]=t46;
Y[(t*51+13)*m*128+pos]=-t12;
Y[(t*51+14)*m*128+pos]=-t3;
Y[(t*51+15)*m*128+pos]=t19;
Y[(t*51+16)*m*128+pos]=t11;
Y[(t*51+17)*m*128+pos]=t47;
Y[(t*51+18)*m*128+pos]=t16;
Y[(t*51+19)*m*128+pos]=t38;
Y[(t*51+20)*m*128+pos]=t2;
Y[(t*51+21)*m*128+pos]=-t20;
Y[(t*51+22)*m*128+pos]=t48;
Y[(t*51+23)*m*128+pos]=t21;
Y[(t*51+24)*m*128+pos]=t49;
Y[(t*51+25)*m*128+pos]=t50;
Y[(t*51+26)*m*128+pos]=t22;
Y[(t*51+27)*m*128+pos]=t15;
Y[(t*51+28)*m*128+pos]=t41;
Y[(t*51+29)*m*128+pos]=-t23;
Y[(t*51+30)*m*128+pos]=t24;
Y[(t*51+31)*m*128+pos]=-t25;
Y[(t*51+32)*m*128+pos]=t26;
Y[(t*51+33)*m*128+pos]=-t39;
Y[(t*51+34)*m*128+pos]=-t27;
Y[(t*51+35)*m*128+pos]=t42;
Y[(t*51+36)*m*128+pos]=t51;
Y[(t*51+37)*m*128+pos]=t29;
Y[(t*51+38)*m*128+pos]=-t30;
Y[(t*51+39)*m*128+pos]=-t31;
Y[(t*51+40)*m*128+pos]=-t32;
Y[(t*51+41)*m*128+pos]=t33;
Y[(t*51+42)*m*128+pos]=t52;
Y[(t*51+43)*m*128+pos]=t34;
Y[(t*51+44)*m*128+pos]=t6;
Y[(t*51+45)*m*128+pos]=t28;
Y[(t*51+46)*m*128+pos]=t53;
Y[(t*51+47)*m*128+pos]=t40;
Y[(t*51+48)*m*128+pos]=t54;
Y[(t*51+49)*m*128+pos]=t55;
Y[(t*51+50)*m*128+pos]=t35;
}
    }
}

template<int V,int T>
__global__ void transform7(const __half* __restrict__ X, float* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/32)%m,row=pos/(32*m),col=pos%32;
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=X[(0*51+t)*m*128+pos];
float t2=X[(1*51+t)*m*128+pos];
float t3=X[(2*51+t)*m*128+pos];
float t4=X[(3*51+t)*m*128+pos];
float t5=X[(4*51+t)*m*128+pos];
float t6=X[(5*51+t)*m*128+pos];
float t7=X[(6*51+t)*m*128+pos];
float t8=X[(7*51+t)*m*128+pos];
float t9=X[(8*51+t)*m*128+pos];
float t10=X[(9*51+t)*m*128+pos];
float t11=X[(10*51+t)*m*128+pos];
float t12=X[(11*51+t)*m*128+pos];
float t13=X[(12*51+t)*m*128+pos];
float t14=X[(13*51+t)*m*128+pos];
float t15=X[(14*51+t)*m*128+pos];
float t16=X[(15*51+t)*m*128+pos];
float t17=X[(16*51+t)*m*128+pos];
float t18=X[(17*51+t)*m*128+pos];
float t19=X[(18*51+t)*m*128+pos];
float t20=X[(19*51+t)*m*128+pos];
float t21=X[(20*51+t)*m*128+pos];
float t22=X[(21*51+t)*m*128+pos];
float t23=X[(22*51+t)*m*128+pos];
float t24=X[(23*51+t)*m*128+pos];
float t25=X[(24*51+t)*m*128+pos];
float t26=X[(25*51+t)*m*128+pos];
float t27=X[(26*51+t)*m*128+pos];
float t28=X[(27*51+t)*m*128+pos];
float t29=X[(28*51+t)*m*128+pos];
float t30=X[(29*51+t)*m*128+pos];
float t31=X[(30*51+t)*m*128+pos];
float t32=X[(31*51+t)*m*128+pos];
float t33=X[(32*51+t)*m*128+pos];
float t34=X[(33*51+t)*m*128+pos];
float t35=X[(34*51+t)*m*128+pos];
float t36=X[(35*51+t)*m*128+pos];
float t37=X[(36*51+t)*m*128+pos];
float t38=X[(37*51+t)*m*128+pos];
float t39=X[(38*51+t)*m*128+pos];
float t40=X[(39*51+t)*m*128+pos];
float t41=X[(40*51+t)*m*128+pos];
float t42=X[(41*51+t)*m*128+pos];
float t43=X[(42*51+t)*m*128+pos];
float t44=X[(43*51+t)*m*128+pos];
float t45=X[(44*51+t)*m*128+pos];
float t46=X[(45*51+t)*m*128+pos];
float t47=X[(46*51+t)*m*128+pos];
float t48=X[(47*51+t)*m*128+pos];
float t49=X[(48*51+t)*m*128+pos];
float t50=X[(49*51+t)*m*128+pos];
float t51=X[(50*51+t)*m*128+pos];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
buf[(t*33+0)*V+lane]=t98;
buf[(t*33+1)*V+lane]=t90;
buf[(t*33+2)*V+lane]=t99;
buf[(t*33+3)*V+lane]=t71;
buf[(t*33+4)*V+lane]=t101;
buf[(t*33+5)*V+lane]=t102;
buf[(t*33+6)*V+lane]=t103;
buf[(t*33+7)*V+lane]=t104;
buf[(t*33+8)*V+lane]=t105;
buf[(t*33+9)*V+lane]=t106;
buf[(t*33+10)*V+lane]=t107;
buf[(t*33+11)*V+lane]=t65;
buf[(t*33+12)*V+lane]=t109;
buf[(t*33+13)*V+lane]=t112;
buf[(t*33+14)*V+lane]=t113;
buf[(t*33+15)*V+lane]=t66;
buf[(t*33+16)*V+lane]=t114;
buf[(t*33+17)*V+lane]=t116;
buf[(t*33+18)*V+lane]=t117;
buf[(t*33+19)*V+lane]=t119;
buf[(t*33+20)*V+lane]=t63;
buf[(t*33+21)*V+lane]=t75;
buf[(t*33+22)*V+lane]=t120;
buf[(t*33+23)*V+lane]=t121;
buf[(t*33+24)*V+lane]=t122;
buf[(t*33+25)*V+lane]=-t79;
buf[(t*33+26)*V+lane]=t86;
buf[(t*33+27)*V+lane]=t123;
buf[(t*33+28)*V+lane]=t124;
buf[(t*33+29)*V+lane]=t125;
buf[(t*33+30)*V+lane]=t127;
buf[(t*33+31)*V+lane]=t128;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<32;t+=T/V){
{
float t1=buf[(0*33+t)*V+lane];
float t2=buf[(1*33+t)*V+lane];
float t3=buf[(2*33+t)*V+lane];
float t4=buf[(3*33+t)*V+lane];
float t5=buf[(4*33+t)*V+lane];
float t6=buf[(5*33+t)*V+lane];
float t7=buf[(6*33+t)*V+lane];
float t8=buf[(7*33+t)*V+lane];
float t9=buf[(8*33+t)*V+lane];
float t10=buf[(9*33+t)*V+lane];
float t11=buf[(10*33+t)*V+lane];
float t12=buf[(11*33+t)*V+lane];
float t13=buf[(12*33+t)*V+lane];
float t14=buf[(13*33+t)*V+lane];
float t15=buf[(14*33+t)*V+lane];
float t16=buf[(15*33+t)*V+lane];
float t17=buf[(16*33+t)*V+lane];
float t18=buf[(17*33+t)*V+lane];
float t19=buf[(18*33+t)*V+lane];
float t20=buf[(19*33+t)*V+lane];
float t21=buf[(20*33+t)*V+lane];
float t22=buf[(21*33+t)*V+lane];
float t23=buf[(22*33+t)*V+lane];
float t24=buf[(23*33+t)*V+lane];
float t25=buf[(24*33+t)*V+lane];
float t26=buf[(25*33+t)*V+lane];
float t27=buf[(26*33+t)*V+lane];
float t28=buf[(27*33+t)*V+lane];
float t29=buf[(28*33+t)*V+lane];
float t30=buf[(29*33+t)*V+lane];
float t31=buf[(30*33+t)*V+lane];
float t32=buf[(31*33+t)*V+lane];
float t33=buf[(32*33+t)*V+lane];
float t34=buf[(33*33+t)*V+lane];
float t35=buf[(34*33+t)*V+lane];
float t36=buf[(35*33+t)*V+lane];
float t37=buf[(36*33+t)*V+lane];
float t38=buf[(37*33+t)*V+lane];
float t39=buf[(38*33+t)*V+lane];
float t40=buf[(39*33+t)*V+lane];
float t41=buf[(40*33+t)*V+lane];
float t42=buf[(41*33+t)*V+lane];
float t43=buf[(42*33+t)*V+lane];
float t44=buf[(43*33+t)*V+lane];
float t45=buf[(44*33+t)*V+lane];
float t46=buf[(45*33+t)*V+lane];
float t47=buf[(46*33+t)*V+lane];
float t48=buf[(47*33+t)*V+lane];
float t49=buf[(48*33+t)*V+lane];
float t50=buf[(49*33+t)*V+lane];
float t51=buf[(50*33+t)*V+lane];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
Y[(((t/4*8+0)*4+row)*m+g)*512+(t%4*4+0)*32+col]=t98;
Y[(((t/4*8+0)*4+row)*m+g)*512+(t%4*4+1)*32+col]=t90;
Y[(((t/4*8+0)*4+row)*m+g)*512+(t%4*4+2)*32+col]=t99;
Y[(((t/4*8+0)*4+row)*m+g)*512+(t%4*4+3)*32+col]=t71;
Y[(((t/4*8+1)*4+row)*m+g)*512+(t%4*4+0)*32+col]=t101;
Y[(((t/4*8+1)*4+row)*m+g)*512+(t%4*4+1)*32+col]=t102;
Y[(((t/4*8+1)*4+row)*m+g)*512+(t%4*4+2)*32+col]=t103;
Y[(((t/4*8+1)*4+row)*m+g)*512+(t%4*4+3)*32+col]=t104;
Y[(((t/4*8+2)*4+row)*m+g)*512+(t%4*4+0)*32+col]=t105;
Y[(((t/4*8+2)*4+row)*m+g)*512+(t%4*4+1)*32+col]=t106;
Y[(((t/4*8+2)*4+row)*m+g)*512+(t%4*4+2)*32+col]=t107;
Y[(((t/4*8+2)*4+row)*m+g)*512+(t%4*4+3)*32+col]=t65;
Y[(((t/4*8+3)*4+row)*m+g)*512+(t%4*4+0)*32+col]=t109;
Y[(((t/4*8+3)*4+row)*m+g)*512+(t%4*4+1)*32+col]=t112;
Y[(((t/4*8+3)*4+row)*m+g)*512+(t%4*4+2)*32+col]=t113;
Y[(((t/4*8+3)*4+row)*m+g)*512+(t%4*4+3)*32+col]=t66;
Y[(((t/4*8+4)*4+row)*m+g)*512+(t%4*4+0)*32+col]=t114;
Y[(((t/4*8+4)*4+row)*m+g)*512+(t%4*4+1)*32+col]=t116;
Y[(((t/4*8+4)*4+row)*m+g)*512+(t%4*4+2)*32+col]=t117;
Y[(((t/4*8+4)*4+row)*m+g)*512+(t%4*4+3)*32+col]=t119;
Y[(((t/4*8+5)*4+row)*m+g)*512+(t%4*4+0)*32+col]=t63;
Y[(((t/4*8+5)*4+row)*m+g)*512+(t%4*4+1)*32+col]=t75;
Y[(((t/4*8+5)*4+row)*m+g)*512+(t%4*4+2)*32+col]=t120;
Y[(((t/4*8+5)*4+row)*m+g)*512+(t%4*4+3)*32+col]=t121;
Y[(((t/4*8+6)*4+row)*m+g)*512+(t%4*4+0)*32+col]=t122;
Y[(((t/4*8+6)*4+row)*m+g)*512+(t%4*4+1)*32+col]=-t79;
Y[(((t/4*8+6)*4+row)*m+g)*512+(t%4*4+2)*32+col]=t86;
Y[(((t/4*8+6)*4+row)*m+g)*512+(t%4*4+3)*32+col]=t123;
Y[(((t/4*8+7)*4+row)*m+g)*512+(t%4*4+0)*32+col]=t124;
Y[(((t/4*8+7)*4+row)*m+g)*512+(t%4*4+1)*32+col]=t125;
Y[(((t/4*8+7)*4+row)*m+g)*512+(t%4*4+2)*32+col]=t127;
Y[(((t/4*8+7)*4+row)*m+g)*512+(t%4*4+3)*32+col]=t128;
}
    }
}
extern "C" int run418(void*x,void*y,int m,int i,int opt,cudaStream_t st){
if(i==0&&opt==0){static int rc=cudaFuncSetAttribute(transform0<8,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(rc)return rc;transform0<8,256><<<m*44,256,27744,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==1){static int rc=cudaFuncSetAttribute(transform0<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(rc)return rc;transform0<16,256><<<m*22,256,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==2){static int rc=cudaFuncSetAttribute(transform0<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(rc)return rc;transform0<16,512><<<m*22,512,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==3){static int rc=cudaFuncSetAttribute(transform0<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(rc)return rc;transform0<32,512><<<m*11,512,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==1&&opt==0){static int rc=cudaFuncSetAttribute(transform1<8,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(rc)return rc;transform1<8,256><<<m*48,256,53856,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==1){static int rc=cudaFuncSetAttribute(transform1<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(rc)return rc;transform1<16,256><<<m*24,256,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==2){static int rc=cudaFuncSetAttribute(transform1<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(rc)return rc;transform1<16,512><<<m*24,512,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==3){static int rc=cudaFuncSetAttribute(transform1<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(rc)return rc;transform1<32,512><<<m*12,512,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==2&&opt==0){static int rc=cudaFuncSetAttribute(transform2<8,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(rc)return rc;transform2<8,256><<<m*48,256,53856,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==1){static int rc=cudaFuncSetAttribute(transform2<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(rc)return rc;transform2<16,256><<<m*24,256,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==2){static int rc=cudaFuncSetAttribute(transform2<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(rc)return rc;transform2<16,512><<<m*24,512,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==3){static int rc=cudaFuncSetAttribute(transform2<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(rc)return rc;transform2<32,512><<<m*12,512,215424,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==3&&opt==0){static int rc=cudaFuncSetAttribute(transform3<8,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(rc)return rc;transform3<8,256><<<m*44,256,27744,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==1){static int rc=cudaFuncSetAttribute(transform3<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(rc)return rc;transform3<16,256><<<m*22,256,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==2){static int rc=cudaFuncSetAttribute(transform3<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(rc)return rc;transform3<16,512><<<m*22,512,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==3){static int rc=cudaFuncSetAttribute(transform3<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(rc)return rc;transform3<32,512><<<m*11,512,110976,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==4&&opt==0){static int rc=cudaFuncSetAttribute(transform4<8,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(rc)return rc;transform4<8,256><<<m*20,256,27744,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==4&&opt==1){static int rc=cudaFuncSetAttribute(transform4<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(rc)return rc;transform4<16,256><<<m*10,256,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==4&&opt==2){static int rc=cudaFuncSetAttribute(transform4<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(rc)return rc;transform4<16,512><<<m*10,512,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==4&&opt==3){static int rc=cudaFuncSetAttribute(transform4<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(rc)return rc;transform4<32,512><<<m*5,512,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==5&&opt==0){static int rc=cudaFuncSetAttribute(transform5<8,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(rc)return rc;transform5<8,256><<<m*20,256,53856,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==5&&opt==1){static int rc=cudaFuncSetAttribute(transform5<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(rc)return rc;transform5<16,256><<<m*10,256,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==5&&opt==2){static int rc=cudaFuncSetAttribute(transform5<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(rc)return rc;transform5<16,512><<<m*10,512,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==5&&opt==3){static int rc=cudaFuncSetAttribute(transform5<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(rc)return rc;transform5<32,512><<<m*5,512,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==6&&opt==0){static int rc=cudaFuncSetAttribute(transform6<8,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(rc)return rc;transform6<8,256><<<m*16,256,27744,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==6&&opt==1){static int rc=cudaFuncSetAttribute(transform6<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(rc)return rc;transform6<16,256><<<m*8,256,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==6&&opt==2){static int rc=cudaFuncSetAttribute(transform6<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(rc)return rc;transform6<16,512><<<m*8,512,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==6&&opt==3){static int rc=cudaFuncSetAttribute(transform6<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(rc)return rc;transform6<32,512><<<m*4,512,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==7&&opt==0){static int rc=cudaFuncSetAttribute(transform7<8,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(rc)return rc;transform7<8,256><<<m*16,256,53856,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==7&&opt==1){static int rc=cudaFuncSetAttribute(transform7<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(rc)return rc;transform7<16,256><<<m*8,256,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==7&&opt==2){static int rc=cudaFuncSetAttribute(transform7<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(rc)return rc;transform7<16,512><<<m*8,512,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==7&&opt==3){static int rc=cudaFuncSetAttribute(transform7<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(rc)return rc;transform7<32,512><<<m*4,512,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
return -1;}

template<int D,int K,int Act>
__global__ void layout418(const float* __restrict__ X,float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int L=(K+7)/8;
    int col=(tid/8)%4,i=(tid/32)%L*8+tid%8,t=tid/(32*L),c=t%D;
    int row=(t/D)%4,z=(t/(4*D))%64,r=t/(256*D);
    int a=((r*64+z)*4+row)*D*4*K+(c*4+col)*K+i;
    int b=((z*4+row)*m+r)*D*4*K+(c*4+col)*K+i;
    float x=i<K?X[Act?b:a]:0.f;
    auto v=basis<Act>(x,row,col);
    if(i<K)Y[Act?a:b]=v;
}
extern "C" int reorient418(void*x,void*y,int m,int i,cudaStream_t st){
if(i==0) layout418<4,22,0><<<m*768,128,0,st>>>((float*)x,(float*)y,m);
if(i==1) layout418<16,24,1><<<m*3072,128,0,st>>>((float*)x,(float*)y,m);
if(i==2) layout418<16,24,0><<<m*3072,128,0,st>>>((float*)x,(float*)y,m);
if(i==3) layout418<4,22,1><<<m*768,128,0,st>>>((float*)x,(float*)y,m);
if(i==4) layout418<4,10,0><<<m*512,128,0,st>>>((float*)x,(float*)y,m);
if(i==5) layout418<16,10,1><<<m*2048,128,0,st>>>((float*)x,(float*)y,m);
if(i==6) layout418<4,8,0><<<m*256,128,0,st>>>((float*)x,(float*)y,m);
if(i==7) layout418<16,8,1><<<m*1024,128,0,st>>>((float*)x,(float*)y,m);
return cudaGetLastError();}

using h2=__half2;
__device__ __forceinline__ void expand(h2 a,h2 b,h2 c,h2 d,h2* dst,int s){
    h2 t=__hsub2(c,a);
    dst[0]=a;dst[s]=b;dst[2*s]=__hsub2(b,t);dst[3*s]=d;dst[4*s]=c;dst[5*s]=t;dst[6*s]=__hsub2(d,t);
}
__device__ __forceinline__ unsigned bits(h2 x){return *reinterpret_cast<unsigned*>(&x);}
__device__ __forceinline__ void mma8(float* z,h2 a,h2 b,h2 w){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(bits(a)),"r"(bits(b)),"r"(bits(w)));
}
template<int K,int N,int F,int SW>
__global__ void prod(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m){
    int g=blockIdx.y,tid=threadIdx.x,outer=tid/32,base=blockIdx.x*16;
    constexpr int T=16,H=224,C=K/2,D=N/2,S=T*C,U=T*D,I=K/8,J=N/8,A=K%8,E=N%8;
    extern __shared__ __align__(16) h2 sh[];
    X+=g*m*16*C;
    Y+=g*m*16*D;
    W+=(g*7+outer)*7*K*D;
    B+=(g*7+outer)*2*N;
    #pragma unroll
    for(int j=tid;j<4*S;j+=H){
        int q=j/S,r=(j%S)/C,k=j%C;
        auto a=X+((q/2*m+base+r)*4+q%2)*C+k;
        expand(a[0],a[2*C],a[8*m*C],a[8*m*C+2*C],sh+j,4*S);
    }
    __syncthreads();
    auto cells=sh+28*S;
    #pragma unroll
    for(int j=tid;j<7*S;j+=H){
        int p=j/S,l=j%S;
        auto t=sh+p*4*S+l;
        int pos=SW?((l%C)/4*T+l/C)*4+(l%C)%4:l;
        expand(t[0],t[S],t[2*S],t[3*S],cells+p*7*S+pos,S);
    }
    __syncthreads();
    int lane=tid%32,r=lane/4,h=lane%4;
    auto get=[&](int l,int row,int k){
        return cells[(outer*7+l)*S+(SW?(k/4*T+row)*4+k%4:row*C+k)];
    };
    float z[4][J][4];
    float tail[4][4];
    auto dot=[&](int l,int dest){
        auto w=W+l*K*D;
        #pragma unroll
        for(int n=0;n<J;n++){
            auto q=z[dest][n];
            #pragma unroll
            for(int k=0;k<I;k++)mma8(q,get(l,r,4*k+h),get(l,r+8,4*k+h),w[((n*I+k)*8+r)*4+h]);
            if constexpr(A){
                #pragma unroll
                for(int i=0;i<A/2;i++){
                    h2 a=get(l,r,4*I+i),b=get(l,r+8,4*I+i);
                    auto w0=__half22float2(w[I*J*32+(2*i*J+n)*4+h]);
                    auto w1=__half22float2(w[I*J*32+((2*i+1)*J+n)*4+h]);
                    q[0]=__fmaf_rn(__half2float(a.x),w0.x,q[0]);q[1]=__fmaf_rn(__half2float(a.x),w0.y,q[1]);
                    q[2]=__fmaf_rn(__half2float(b.x),w0.x,q[2]);q[3]=__fmaf_rn(__half2float(b.x),w0.y,q[3]);
                    q[0]=__fmaf_rn(__half2float(a.y),w1.x,q[0]);q[1]=__fmaf_rn(__half2float(a.y),w1.y,q[1]);
                    q[2]=__fmaf_rn(__half2float(b.y),w1.x,q[2]);q[3]=__fmaf_rn(__half2float(b.y),w1.y,q[3]);
                }
            }
        }
        if constexpr(E){
            constexpr int NT=(E==2?1:2),L=T/NT;
            if(lane<L*(E/2)){
                int t=lane%L,n=lane/L;
                auto q=tail[dest];
                h2 y[NT];
                #pragma unroll
                for(int u=0;u<NT;u++)if constexpr(!F)y[u]=__floats2half2_rn(q[2*u],q[2*u+1]);
                #pragma unroll
                for(int k=0;k<C;k++){
                    auto u0=w[K*J*4+2*k*(E/2)+n],u1=w[K*J*4+(2*k+1)*(E/2)+n];
                    #pragma unroll
                    for(int u=0;u<NT;u++){
                        auto a=get(l,t+u*L,k);
                        if constexpr(F){
                            float2 v=__half22float2(u0),d=__half22float2(u1);
                            q[2*u]=__fmaf_rn(__half2float(a.x),v.x,q[2*u]);q[2*u+1]=__fmaf_rn(__half2float(a.x),v.y,q[2*u+1]);
                            q[2*u]=__fmaf_rn(__half2float(a.y),d.x,q[2*u]);q[2*u+1]=__fmaf_rn(__half2float(a.y),d.y,q[2*u+1]);
                        }else y[u]=__hfma2(__half2half2(a.y),u1,__hfma2(__half2half2(a.x),u0,y[u]));
                    }
                }
                #pragma unroll
                for(int u=0;u<NT;u++)if constexpr(!F){auto v=__half22float2(y[u]);q[2*u]=v.x;q[2*u+1]=v.y;}
            }
        }
    };
    #pragma unroll
    for(int u=0;u<2;u++){
        #pragma unroll
        for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[2*u][n][j]=B[u*N+8*n+2*h+j%2];
        if constexpr(E){
            constexpr int L=(E==2?16:8);
            #pragma unroll
            for(int j=0;j<(E==2?2:4);j++)tail[2*u][j]=lane<L*(E/2)?B[u*N+J*8+(lane/L)*2+j%2]:0.f;
        }
    }
    dot(0,0);dot(4,2);
    #pragma unroll
    for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[1][n][j]=z[0][n][j]+z[2][n][j];
    if constexpr(E)if(lane<(E==2?16:24))for(int j=0;j<(E==2?2:4);j++)tail[1][j]=tail[0][j]+tail[2][j];
    dot(1,0);dot(3,2);dot(5,1);
    #pragma unroll
    for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[3][n][j]=z[1][n][j];
    if constexpr(E)if(lane<(E==2?16:24))for(int j=0;j<(E==2?2:4);j++)tail[3][j]=tail[1][j];
    dot(2,1);dot(6,3);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++){
        auto a=sh+(outer*4+i)*U;
        #pragma unroll
        for(int n=0;n<J;n++)for(int u=0;u<2;u++)a[(r+8*u)*D+n*4+h]=__floats2half2_rn(z[i][n][2*u],z[i][n][2*u+1]);
        if constexpr(E){
            constexpr int L=(E==2?16:8);
            if(lane<L*(E/2))for(int u=0;u<16/L;u++)a[(lane%L+L*u)*D+J*4+lane/L]=__floats2half2_rn(tail[i][2*u],tail[i][2*u+1]);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=tid;j<4*U;j+=H){
        int q=j/U,p=j%U/D,c=j%D;
        auto dst=Y+((q/2*m+base+p)*4+q%2)*D+c;
        auto v=sh+j;
        h2 sum=__hadd2(__hadd2(v[0],v[16*U]),v[20*U]);
        dst[0]=__hadd2(v[0],v[4*U]);dst[2*D]=__hadd2(v[8*U],sum);
        dst[8*m*D]=__hadd2(v[12*U],v[16*U]);dst[8*m*D+2*D]=__hadd2(sum,v[24*U]);
    }
}
template<int K,int N,int F,int SW>
int launch(h2*x,h2*w,float*b,h2*y,int m,cudaStream_t st){
    constexpr int sz=4*77*16*(K/2);
    if(m%16)return -1;
    static int rc=cudaFuncSetAttribute(prod<K,N,F,SW>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    prod<K,N,F,SW><<<dim3(m/16,2601),224,sz,st>>>(x,w,b,y,m);
    return cudaGetLastError();
}
extern "C" int prod418(h2*x,h2*w,float*b,h2*y,int m,int j,int i,cudaStream_t st){
if(j==0&&i==0)return launch<22,24,1,0>(x,w,b,y,m,st);
if(j==1&&i==0)return launch<24,22,1,0>(x,w,b,y,m,st);
if(j==1&&i==2)return launch<24,22,1,1>(x,w,b,y,m,st);
if(j==1&&i==1)return launch<24,22,0,0>(x,w,b,y,m,st);
if(j==1&&i==3)return launch<24,22,0,1>(x,w,b,y,m,st);
if(j==2&&i==0)return launch<10,10,1,0>(x,w,b,y,m,st);
if(j==2&&i==1)return launch<10,10,0,0>(x,w,b,y,m,st);
if(j==3&&i==0)return launch<8,8,1,0>(x,w,b,y,m,st);
if(j==3&&i==2)return launch<8,8,1,1>(x,w,b,y,m,st);
return -1;}
""",
    'libgf442.so': r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
template<int Type>
__device__ __forceinline__ float basis(float x, int row, int col){
    constexpr int A=Type==0?2:1,B=Type==0?1:2;
    float y=__shfl_xor_sync(0xffffffff,x,A*8);
    if((row&A)&&!(col&A))x=Type==0?x+y:y-x;
    y=__shfl_xor_sync(0xffffffff,x,B*8);
    if((row&B)&&!(col&B))x=Type==0?x+y:y-x;
    return x;
}

__global__ void map0(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%1*8+tid%8,row=tid/32%4,r=tid/128;
    int base=(r*32+row)*64+8*col+q;
    int pos=(row*m+r)*32+8*col+q;
    float f[16];

    #pragma unroll
    for(int i=0;i<16;i++)f[i]=basis<0>(q<8?X[base+(i/2)*4*64+(i%2)*32]:0.f,row,col);
    if(q<8)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
Y[pos+0*m*128]=-t17;
Y[pos+1*m*128]=-t36;
Y[pos+2*m*128]=t43;
Y[pos+3*m*128]=t8;
Y[pos+4*m*128]=-t14;
Y[pos+5*m*128]=-t1;
Y[pos+6*m*128]=t44;
Y[pos+7*m*128]=t45;
Y[pos+8*m*128]=-t18;
Y[pos+9*m*128]=-t9;
Y[pos+10*m*128]=t37;
Y[pos+11*m*128]=-t7;
Y[pos+12*m*128]=t46;
Y[pos+13*m*128]=-t12;
Y[pos+14*m*128]=-t3;
Y[pos+15*m*128]=t19;
Y[pos+16*m*128]=t11;
Y[pos+17*m*128]=t47;
Y[pos+18*m*128]=t16;
Y[pos+19*m*128]=t38;
Y[pos+20*m*128]=t2;
Y[pos+21*m*128]=-t20;
Y[pos+22*m*128]=t48;
Y[pos+23*m*128]=t21;
Y[pos+24*m*128]=t49;
Y[pos+25*m*128]=t50;
Y[pos+26*m*128]=t22;
Y[pos+27*m*128]=t15;
Y[pos+28*m*128]=t41;
Y[pos+29*m*128]=-t23;
Y[pos+30*m*128]=t24;
Y[pos+31*m*128]=-t25;
Y[pos+32*m*128]=t26;
Y[pos+33*m*128]=-t39;
Y[pos+34*m*128]=-t27;
Y[pos+35*m*128]=t42;
Y[pos+36*m*128]=t51;
Y[pos+37*m*128]=t29;
Y[pos+38*m*128]=-t30;
Y[pos+39*m*128]=-t31;
Y[pos+40*m*128]=-t32;
Y[pos+41*m*128]=t33;
Y[pos+42*m*128]=t52;
Y[pos+43*m*128]=t34;
Y[pos+44*m*128]=t6;
Y[pos+45*m*128]=t28;
Y[pos+46*m*128]=t53;
Y[pos+47*m*128]=t40;
Y[pos+48*m*128]=t54;
Y[pos+49*m*128]=t55;
Y[pos+50*m*128]=t35;
}}

__global__ void map1(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*32+row)*256+16*col+q;
    int pos=(row*m+r)*64+16*col+q;
    float f[32];
{
float t1=q<16?__half2float(X[pos+0*m*256]):0.f;
float t2=q<16?__half2float(X[pos+1*m*256]):0.f;
float t3=q<16?__half2float(X[pos+2*m*256]):0.f;
float t4=q<16?__half2float(X[pos+3*m*256]):0.f;
float t5=q<16?__half2float(X[pos+4*m*256]):0.f;
float t6=q<16?__half2float(X[pos+5*m*256]):0.f;
float t7=q<16?__half2float(X[pos+6*m*256]):0.f;
float t8=q<16?__half2float(X[pos+7*m*256]):0.f;
float t9=q<16?__half2float(X[pos+8*m*256]):0.f;
float t10=q<16?__half2float(X[pos+9*m*256]):0.f;
float t11=q<16?__half2float(X[pos+10*m*256]):0.f;
float t12=q<16?__half2float(X[pos+11*m*256]):0.f;
float t13=q<16?__half2float(X[pos+12*m*256]):0.f;
float t14=q<16?__half2float(X[pos+13*m*256]):0.f;
float t15=q<16?__half2float(X[pos+14*m*256]):0.f;
float t16=q<16?__half2float(X[pos+15*m*256]):0.f;
float t17=q<16?__half2float(X[pos+16*m*256]):0.f;
float t18=q<16?__half2float(X[pos+17*m*256]):0.f;
float t19=q<16?__half2float(X[pos+18*m*256]):0.f;
float t20=q<16?__half2float(X[pos+19*m*256]):0.f;
float t21=q<16?__half2float(X[pos+20*m*256]):0.f;
float t22=q<16?__half2float(X[pos+21*m*256]):0.f;
float t23=q<16?__half2float(X[pos+22*m*256]):0.f;
float t24=q<16?__half2float(X[pos+23*m*256]):0.f;
float t25=q<16?__half2float(X[pos+24*m*256]):0.f;
float t26=q<16?__half2float(X[pos+25*m*256]):0.f;
float t27=q<16?__half2float(X[pos+26*m*256]):0.f;
float t28=q<16?__half2float(X[pos+27*m*256]):0.f;
float t29=q<16?__half2float(X[pos+28*m*256]):0.f;
float t30=q<16?__half2float(X[pos+29*m*256]):0.f;
float t31=q<16?__half2float(X[pos+30*m*256]):0.f;
float t32=q<16?__half2float(X[pos+31*m*256]):0.f;
float t33=q<16?__half2float(X[pos+32*m*256]):0.f;
float t34=q<16?__half2float(X[pos+33*m*256]):0.f;
float t35=q<16?__half2float(X[pos+34*m*256]):0.f;
float t36=q<16?__half2float(X[pos+35*m*256]):0.f;
float t37=q<16?__half2float(X[pos+36*m*256]):0.f;
float t38=q<16?__half2float(X[pos+37*m*256]):0.f;
float t39=q<16?__half2float(X[pos+38*m*256]):0.f;
float t40=q<16?__half2float(X[pos+39*m*256]):0.f;
float t41=q<16?__half2float(X[pos+40*m*256]):0.f;
float t42=q<16?__half2float(X[pos+41*m*256]):0.f;
float t43=q<16?__half2float(X[pos+42*m*256]):0.f;
float t44=q<16?__half2float(X[pos+43*m*256]):0.f;
float t45=q<16?__half2float(X[pos+44*m*256]):0.f;
float t46=q<16?__half2float(X[pos+45*m*256]):0.f;
float t47=q<16?__half2float(X[pos+46*m*256]):0.f;
float t48=q<16?__half2float(X[pos+47*m*256]):0.f;
float t49=q<16?__half2float(X[pos+48*m*256]):0.f;
float t50=q<16?__half2float(X[pos+49*m*256]):0.f;
float t51=q<16?__half2float(X[pos+50*m*256]):0.f;
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
f[0]=t98;
f[1]=t90;
f[2]=t99;
f[3]=t71;
f[4]=t101;
f[5]=t102;
f[6]=t103;
f[7]=t104;
f[8]=t105;
f[9]=t106;
f[10]=t107;
f[11]=t65;
f[12]=t109;
f[13]=t112;
f[14]=t113;
f[15]=t66;
f[16]=t114;
f[17]=t116;
f[18]=t117;
f[19]=t119;
f[20]=t63;
f[21]=t75;
f[22]=t120;
f[23]=t121;
f[24]=t122;
f[25]=-t79;
f[26]=t86;
f[27]=t123;
f[28]=t124;
f[29]=t125;
f[30]=t127;
f[31]=t128;
}
    #pragma unroll
    for(int i=0;i<32;i++){
        float v=basis<1>(f[i],row,col);
        if(q<16)Y[base+(i/4)*4*256+(i%4)*64]=v;
    }
}

__global__ void map2(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*32+row)*256+16*col+q;
    int pos=(row*m+r)*64+16*col+q;
    float f[32];

    #pragma unroll
    for(int i=0;i<32;i++)f[i]=basis<0>(q<16?X[base+(i/4)*4*256+(i%4)*64]:0.f,row,col);
    if(q<16)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=f[24];
float t26=f[25];
float t27=f[26];
float t28=f[27];
float t29=f[28];
float t30=f[29];
float t31=f[30];
float t32=f[31];
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
Y[pos+0*m*256]=t88;
Y[pos+1*m*256]=-t67;
Y[pos+2*m*256]=-t68;
Y[pos+3*m*256]=-t15;
Y[pos+4*m*256]=t28;
Y[pos+5*m*256]=-t1;
Y[pos+6*m*256]=t61;
Y[pos+7*m*256]=-t48;
Y[pos+8*m*256]=-t80;
Y[pos+9*m*256]=t20;
Y[pos+10*m*256]=t29;
Y[pos+11*m*256]=t84;
Y[pos+12*m*256]=t72;
Y[pos+13*m*256]=t33;
Y[pos+14*m*256]=t76;
Y[pos+15*m*256]=t34;
Y[pos+16*m*256]=-t90;
Y[pos+17*m*256]=-t14;
Y[pos+18*m*256]=t82;
Y[pos+19*m*256]=-t74;
Y[pos+20*m*256]=t41;
Y[pos+21*m*256]=-t86;
Y[pos+22*m*256]=-t18;
Y[pos+23*m*256]=-t52;
Y[pos+24*m*256]=t62;
Y[pos+25*m*256]=t63;
Y[pos+26*m*256]=t59;
Y[pos+27*m*256]=t46;
Y[pos+28*m*256]=-t42;
Y[pos+29*m*256]=-t70;
Y[pos+30*m*256]=t81;
Y[pos+31*m*256]=-t49;
Y[pos+32*m*256]=-t50;
Y[pos+33*m*256]=-t43;
Y[pos+34*m*256]=t35;
Y[pos+35*m*256]=t64;
Y[pos+36*m*256]=-t56;
Y[pos+37*m*256]=t36;
Y[pos+38*m*256]=t58;
Y[pos+39*m*256]=t37;
Y[pos+40*m*256]=-t45;
Y[pos+41*m*256]=t53;
Y[pos+42*m*256]=t77;
Y[pos+43*m*256]=-t38;
Y[pos+44*m*256]=t78;
Y[pos+45*m*256]=t39;
Y[pos+46*m*256]=-t65;
Y[pos+47*m*256]=t73;
Y[pos+48*m*256]=t31;
Y[pos+49*m*256]=-t69;
Y[pos+50*m*256]=t57;
}}

__global__ void map3(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%1*8+tid%8,row=tid/32%4,r=tid/128;
    int base=(r*32+row)*64+8*col+q;
    int pos=(row*m+r)*32+8*col+q;
    float f[16];
{
float t1=q<8?__half2float(X[pos+0*m*128]):0.f;
float t2=q<8?__half2float(X[pos+1*m*128]):0.f;
float t3=q<8?__half2float(X[pos+2*m*128]):0.f;
float t4=q<8?__half2float(X[pos+3*m*128]):0.f;
float t5=q<8?__half2float(X[pos+4*m*128]):0.f;
float t6=q<8?__half2float(X[pos+5*m*128]):0.f;
float t7=q<8?__half2float(X[pos+6*m*128]):0.f;
float t8=q<8?__half2float(X[pos+7*m*128]):0.f;
float t9=q<8?__half2float(X[pos+8*m*128]):0.f;
float t10=q<8?__half2float(X[pos+9*m*128]):0.f;
float t11=q<8?__half2float(X[pos+10*m*128]):0.f;
float t12=q<8?__half2float(X[pos+11*m*128]):0.f;
float t13=q<8?__half2float(X[pos+12*m*128]):0.f;
float t14=q<8?__half2float(X[pos+13*m*128]):0.f;
float t15=q<8?__half2float(X[pos+14*m*128]):0.f;
float t16=q<8?__half2float(X[pos+15*m*128]):0.f;
float t17=q<8?__half2float(X[pos+16*m*128]):0.f;
float t18=q<8?__half2float(X[pos+17*m*128]):0.f;
float t19=q<8?__half2float(X[pos+18*m*128]):0.f;
float t20=q<8?__half2float(X[pos+19*m*128]):0.f;
float t21=q<8?__half2float(X[pos+20*m*128]):0.f;
float t22=q<8?__half2float(X[pos+21*m*128]):0.f;
float t23=q<8?__half2float(X[pos+22*m*128]):0.f;
float t24=q<8?__half2float(X[pos+23*m*128]):0.f;
float t25=q<8?__half2float(X[pos+24*m*128]):0.f;
float t26=q<8?__half2float(X[pos+25*m*128]):0.f;
float t27=q<8?__half2float(X[pos+26*m*128]):0.f;
float t28=q<8?__half2float(X[pos+27*m*128]):0.f;
float t29=q<8?__half2float(X[pos+28*m*128]):0.f;
float t30=q<8?__half2float(X[pos+29*m*128]):0.f;
float t31=q<8?__half2float(X[pos+30*m*128]):0.f;
float t32=q<8?__half2float(X[pos+31*m*128]):0.f;
float t33=q<8?__half2float(X[pos+32*m*128]):0.f;
float t34=q<8?__half2float(X[pos+33*m*128]):0.f;
float t35=q<8?__half2float(X[pos+34*m*128]):0.f;
float t36=q<8?__half2float(X[pos+35*m*128]):0.f;
float t37=q<8?__half2float(X[pos+36*m*128]):0.f;
float t38=q<8?__half2float(X[pos+37*m*128]):0.f;
float t39=q<8?__half2float(X[pos+38*m*128]):0.f;
float t40=q<8?__half2float(X[pos+39*m*128]):0.f;
float t41=q<8?__half2float(X[pos+40*m*128]):0.f;
float t42=q<8?__half2float(X[pos+41*m*128]):0.f;
float t43=q<8?__half2float(X[pos+42*m*128]):0.f;
float t44=q<8?__half2float(X[pos+43*m*128]):0.f;
float t45=q<8?__half2float(X[pos+44*m*128]):0.f;
float t46=q<8?__half2float(X[pos+45*m*128]):0.f;
float t47=q<8?__half2float(X[pos+46*m*128]):0.f;
float t48=q<8?__half2float(X[pos+47*m*128]):0.f;
float t49=q<8?__half2float(X[pos+48*m*128]):0.f;
float t50=q<8?__half2float(X[pos+49*m*128]):0.f;
float t51=q<8?__half2float(X[pos+50*m*128]):0.f;
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
f[0]=t85;
f[1]=t88;
f[2]=t91;
f[3]=t93;
f[4]=t96;
f[5]=t100;
f[6]=t102;
f[7]=t104;
f[8]=t106;
f[9]=t108;
f[10]=t112;
f[11]=t116;
f[12]=t118;
f[13]=t120;
f[14]=t123;
f[15]=t125;
}
    #pragma unroll
    for(int i=0;i<16;i++){
        float v=basis<1>(f[i],row,col);
        if(q<8)Y[base+(i/2)*4*64+(i%2)*32]=v;
    }
}
extern "C" int map442(void*x,void*y,int m,int i,cudaStream_t st){
if(i==0)map0<<<m*1,128,0,st>>>((float*)x,(__half*)y,m);
if(i==1)map1<<<m*2,128,0,st>>>((__half*)x,(float*)y,m);
if(i==2)map2<<<m*2,128,0,st>>>((float*)x,(__half*)y,m);
if(i==3)map3<<<m*1,128,0,st>>>((__half*)x,(float*)y,m);
return cudaGetLastError();}
__device__ __forceinline__ void mm409(float* z,unsigned a,unsigned b,unsigned c,unsigned d,unsigned w0,unsigned w1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(a),"r"(b),"r"(c),"r"(d),"r"(w0),"r"(w1));
}
template<int K,int N,int T,int SW,int P>
__global__ void mm(const __half2* __restrict__ X,const unsigned* __restrict__ W,const float* __restrict__ Bias,__half2* __restrict__ Y,int m){
    int tid=threadIdx.x,g=blockIdx.y,base=blockIdx.x*T;
    constexpr int lanes=14*T,LD=T+P,S=4*LD*K/2,D=4*T*N/2;
    extern __shared__ __align__(16) __half2 a[];
    X+=g*m*8*K;
    Y+=g*m*8*N;
    W+=g*49*K*N/2;
    Bias+=g*14*N;
    #pragma unroll
    for(int l=tid;l<4*T*K/2;l+=lanes){
        int k=l%(K/2),r=l/(K/2)%T,j=l/(T*K/2);
        auto v=X+((j/2*m+base+r)*4+j%2)*K/2+k;
        __half2 u=v[0],b=v[K],c=v[4*m*K],d=v[4*m*K+K],h=__hsub2(c,u);
        auto t=a+((j*(K/2)+k)/4*LD+r)*4+k%4;
        t[0]=u;t[S]=b;t[2*S]=__hsub2(b,h);t[3*S]=d;t[4*S]=c;t[5*S]=h;t[6*S]=__hsub2(d,h);
    }
    __syncthreads();
    int outer=tid/(2*T),lane=tid%4,col=tid/4%8,row=tid/32%(T/16)*16+col;
    constexpr int BN=N/8;
    unsigned vals[7][K/8][2];
    #pragma unroll
    for(int k=0;k<K/8;k++)for(int i=0;i<2;i++){
        auto t=a+outer*S+(k*LD+row+i*8)*4+lane;
        constexpr int step=LD*K/2;
        __half2 u=t[0],b=t[step],c=t[2*step],d=t[3*step],h=__hsub2(c,u);
        __half2 v[7]={u,b,__hsub2(b,h),d,c,h,__hsub2(d,h)};
        #pragma unroll
        for(int l=0;l<7;l++)vals[l][k][i]=*reinterpret_cast<unsigned*>(&v[l]);
    }
    float z[BN][4][4];
    auto weight=W+outer*7*K*N/2;
    #pragma unroll
    for(int n=0;n<BN;n++){
        float *p=z[n][0],*h=z[n][1],*q=z[n][2],*f=z[n][3];
        auto dot=[&](int l,float *dst){
            auto w=weight+(l*BN+n)*K*4+col*4+lane;
            #pragma unroll
            for(int k=0;k<K/8;k+=2)
                mm409(dst,vals[l][k][0],vals[l][k][1],vals[l][k+1][0],vals[l][k+1][1],w[k*32],w[(k+1)*32]);
        };
        auto b=Bias+outer*2*N+n*8+lane*2;
        #pragma unroll
        for(int i=0;i<4;i++){p[i]=b[i%2];q[i]=b[N+i%2];}
        dot(0,p);dot(4,q);
        #pragma unroll
        for(int i=0;i<4;i++)h[i]=p[i]+q[i];
        dot(1,p);dot(3,q);dot(5,h);
        #pragma unroll
        for(int i=0;i<4;i++)f[i]=h[i];
        dot(2,h);dot(6,f);
    }
    __syncthreads();
    #pragma unroll
    for(int n=0;n<BN;n++)for(int i=0;i<4;i++)for(int l=0;l<2;l++){
        int u=SW?(n*T+row+l*8)*4+lane:(row+l*8)*N/2+n*4+lane;
        a[outer*D+i*T*N/2+u]=__floats2half2_rn(z[n][i][2*l],z[n][i][2*l+1]);
    }
    __syncthreads();
    #pragma unroll
    for(int l=tid;l<D;l+=lanes){
        int n=l%(N/2),r=l/(N/2)%T,i=l/(T*N/2);
        auto t=a+(SW?(i*BN+n/4)*T*4+r*4+n%4:l);
        auto dst=Y+((base+r+i/2*m)*4+i%2)*N/2+n;
        __half2 p=t[0],q=t[D],h=t[2*D],f=t[3*D],u=t[4*D],v=t[5*D],w=t[6*D];
        __half2 g0=__hadd2(__hadd2(p,u),v);
        dst[0]=__hadd2(p,q);dst[N]=__hadd2(g0,h);
        dst[4*m*N]=__hadd2(f,u);dst[4*m*N+N]=__hadd2(g0,w);
    }
}
template<int K,int N,int T,int SW,int P>
int launch409(__half2*x,unsigned*w,float*b,__half2*y,int m,int G,cudaStream_t st){
    constexpr int A=(T+P)*K*28*2,B=T*N*28*2,s=(A>B?A:B);
    if(m%T)return -1;
    static int rc=cudaFuncSetAttribute(mm<K,N,T,SW,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,s);
    if(rc)return rc;
    mm<K,N,T,SW,P><<<dim3(m/T,G),14*T,s,st>>>(x,w,b,y,m);
    return cudaGetLastError();
}
using h2=__half2;
__device__ __forceinline__ void expand(h2 a,h2 b,h2 c,h2 d,h2* dst,int s){
    h2 t=__hsub2(c,a);
    dst[0]=a;dst[s]=b;dst[2*s]=__hsub2(b,t);dst[3*s]=d;dst[4*s]=c;dst[5*s]=t;dst[6*s]=__hsub2(d,t);
}
__device__ __forceinline__ unsigned bits(h2 x){return *reinterpret_cast<unsigned*>(&x);}
__device__ __forceinline__ void mma8(float* z,h2 a,h2 b,h2 w){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(bits(a)),"r"(bits(b)),"r"(bits(w)));
}
template<int K,int N,int F,int SW>
__global__ void prod(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m){
    int g=blockIdx.y,tid=threadIdx.x,outer=tid/32,base=blockIdx.x*16;
    constexpr int T=16,H=224,C=K/2,D=N/2,S=T*C,U=T*D,I=K/8,J=N/8,A=K%8,E=N%8;
    extern __shared__ __align__(16) h2 sh[];
    X+=g*m*16*C;
    Y+=g*m*16*D;
    W+=(g*7+outer)*7*K*D;
    B+=(g*7+outer)*2*N;
    #pragma unroll
    for(int j=tid;j<4*S;j+=H){
        int q=j/S,r=(j%S)/C,k=j%C;
        auto a=X+((q/2*m+base+r)*4+q%2)*C+k;
        expand(a[0],a[2*C],a[8*m*C],a[8*m*C+2*C],sh+j,4*S);
    }
    __syncthreads();
    auto cells=sh+28*S;
    #pragma unroll
    for(int j=tid;j<7*S;j+=H){
        int p=j/S,l=j%S;
        auto t=sh+p*4*S+l;
        int pos=SW?((l%C)/4*T+l/C)*4+(l%C)%4:l;
        expand(t[0],t[S],t[2*S],t[3*S],cells+p*7*S+pos,S);
    }
    __syncthreads();
    int lane=tid%32,r=lane/4,h=lane%4;
    auto get=[&](int l,int row,int k){
        return cells[(outer*7+l)*S+(SW?(k/4*T+row)*4+k%4:row*C+k)];
    };
    float z[4][J][4];
    float tail[4][4];
    auto dot=[&](int l,int dest){
        auto w=W+l*K*D;
        #pragma unroll
        for(int n=0;n<J;n++){
            auto q=z[dest][n];
            #pragma unroll
            for(int k=0;k<I;k++)mma8(q,get(l,r,4*k+h),get(l,r+8,4*k+h),w[((n*I+k)*8+r)*4+h]);
            if constexpr(A){
                #pragma unroll
                for(int i=0;i<A/2;i++){
                    h2 a=get(l,r,4*I+i),b=get(l,r+8,4*I+i);
                    auto w0=__half22float2(w[I*J*32+(2*i*J+n)*4+h]);
                    auto w1=__half22float2(w[I*J*32+((2*i+1)*J+n)*4+h]);
                    q[0]=__fmaf_rn(__half2float(a.x),w0.x,q[0]);q[1]=__fmaf_rn(__half2float(a.x),w0.y,q[1]);
                    q[2]=__fmaf_rn(__half2float(b.x),w0.x,q[2]);q[3]=__fmaf_rn(__half2float(b.x),w0.y,q[3]);
                    q[0]=__fmaf_rn(__half2float(a.y),w1.x,q[0]);q[1]=__fmaf_rn(__half2float(a.y),w1.y,q[1]);
                    q[2]=__fmaf_rn(__half2float(b.y),w1.x,q[2]);q[3]=__fmaf_rn(__half2float(b.y),w1.y,q[3]);
                }
            }
        }
        if constexpr(E){
            constexpr int NT=(E==2?1:2),L=T/NT;
            if(lane<L*(E/2)){
                int t=lane%L,n=lane/L;
                auto q=tail[dest];
                h2 y[NT];
                #pragma unroll
                for(int u=0;u<NT;u++)if constexpr(!F)y[u]=__floats2half2_rn(q[2*u],q[2*u+1]);
                #pragma unroll
                for(int k=0;k<C;k++){
                    auto u0=w[K*J*4+2*k*(E/2)+n],u1=w[K*J*4+(2*k+1)*(E/2)+n];
                    #pragma unroll
                    for(int u=0;u<NT;u++){
                        auto a=get(l,t+u*L,k);
                        if constexpr(F){
                            float2 v=__half22float2(u0),d=__half22float2(u1);
                            q[2*u]=__fmaf_rn(__half2float(a.x),v.x,q[2*u]);q[2*u+1]=__fmaf_rn(__half2float(a.x),v.y,q[2*u+1]);
                            q[2*u]=__fmaf_rn(__half2float(a.y),d.x,q[2*u]);q[2*u+1]=__fmaf_rn(__half2float(a.y),d.y,q[2*u+1]);
                        }else y[u]=__hfma2(__half2half2(a.y),u1,__hfma2(__half2half2(a.x),u0,y[u]));
                    }
                }
                #pragma unroll
                for(int u=0;u<NT;u++)if constexpr(!F){auto v=__half22float2(y[u]);q[2*u]=v.x;q[2*u+1]=v.y;}
            }
        }
    };
    #pragma unroll
    for(int u=0;u<2;u++){
        #pragma unroll
        for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[2*u][n][j]=B[u*N+8*n+2*h+j%2];
        if constexpr(E){
            constexpr int L=(E==2?16:8);
            #pragma unroll
            for(int j=0;j<(E==2?2:4);j++)tail[2*u][j]=lane<L*(E/2)?B[u*N+J*8+(lane/L)*2+j%2]:0.f;
        }
    }
    dot(0,0);dot(4,2);
    #pragma unroll
    for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[1][n][j]=z[0][n][j]+z[2][n][j];
    if constexpr(E)if(lane<(E==2?16:8)*(E/2))for(int j=0;j<(E==2?2:4);j++)tail[1][j]=tail[0][j]+tail[2][j];
    dot(1,0);dot(3,2);dot(5,1);
    #pragma unroll
    for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[3][n][j]=z[1][n][j];
    if constexpr(E)if(lane<(E==2?16:8)*(E/2))for(int j=0;j<(E==2?2:4);j++)tail[3][j]=tail[1][j];
    dot(2,1);dot(6,3);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++){
        auto a=sh+(outer*4+i)*U;
        #pragma unroll
        for(int n=0;n<J;n++)for(int u=0;u<2;u++)a[(r+8*u)*D+n*4+h]=__floats2half2_rn(z[i][n][2*u],z[i][n][2*u+1]);
        if constexpr(E){
            constexpr int L=(E==2?16:8);
            if(lane<L*(E/2))for(int u=0;u<16/L;u++)a[(lane%L+L*u)*D+J*4+lane/L]=__floats2half2_rn(tail[i][2*u],tail[i][2*u+1]);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=tid;j<4*U;j+=H){
        int q=j/U,p=j%U/D,c=j%D;
        auto dst=Y+((q/2*m+base+p)*4+q%2)*D+c;
        auto v=sh+j;
        h2 sum=__hadd2(__hadd2(v[0],v[16*U]),v[20*U]);
        dst[0]=__hadd2(v[0],v[4*U]);dst[2*D]=__hadd2(v[8*U],sum);
        dst[8*m*D]=__hadd2(v[12*U],v[16*U]);dst[8*m*D+2*D]=__hadd2(sum,v[24*U]);
    }
}
template<int K,int N,int F,int SW>
int launch(h2*x,h2*w,float*b,h2*y,int m,int G,cudaStream_t st){
    constexpr int sz=4*16*(77*K>28*N?77*K:28*N)/2;
    if(m%16)return -1;
    static int rc=cudaFuncSetAttribute(prod<K,N,F,SW>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    prod<K,N,F,SW><<<dim3(m/16,G),224,sz,st>>>(x,w,b,y,m);
    return cudaGetLastError();
}
extern "C" int prod442(h2*x,h2*w,float*b,h2*y,int m,int j,int i,cudaStream_t st){
if(j==0&&i==0)return launch<8,16,1,0>(x,w,b,y,m,51,st);
if(j==0&&i==1)return launch<8,16,1,1>(x,w,b,y,m,51,st);
if(j==1&&i==0)return launch409<16,8,16,0,0>(x,(unsigned*)w,b,y,m,51,st);
if(j==1&&i==1)return launch409<16,8,16,0,1>(x,(unsigned*)w,b,y,m,51,st);
if(j==1&&i==2)return launch409<16,8,16,1,0>(x,(unsigned*)w,b,y,m,51,st);
if(j==1&&i==3)return launch409<16,8,16,1,1>(x,(unsigned*)w,b,y,m,51,st);
if(j==1&&i==4)return launch409<16,8,32,0,0>(x,(unsigned*)w,b,y,m,51,st);
if(j==1&&i==5)return launch409<16,8,32,0,1>(x,(unsigned*)w,b,y,m,51,st);
if(j==1&&i==6)return launch409<16,8,32,1,0>(x,(unsigned*)w,b,y,m,51,st);
if(j==1&&i==7)return launch409<16,8,32,1,1>(x,(unsigned*)w,b,y,m,51,st);
return -1;}

__global__ void narrow442(const float *__restrict__ X,const float *__restrict__ W,const float *__restrict__ B,float *__restrict__ Z,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=m)return;
    float u[6];
    #pragma unroll
    for(int i=0;i<6;i++)u[i]=B[i];
    #pragma unroll
    for(int k=0;k<16;k++){
        float4 a=((const float4*)X)[tid*16+k];
        #pragma unroll
        for(int i=0;i<6;i++){
            float4 z=((const float4*)W)[i*16+k];
            u[i]=__fmaf_rn(a.x,z.x,u[i]);u[i]=__fmaf_rn(a.y,z.y,u[i]);
            u[i]=__fmaf_rn(a.z,z.z,u[i]);u[i]=__fmaf_rn(a.w,z.w,u[i]);
        }
    }
    #pragma unroll
    for(int i=0;i<6;i++)Z[tid*6+i]=0.5f*u[i]*(1.f+erff(0.7071067811865475f*u[i]));
}
__global__ void add442(const float2* __restrict__ X,const float2* __restrict__ W,float2* __restrict__ Y,int m){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=m*32)return;
    float2 v=Y[t];
    #pragma unroll
    for(int k=0;k<3;k++){
        float2 a=X[t/32*3+k],b=W[(t%32*2)*3+k],c=W[(t%32*2+1)*3+k];
        v.x=__fmaf_rn(a.x,b.x,v.x);v.y=__fmaf_rn(a.x,c.x,v.y);
        v.x=__fmaf_rn(a.y,b.y,v.x);v.y=__fmaf_rn(a.y,c.y,v.y);
    }
    Y[t]=v;
}
extern "C" int edge442(void*x,void*w,void*b,void*y,int m,int u,cudaStream_t st){
    if(u==0)narrow442<<<(m+127)/128,168,0,st>>>((float*)x,(float*)w,(float*)b,(float*)y,m);
    else add442<<<(m*32+127)/128,168,0,st>>>((float2*)x,(float2*)w,(float2*)y,m);
    return cudaGetLastError();
}
""",
    'libgf443.so': r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
using h2=__half2;
template<int Rev>
__device__ __forceinline__ float twist(float x,int r,int c){
    auto y=__shfl_xor_sync(0xffffffff,x,16);
    if(r&&!c)x=Rev?y-x:x+y;
    return x;
}

__global__ void visit443_0(const float* __restrict__ X,__half* __restrict__ Y,int m){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=64*m)return;
    int c=id/16%2,r=id/32%2,k=id/64%2*8+id%8,t=id/128*2+id/8%2;
    int pos=(k/8*m*2+t/2*4+r*2+c)*16+t%2*8+k%8;
    float val[16];
    #pragma unroll
    for(int i=0;i<16;i++)val[i]=twist<0>(X[(t*16+2*(i/2)+r)*64+i%2*32+c*16+k],r,c);
{
float t1=val[0];
float t2=val[1];
float t3=val[2];
float t4=val[3];
float t5=val[4];
float t6=val[5];
float t7=val[6];
float t8=val[7];
float t9=val[8];
float t10=val[9];
float t11=val[10];
float t12=val[11];
float t13=val[12];
float t14=val[13];
float t15=val[14];
float t16=val[15];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
Y[pos+0*m*64]=-t17;
Y[pos+1*m*64]=-t36;
Y[pos+2*m*64]=t43;
Y[pos+3*m*64]=t8;
Y[pos+4*m*64]=-t14;
Y[pos+5*m*64]=-t1;
Y[pos+6*m*64]=t44;
Y[pos+7*m*64]=t45;
Y[pos+8*m*64]=-t18;
Y[pos+9*m*64]=-t9;
Y[pos+10*m*64]=t37;
Y[pos+11*m*64]=-t7;
Y[pos+12*m*64]=t46;
Y[pos+13*m*64]=-t12;
Y[pos+14*m*64]=-t3;
Y[pos+15*m*64]=t19;
Y[pos+16*m*64]=t11;
Y[pos+17*m*64]=t47;
Y[pos+18*m*64]=t16;
Y[pos+19*m*64]=t38;
Y[pos+20*m*64]=t2;
Y[pos+21*m*64]=-t20;
Y[pos+22*m*64]=t48;
Y[pos+23*m*64]=t21;
Y[pos+24*m*64]=t49;
Y[pos+25*m*64]=t50;
Y[pos+26*m*64]=t22;
Y[pos+27*m*64]=t15;
Y[pos+28*m*64]=t41;
Y[pos+29*m*64]=-t23;
Y[pos+30*m*64]=t24;
Y[pos+31*m*64]=-t25;
Y[pos+32*m*64]=t26;
Y[pos+33*m*64]=-t39;
Y[pos+34*m*64]=-t27;
Y[pos+35*m*64]=t42;
Y[pos+36*m*64]=t51;
Y[pos+37*m*64]=t29;
Y[pos+38*m*64]=-t30;
Y[pos+39*m*64]=-t31;
Y[pos+40*m*64]=-t32;
Y[pos+41*m*64]=t33;
Y[pos+42*m*64]=t52;
Y[pos+43*m*64]=t34;
Y[pos+44*m*64]=t6;
Y[pos+45*m*64]=t28;
Y[pos+46*m*64]=t53;
Y[pos+47*m*64]=t40;
Y[pos+48*m*64]=t54;
Y[pos+49*m*64]=t55;
Y[pos+50*m*64]=t35;
}
}

__global__ void visit443_1(const __half* __restrict__ X,__half* __restrict__ Y,int m){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=128*m)return;
    int c=id/16%2,r=id/32%2,k=id/64%4*8+id%8,t=id/256*2+id/8%2;
    int pos=(k/8*m*2+t/2*4+r*2+c)*16+t%2*8+k%8;
    float val[32];
{
float t1=X[pos+0*m*128];
float t2=X[pos+1*m*128];
float t3=X[pos+2*m*128];
float t4=X[pos+3*m*128];
float t5=X[pos+4*m*128];
float t6=X[pos+5*m*128];
float t7=X[pos+6*m*128];
float t8=X[pos+7*m*128];
float t9=X[pos+8*m*128];
float t10=X[pos+9*m*128];
float t11=X[pos+10*m*128];
float t12=X[pos+11*m*128];
float t13=X[pos+12*m*128];
float t14=X[pos+13*m*128];
float t15=X[pos+14*m*128];
float t16=X[pos+15*m*128];
float t17=X[pos+16*m*128];
float t18=X[pos+17*m*128];
float t19=X[pos+18*m*128];
float t20=X[pos+19*m*128];
float t21=X[pos+20*m*128];
float t22=X[pos+21*m*128];
float t23=X[pos+22*m*128];
float t24=X[pos+23*m*128];
float t25=X[pos+24*m*128];
float t26=X[pos+25*m*128];
float t27=X[pos+26*m*128];
float t28=X[pos+27*m*128];
float t29=X[pos+28*m*128];
float t30=X[pos+29*m*128];
float t31=X[pos+30*m*128];
float t32=X[pos+31*m*128];
float t33=X[pos+32*m*128];
float t34=X[pos+33*m*128];
float t35=X[pos+34*m*128];
float t36=X[pos+35*m*128];
float t37=X[pos+36*m*128];
float t38=X[pos+37*m*128];
float t39=X[pos+38*m*128];
float t40=X[pos+39*m*128];
float t41=X[pos+40*m*128];
float t42=X[pos+41*m*128];
float t43=X[pos+42*m*128];
float t44=X[pos+43*m*128];
float t45=X[pos+44*m*128];
float t46=X[pos+45*m*128];
float t47=X[pos+46*m*128];
float t48=X[pos+47*m*128];
float t49=X[pos+48*m*128];
float t50=X[pos+49*m*128];
float t51=X[pos+50*m*128];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
val[0]=t98;
val[1]=t90;
val[2]=t99;
val[3]=t71;
val[4]=t101;
val[5]=t102;
val[6]=t103;
val[7]=t104;
val[8]=t105;
val[9]=t106;
val[10]=t107;
val[11]=t65;
val[12]=t109;
val[13]=t112;
val[14]=t113;
val[15]=t66;
val[16]=t114;
val[17]=t116;
val[18]=t117;
val[19]=t119;
val[20]=t63;
val[21]=t75;
val[22]=t120;
val[23]=t121;
val[24]=t122;
val[25]=-t79;
val[26]=t86;
val[27]=t123;
val[28]=t124;
val[29]=t125;
val[30]=t127;
val[31]=t128;
}
    #pragma unroll
    for(int i=0;i<32;i++){
        float v=twist<1>(val[i],r,c);
        v=0.5f*v*(1.f+erff(0.7071067811865475f*v));
        val[i]=twist<0>(v,r,c);
    }
{
float t1=val[0];
float t2=val[1];
float t3=val[2];
float t4=val[3];
float t5=val[4];
float t6=val[5];
float t7=val[6];
float t8=val[7];
float t9=val[8];
float t10=val[9];
float t11=val[10];
float t12=val[11];
float t13=val[12];
float t14=val[13];
float t15=val[14];
float t16=val[15];
float t17=val[16];
float t18=val[17];
float t19=val[18];
float t20=val[19];
float t21=val[20];
float t22=val[21];
float t23=val[22];
float t24=val[23];
float t25=val[24];
float t26=val[25];
float t27=val[26];
float t28=val[27];
float t29=val[28];
float t30=val[29];
float t31=val[30];
float t32=val[31];
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
Y[pos+0*m*128]=t88;
Y[pos+1*m*128]=-t67;
Y[pos+2*m*128]=-t68;
Y[pos+3*m*128]=-t15;
Y[pos+4*m*128]=t28;
Y[pos+5*m*128]=-t1;
Y[pos+6*m*128]=t61;
Y[pos+7*m*128]=-t48;
Y[pos+8*m*128]=-t80;
Y[pos+9*m*128]=t20;
Y[pos+10*m*128]=t29;
Y[pos+11*m*128]=t84;
Y[pos+12*m*128]=t72;
Y[pos+13*m*128]=t33;
Y[pos+14*m*128]=t76;
Y[pos+15*m*128]=t34;
Y[pos+16*m*128]=-t90;
Y[pos+17*m*128]=-t14;
Y[pos+18*m*128]=t82;
Y[pos+19*m*128]=-t74;
Y[pos+20*m*128]=t41;
Y[pos+21*m*128]=-t86;
Y[pos+22*m*128]=-t18;
Y[pos+23*m*128]=-t52;
Y[pos+24*m*128]=t62;
Y[pos+25*m*128]=t63;
Y[pos+26*m*128]=t59;
Y[pos+27*m*128]=t46;
Y[pos+28*m*128]=-t42;
Y[pos+29*m*128]=-t70;
Y[pos+30*m*128]=t81;
Y[pos+31*m*128]=-t49;
Y[pos+32*m*128]=-t50;
Y[pos+33*m*128]=-t43;
Y[pos+34*m*128]=t35;
Y[pos+35*m*128]=t64;
Y[pos+36*m*128]=-t56;
Y[pos+37*m*128]=t36;
Y[pos+38*m*128]=t58;
Y[pos+39*m*128]=t37;
Y[pos+40*m*128]=-t45;
Y[pos+41*m*128]=t53;
Y[pos+42*m*128]=t77;
Y[pos+43*m*128]=-t38;
Y[pos+44*m*128]=t78;
Y[pos+45*m*128]=t39;
Y[pos+46*m*128]=-t65;
Y[pos+47*m*128]=t73;
Y[pos+48*m*128]=t31;
Y[pos+49*m*128]=-t69;
Y[pos+50*m*128]=t57;
}
}

__global__ void visit443_2(const __half* __restrict__ X,float* __restrict__ Y,int m){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=64*m)return;
    int c=id/16%2,r=id/32%2,k=id/64%2*8+id%8,t=id/128*2+id/8%2;
    int pos=(k/8*m*2+t/2*4+r*2+c)*16+t%2*8+k%8;
    float val[16];
{
float t1=X[pos+0*m*64];
float t2=X[pos+1*m*64];
float t3=X[pos+2*m*64];
float t4=X[pos+3*m*64];
float t5=X[pos+4*m*64];
float t6=X[pos+5*m*64];
float t7=X[pos+6*m*64];
float t8=X[pos+7*m*64];
float t9=X[pos+8*m*64];
float t10=X[pos+9*m*64];
float t11=X[pos+10*m*64];
float t12=X[pos+11*m*64];
float t13=X[pos+12*m*64];
float t14=X[pos+13*m*64];
float t15=X[pos+14*m*64];
float t16=X[pos+15*m*64];
float t17=X[pos+16*m*64];
float t18=X[pos+17*m*64];
float t19=X[pos+18*m*64];
float t20=X[pos+19*m*64];
float t21=X[pos+20*m*64];
float t22=X[pos+21*m*64];
float t23=X[pos+22*m*64];
float t24=X[pos+23*m*64];
float t25=X[pos+24*m*64];
float t26=X[pos+25*m*64];
float t27=X[pos+26*m*64];
float t28=X[pos+27*m*64];
float t29=X[pos+28*m*64];
float t30=X[pos+29*m*64];
float t31=X[pos+30*m*64];
float t32=X[pos+31*m*64];
float t33=X[pos+32*m*64];
float t34=X[pos+33*m*64];
float t35=X[pos+34*m*64];
float t36=X[pos+35*m*64];
float t37=X[pos+36*m*64];
float t38=X[pos+37*m*64];
float t39=X[pos+38*m*64];
float t40=X[pos+39*m*64];
float t41=X[pos+40*m*64];
float t42=X[pos+41*m*64];
float t43=X[pos+42*m*64];
float t44=X[pos+43*m*64];
float t45=X[pos+44*m*64];
float t46=X[pos+45*m*64];
float t47=X[pos+46*m*64];
float t48=X[pos+47*m*64];
float t49=X[pos+48*m*64];
float t50=X[pos+49*m*64];
float t51=X[pos+50*m*64];
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
val[0]=t85;
val[1]=t88;
val[2]=t91;
val[3]=t93;
val[4]=t96;
val[5]=t100;
val[6]=t102;
val[7]=t104;
val[8]=t106;
val[9]=t108;
val[10]=t112;
val[11]=t116;
val[12]=t118;
val[13]=t120;
val[14]=t123;
val[15]=t125;
}
    #pragma unroll
    for(int i=0;i<16;i++)Y[(t*16+2*(i/2)+r)*64+i%2*32+c*16+k]=twist<1>(val[i],r,c);
}
extern "C" int map443(void*x,void*y,int m,int i,cudaStream_t st){
if(i==0)visit443_0<<<(64*m+127)/128,128,0,st>>>((float*)x,(__half*)y,m);
if(i==1)visit443_1<<<(128*m+127)/128,128,0,st>>>((__half*)x,(__half*)y,m);
if(i==2)visit443_2<<<(64*m+127)/128,128,0,st>>>((__half*)x,(float*)y,m);
return cudaGetLastError();}
__device__ __forceinline__ void expand(h2 a,h2 b,h2 c,h2 d,h2* dst,int s){
    h2 t=__hsub2(c,a);
    dst[0]=a;dst[s]=b;dst[2*s]=__hsub2(b,t);dst[3*s]=d;dst[4*s]=c;dst[5*s]=t;dst[6*s]=__hsub2(d,t);
}
__device__ __forceinline__ unsigned bits(h2 x){return *reinterpret_cast<unsigned*>(&x);}
__device__ __forceinline__ void mma8(float* z,h2 a,h2 b,h2 w){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(bits(a)),"r"(bits(b)),"r"(bits(w)));
}

template<int K,int N,int T,int order>
__global__ void leaf443(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m){
    int g=blockIdx.y;
    int tid=threadIdx.x,lane=tid%4,c=tid/4%8;
    int row=blockIdx.x*T+(tid/32)*16+c;
    constexpr int P=K/8,Q=N/8;
    X+=g*m*K*2;
    W+=g*7*K*N/2;
    B+=g*2*N;
    Y+=g*m*N*2;
    h2 terms[7][P][2];
    #pragma unroll
    for(int k=0;k<P;k++)for(int j=0;j<2;j++){
        auto p=X + (k*m*2+row/2*4+16*j)*8+(row%2)*4+lane;
        auto a=p[0],b=p[8],u=p[16],d=p[24],h=__hsub2(u,a);
        terms[0][k][j]=a;terms[1][k][j]=b;terms[2][k][j]=__hsub2(b,h);terms[3][k][j]=d;
        terms[4][k][j]=u;terms[5][k][j]=h;terms[6][k][j]=__hsub2(d,h);
    }
    #pragma unroll
    for(int n=0;n<Q;n++){
        float a[4],b[4],z[4],t[4];
        #pragma unroll
        for(int j=0;j<4;j++){a[j]=B[n*8+2*lane+j%2];b[j]=B[N+n*8+2*lane+j%2];}
        auto dot=[&](int l,float*q){
            #pragma unroll
            for(int k=0;k<P;k++)mma8(q,terms[l][k][0],terms[l][k][1],W[((l*Q+n)*P+k)*32+4*c+lane]);
        };
        dot(0,a);dot(4,b);
        #pragma unroll
        for(int j=0;j<4;j++)z[j]=a[j]+b[j];
        dot(1,a);dot(3,b);dot(5,z);
        #pragma unroll
        for(int j=0;j<4;j++)t[j]=z[j];
        dot(2,z);dot(6,t);
        #pragma unroll
        for(int j=0;j<2;j++){
            auto y=Y+(n*m*2+row/2*4+16*j)*8+(row%2)*4+lane;
            y[0]=__floats2half2_rn(a[2*j],a[2*j+1]);
            y[8]=__floats2half2_rn(z[2*j],z[2*j+1]);
            y[16]=__floats2half2_rn(b[2*j],b[2*j+1]);
            y[24]=__floats2half2_rn(t[2*j],t[2*j+1]);
        }
    }
}
extern "C" int run443(h2*x,h2*w,float*b,h2*y,int m,int i,int j,cudaStream_t st){
if(i==0&&j==0&&m%16==0){leaf443<16,32,16,0><<<dim3(m/16,51),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(i==0&&j==1&&m%32==0){leaf443<16,32,32,0><<<dim3(m/32,51),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(i==0&&j==2&&m%64==0){leaf443<16,32,64,0><<<dim3(m/64,51),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(i==0&&j==3&&m%128==0){leaf443<16,32,128,0><<<dim3(m/128,51),256,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(i==1&&j==0&&m%16==0){leaf443<32,16,16,0><<<dim3(m/16,51),32,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(i==1&&j==1&&m%32==0){leaf443<32,16,32,0><<<dim3(m/32,51),64,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(i==1&&j==2&&m%64==0){leaf443<32,16,64,0><<<dim3(m/64,51),128,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
if(i==1&&j==3&&m%128==0){leaf443<32,16,128,0><<<dim3(m/128,51),256,0,st>>>(x,w,b,y,m);return cudaGetLastError();}
return -1;}
""",
    'libgf451.so': r"""#include <type_traits>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
template<int Type>
__device__ __forceinline__ float basis(float x, int row, int col){
    constexpr int A=Type==0?2:1,B=Type==0?1:2;
    float y=__shfl_xor_sync(0xffffffff,x,A*8);
    if((row&A)&&!(col&A))x=Type==0?x+y:y-x;
    y=__shfl_xor_sync(0xffffffff,x,B*8);
    if((row&B)&&!(col&B))x=Type==0?x+y:y-x;
    return x;
}

template<int K,int D,int Mode,int V>
__global__ void orient451(const float* __restrict__ X,float* __restrict__ Y,int m,int valid,int padded){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int Q=(K+8*V-1)/(8*V);
    int stream=i/(32*Q);
    int c=stream%D,row=(stream/D)%4,axis=stream/(4*D),z,r;
    if constexpr(Mode==0 || Mode==2){
        z=axis%64;r=axis/64;
    }else{
        r=axis%m;z=axis/m;
    }
    int col=(i/8)%4,k=((i/32)%Q*8+i%8)*V;
    int p=((r*64+z)*4+row)*D*4*K+(4*c+col)*K+k;
    int q=((z*4+row)*m+r)*D*4*K+(4*c+col)*K+k;
    using R=typename std::conditional<V==2,float2,float>::type;
    R src={};
    if(k<K)src=*(const R*)(X+((Mode==0||Mode==2)?p:q));
    #pragma unroll
    for(int j=0;j<V;j++){
        float val=((float*)&src)[j];
        if constexpr(Mode==1 || Mode==3)val=basis<1>(val,row,col);
        if constexpr(Mode>=2)val=0.5f*val*(1.f+erff(0.7071067811865475f*val));
        if constexpr(Mode==3)if(valid!=padded && ((r*64+z)*4+row)%padded>=valid)val=0.f;
        if constexpr(Mode!=1)val=basis<0>(val,row,col);
        ((float*)&src)[j]=val;
    }
    if(k<K)*(R*)(Y+(Mode==1?p:q))=src;
}
extern "C" int run451(void*x,void*y,int m,int mode,int k,int vec,int valid,int padded,cudaStream_t st){
if(mode==0&&k==14&&vec==1){orient451<14,4,0,1><<<m*512,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==0&&k==14&&vec==2){orient451<14,4,0,2><<<m*256,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==1&&k==14&&vec==1){orient451<14,4,1,1><<<m*512,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==1&&k==14&&vec==2){orient451<14,4,1,2><<<m*256,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==2&&k==14&&vec==1){orient451<14,16,2,1><<<m*2048,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==2&&k==14&&vec==2){orient451<14,16,2,2><<<m*1024,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==3&&k==14&&vec==1){orient451<14,16,3,1><<<m*2048,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==3&&k==14&&vec==2){orient451<14,16,3,2><<<m*1024,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==0&&k==22&&vec==1){orient451<22,4,0,1><<<m*768,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==0&&k==22&&vec==2){orient451<22,4,0,2><<<m*512,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==1&&k==22&&vec==1){orient451<22,4,1,1><<<m*768,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==1&&k==22&&vec==2){orient451<22,4,1,2><<<m*512,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==3&&k==24&&vec==1){orient451<24,16,3,1><<<m*3072,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
if(mode==3&&k==24&&vec==2){orient451<24,16,3,2><<<m*2048,128,0,st>>>((float*)x,(float*)y,m,valid,padded);return cudaGetLastError();}
return -1;}
""",
    'libgf460.so': r"""#include <cuda_runtime.h>
#include <cuda_fp16.h>
using h2=__half2;
__device__ __forceinline__ void expand(h2 a,h2 b,h2 c,h2 d,h2* dst,int s){
    h2 t=__hsub2(c,a);
    dst[0]=a;dst[s]=b;dst[2*s]=__hsub2(b,t);dst[3*s]=d;dst[4*s]=c;dst[5*s]=t;dst[6*s]=__hsub2(d,t);
}
__device__ __forceinline__ unsigned bits(h2 x){return *reinterpret_cast<unsigned*>(&x);}
__device__ __forceinline__ void mma8(float* z,h2 a,h2 b,h2 w){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(bits(a)),"r"(bits(b)),"r"(bits(w)));
}

template<int T,int P,int Cache>
__global__ void split460(const h2*__restrict__ X,const h2*__restrict__ W,const float*__restrict__ B,h2*__restrict__ Y,int m){
    int g=blockIdx.y,tid=threadIdx.x,base=blockIdx.x*T;
    constexpr int C=12,D=11,S=T*C,U=T*D,H=224*(1+T/16);
    extern __shared__ __align__(16) h2 sh[];
    X+=g*m*16*C;
    Y+=g*m*16*D;
    W+=g*49*24*D;
    B+=g*7*44;
    auto cells=sh+28*S;
    auto wcache=(float2*)(cells+49*S);
    if constexpr(Cache){
        #pragma unroll 4
        for(int j=tid;j<49*72;j+=H)wcache[j]=__half22float2(W[j/72*264+192+j%72]);
    }
    #pragma unroll
    for(int j=tid;j<4*S;j+=H){
        int q=j/S,r=(j%S)/C,k=j%C;
        auto a=X+((q/2*m+base+r)*4+q%2)*C+k;
        expand(a[0],a[2*C],a[8*m*C],a[8*m*C+2*C],sh+j,4*S);
    }
    __syncthreads();
    #pragma unroll
    for(int j=tid;j<7*S;j+=H){
        int p=j/S,l=j%S;
        auto t=sh+p*4*S+l;
        int pos=P?((l%C)/4*T+l/C)*4+(l%C)%4:l;
        expand(t[0],t[S],t[2*S],t[3*S],cells+p*7*S+pos,S);
    }
    __syncthreads();
    int outer=tid/32%7,lane=tid%32,warp=tid/224;
    auto get=[&](int l,int row,int k){
        return cells[(outer*7+l)*S+(P?(k/4*T+row)*4+k%4:row*C+k)];
    };
    auto b=B+outer*44;
    if(warp<T/16){
        int r=lane/4+16*warp,h=lane%4;
        #pragma unroll
        for(int n=0;n<2;n++){
            float z[4][4];
            auto dot=[&](int l,int d){
                auto w=W+(outer*7+l)*264+n*96+lane;
                #pragma unroll
                for(int k=0;k<3;k++)mma8(z[d],get(l,r,4*k+h),get(l,r+8,4*k+h),w[k*32]);
            };
            #pragma unroll
            for(int j=0;j<4;j++){z[0][j]=b[n*8+h*2+j%2];z[2][j]=b[n*8+h*2+j%2+22];}
            dot(0,0);dot(4,2);
            #pragma unroll
            for(int j=0;j<4;j++)z[1][j]=z[0][j]+z[2][j];
            dot(1,0);dot(3,2);dot(5,1);
            #pragma unroll
            for(int j=0;j<4;j++)z[3][j]=z[1][j];
            dot(2,1);dot(6,3);
            #pragma unroll
            for(int j=0;j<4;j++)for(int t=0;t<2;t++)
                sh[(outer*4+j)*U+(r+8*t)*D+n*4+h]=__floats2half2_rn(z[j][2*t],z[j][2*t+1]);
        }
    }else{
        int r=lane%T,h=lane/T;
        constexpr int N=T==32?6:3;
        float z[4][N];
        auto dot=[&](int l,int d){
            #pragma unroll
            for(int k=0;k<12;k++){
                auto x=__half22float2(get(l,r,k));
                #pragma unroll
                for(int t=0;t<2;t++){
                    #pragma unroll
                    for(int j=0;j<N;j++){
                        int c=h*N+j;
                        int v=(2*k+t)*3+c/2;
                        float2 w=Cache?wcache[(outer*7+l)*72+v]:__half22float2(W[(outer*7+l)*264+192+v]);
                        z[d][j]=__fmaf_rn(t?x.y:x.x,c%2?w.y:w.x,z[d][j]);
                    }
                }
            }
        };
        #pragma unroll
        for(int j=0;j<N;j++){z[0][j]=b[16+h*N+j];z[2][j]=b[38+h*N+j];}
        dot(0,0);dot(4,2);
        #pragma unroll
        for(int j=0;j<N;j++)z[1][j]=z[0][j]+z[2][j];
        dot(1,0);dot(3,2);dot(5,1);
        #pragma unroll
        for(int j=0;j<N;j++)z[3][j]=z[1][j];
        dot(2,1);dot(6,3);
        #pragma unroll
        for(int j=0;j<4;j++)for(int n=0;n<N;n++)((__half*)(sh+(outer*4+j)*U+r*D+8))[h*N+n]=__float2half_rn(z[j][n]);
    }
    __syncthreads();
    #pragma unroll
    for(int j=tid;j<4*U;j+=H){
        int q=j/U,p=j%U/D,c=j%D;
        auto dst=Y+((q/2*m+base+p)*4+q%2)*D+c;
        auto v=sh+j;
        h2 sum=__hadd2(__hadd2(v[0],v[16*U]),v[20*U]);
        dst[0]=__hadd2(v[0],v[4*U]);dst[2*D]=__hadd2(v[8*U],sum);
        dst[8*m*D]=__hadd2(v[12*U],v[16*U]);dst[8*m*D+2*D]=__hadd2(sum,v[24*U]);
    }
}
template<int T,int P,int Cache>
int launch(h2*x,h2*w,float*b,h2*y,int m,cudaStream_t st){
    constexpr int sz=4*(77*T*12+Cache*49*144);
    if(m%T)return -1;
    static int rc=cudaFuncSetAttribute(split460<T,P,Cache>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    split460<T,P,Cache><<<dim3(m/T,2601),224*(1+T/16),sz,st>>>(x,w,b,y,m);
    return cudaGetLastError();
}
extern "C" int prod460(h2*x,h2*w,float*b,h2*y,int m,int i,cudaStream_t st){
if(i==0)return launch<16,0,0>(x,w,b,y,m,st);
if(i==1)return launch<16,0,1>(x,w,b,y,m,st);
if(i==2)return launch<16,1,0>(x,w,b,y,m,st);
if(i==3)return launch<16,1,1>(x,w,b,y,m,st);
if(i==4)return launch<32,0,0>(x,w,b,y,m,st);
if(i==5)return launch<32,0,1>(x,w,b,y,m,st);
if(i==6)return launch<32,1,0>(x,w,b,y,m,st);
if(i==7)return launch<32,1,1>(x,w,b,y,m,st);
return -1;}
""",
    'libgf461.so': r"""#include <cuda_runtime.h>
#include <cuda_fp16.h>
using h2=__half2;
__device__ __forceinline__ void expand(h2 a,h2 b,h2 c,h2 d,h2* dst,int s){
    h2 t=__hsub2(c,a);
    dst[0]=a;dst[s]=b;dst[2*s]=__hsub2(b,t);dst[3*s]=d;dst[4*s]=c;dst[5*s]=t;dst[6*s]=__hsub2(d,t);
}
__device__ __forceinline__ unsigned bits(h2 x){return *reinterpret_cast<unsigned*>(&x);}
__device__ __forceinline__ void mma8(float* z,h2 a,h2 b,h2 w){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(bits(a)),"r"(bits(b)),"r"(bits(w)));
}

template<int K,int N,int T,int P>
__global__ void __launch_bounds__(14*T,2) tight461(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m){
    int g=blockIdx.y,tid=threadIdx.x,outer=tid/(2*T),base=blockIdx.x*T;
    constexpr int H=14*T,C=K/2,D=N/2,S=T*C,U=T*D,I=K/8,J=N/8,A=C-I*4;
    extern __shared__ __align__(16) h2 sh[];
    X+=g*m*16*C;
    Y+=g*m*16*D;
    W+=(g*7+outer)*7*K*D;
    B+=(g*7+outer)*2*N;
    #pragma unroll
    for(int j=tid;j<4*S;j+=H){
        int q=j/S,r=(j%S)/C,k=j%C;
        auto a=X+((q/2*m+base+r)*4+q%2)*C+k;
        int z=(P&&k<4*I)?((k/4)*T+r)*4+k%4:P?4*I*T+(k-4*I)*T+r:r*C+k;
        expand(a[0],a[2*C],a[8*m*C],a[8*m*C+2*C],sh+q*S+z,4*S);
    }
    __syncthreads();
    auto tail=sh+28*S;
    #pragma unroll
    for(int i=tid;i<7*A*T;i+=H){
        int slot=i/(A*T),l=i%(A*T),k=l/T,r=l%T;
        auto t=sh+slot*4*S+(P?4*I*T+l:r*C+I*4+k);
        expand(t[0],t[S],t[2*S],t[3*S],tail+slot*7*A*T+l,A*T);
    }
    int lane=tid%32,col=lane/4,r=col+(tid/32%(T/16))*16,h=lane%4;
    h2 part[7][2][I];
    #pragma unroll
    for(int l=0;l<2;l++)for(int i=0;i<I;i++){
        int row=r+8*l;
        auto t=sh+outer*4*S+(P?(i*T+row)*4+h:row*C+i*4+h);
        auto u=t[0],v=t[S],c=t[2*S],d=t[3*S],q=__hsub2(c,u);
        part[0][l][i]=u;part[1][l][i]=v;part[2][l][i]=__hsub2(v,q);part[3][l][i]=d;
        part[4][l][i]=c;part[5][l][i]=q;part[6][l][i]=__hsub2(d,q);
    }
    __syncthreads();
    float z[4][J][4];
    auto dot=[&](int l,int dest){
        auto w=W+l*K*D;
        #pragma unroll
        for(int n=0;n<J;n++){
            auto q=z[dest][n];
            #pragma unroll
            for(int k=0;k<I;k++)mma8(q,part[l][0][k],part[l][1][k],w[((n*I+k)*8+col)*4+h]);
            #pragma unroll
            for(int i=0;i<A;i++){
                auto t=tail+((outer*7+l)*A+i)*T+r;
                auto a=__half22float2(t[0]),b=__half22float2(t[8]);
                auto w0=__half22float2(w[I*J*32+(2*i*J+n)*4+h]);
                auto w1=__half22float2(w[I*J*32+((2*i+1)*J+n)*4+h]);
                q[0]=__fmaf_rn(a.x,w0.x,q[0]);q[1]=__fmaf_rn(a.x,w0.y,q[1]);
                q[2]=__fmaf_rn(b.x,w0.x,q[2]);q[3]=__fmaf_rn(b.x,w0.y,q[3]);
                q[0]=__fmaf_rn(a.y,w1.x,q[0]);q[1]=__fmaf_rn(a.y,w1.y,q[1]);
                q[2]=__fmaf_rn(b.y,w1.x,q[2]);q[3]=__fmaf_rn(b.y,w1.y,q[3]);
            }
        }
    };
    #pragma unroll
    for(int u=0;u<2;u++)for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[2*u][n][j]=B[u*N+8*n+2*h+j%2];
    dot(0,0);dot(4,2);
    #pragma unroll
    for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[1][n][j]=z[0][n][j]+z[2][n][j];
    dot(1,0);dot(3,2);dot(5,1);
    #pragma unroll
    for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[3][n][j]=z[1][n][j];
    dot(2,1);dot(6,3);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++){
        auto a=sh+(outer*4+i)*U;
        #pragma unroll
        for(int n=0;n<J;n++)for(int u=0;u<2;u++)a[(r+8*u)*D+n*4+h]=__floats2half2_rn(z[i][n][2*u],z[i][n][2*u+1]);
    }
    __syncthreads();
    #pragma unroll
    for(int j=tid;j<4*U;j+=H){
        int q=j/U,p=j%U/D,c=j%D;
        auto dst=Y+((q/2*m+base+p)*4+q%2)*D+c;
        auto v=sh+j;
        h2 sum=__hadd2(__hadd2(v[0],v[16*U]),v[20*U]);
        dst[0]=__hadd2(v[0],v[4*U]);dst[2*D]=__hadd2(v[8*U],sum);
        dst[8*m*D]=__hadd2(v[12*U],v[16*U]);dst[8*m*D+2*D]=__hadd2(sum,v[24*U]);
    }
}
template<int K,int N,int T,int P>
int launch(h2*x,h2*w,float*b,h2*y,int m,int g,cudaStream_t st){
    constexpr int a=28*(K/2)+49*(K%8/2),c=28*(N/2),sz=4*T*(a>c?a:c);
    if(m%T)return -1;
    static int rc=cudaFuncSetAttribute(tight461<K,N,T,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    tight461<K,N,T,P><<<dim3(m/T,g),14*T,sz,st>>>(x,w,b,y,m);
    return cudaGetLastError();
}
extern "C" int prod461(h2*x,h2*w,float*b,h2*y,int m,int k,int n,int g,int i,cudaStream_t st){
if(k==10&&n==40&&i==0)return launch<10,40,16,0>(x,w,b,y,m,g,st);
if(k==10&&n==40&&i==1)return launch<10,40,16,1>(x,w,b,y,m,g,st);
if(k==10&&n==40&&i==2)return launch<10,40,32,0>(x,w,b,y,m,g,st);
if(k==10&&n==40&&i==3)return launch<10,40,32,1>(x,w,b,y,m,g,st);
if(k==20&&n==8&&i==0)return launch<20,8,16,0>(x,w,b,y,m,g,st);
if(k==20&&n==8&&i==1)return launch<20,8,16,1>(x,w,b,y,m,g,st);
if(k==20&&n==8&&i==2)return launch<20,8,32,0>(x,w,b,y,m,g,st);
if(k==20&&n==8&&i==3)return launch<20,8,32,1>(x,w,b,y,m,g,st);
if(k==20&&n==32&&i==0)return launch<20,32,16,0>(x,w,b,y,m,g,st);
if(k==20&&n==32&&i==1)return launch<20,32,16,1>(x,w,b,y,m,g,st);
if(k==20&&n==32&&i==2)return launch<20,32,32,0>(x,w,b,y,m,g,st);
if(k==20&&n==32&&i==3)return launch<20,32,32,1>(x,w,b,y,m,g,st);
if(k==22&&n==24&&i==0)return launch<22,24,16,0>(x,w,b,y,m,g,st);
if(k==22&&n==24&&i==1)return launch<22,24,16,1>(x,w,b,y,m,g,st);
if(k==22&&n==24&&i==2)return launch<22,24,32,0>(x,w,b,y,m,g,st);
if(k==22&&n==24&&i==3)return launch<22,24,32,1>(x,w,b,y,m,g,st);
return -1;}
""",
    'libgf463.so': r"""__constant__ unsigned short perm463[2601]={1508,1304,1504,80,1480,1517,1967,1300,1100,1500,1526,2426,335,1485,76,1276,1313,1963,1520,2120,1529,2579,1096,1296,52,89,1322,1939,1976,2422,331,1281,437,1487,1514,1814,845,1457,1495,1507,1516,1519,1916,2069,72,1072,1109,1959,98,1985,2398,2435,57,307,344,1316,1944,2116,1511,1521,1661,2171,1325,2575,1092,1118,2418,2444,131,386,1481,1486,1528,2528,327,1077,92,353,1979,2092,2129,2403,312,433,1283,1310,1810,101,1988,2551,2588,998,1202,1498,1502,1525,2375,841,1291,1303,1312,1315,1453,1912,2065,1112,2112,2138,2438,59,86,347,409,446,1307,1317,1657,1786,1823,1946,1973,2097,2167,29,1479,1121,2571,2447,2597,1509,1522,1559,2222,67,79,88,91,817,854,1429,1466,1888,1925,1954,1966,1975,1978,2041,2078,356,2556,127,382,1277,1282,1324,2524,1355,1505,429,1079,1106,1806,83,93,455,1633,1670,1832,1970,1980,2132,2143,2180,2405,2432,314,341,414,994,1198,1294,1298,1321,1791,2371,837,1087,1099,1108,1111,1449,1908,2061,863,1475,1934,2087,2413,2425,2434,2437,2141,2591,53,58,100,103,140,322,334,343,346,358,395,822,1434,1893,1940,1945,1987,2046,2500,2537,2600,1523,2273,1103,1113,1653,2163,25,1275,1679,2189,2429,2439,1305,1318,1555,2218,70,74,97,338,348,449,970,1007,1174,1211,1638,1826,1957,1961,1984,2099,2126,2148,2347,2384,641,743,1491,1493,123,378,1073,1078,1120,2520,149,404,857,1469,1928,2081,2107,2119,2128,2131,2399,2404,2446,2546,458,1835,2558,2585,108,308,313,355,363,1301,1351,2505,1,38,51,866,1478,1937,1938,2090,2566,2578,2587,2590,1253,1503,1510,1512,1518,1610,1712,2018,990,1090,1094,1117,1194,2367,81,94,1531,1568,1968,1981,2194,2231,1016,1220,1673,2123,2133,2183,2393,2416,2420,2443,325,329,352,416,443,975,1179,1793,1820,2352,1049,1499,1682,2192,2582,2592,77,143,398,424,436,445,448,824,851,1319,1327,1364,1436,1463,1801,1813,1822,1825,1895,1922,1964,2048,2075,2093,2098,2140,2269,2540,21,1071,47,2397,1101,1114,1551,2214,832,844,853,856,1444,1456,1465,1468,1577,1903,1915,1924,1927,2056,2068,2077,2080,2240,2427,2440,6,152,306,407,2549,2552,2557,2599,336,349,637,739,1287,1289,1536,2199,440,450,1010,1214,1640,1667,1817,1827,2110,2114,2137,2150,2177,2387,896,1496,1513,1515,1763,1865,1097,1347,95,848,858,1373,1460,1470,1648,1660,1669,1672,1919,1929,1982,2072,2082,2158,2170,2179,2182,2245,2282,2423,1019,1223,2396,2569,2573,2596,110,137,332,365,392,410,415,457,1249,1299,1306,1308,1314,1332,1606,1708,1787,1792,1834,2014,2507,2534,41,2091,63,65,118,130,139,142,373,385,394,397,613,650,715,752,818,823,865,1045,1295,1430,1435,1477,1571,1889,1894,1936,1950,1952,2042,2047,2089,2121,2134,2234,2515,2527,2536,2539,1664,1674,2174,2184,50,2550,427,431,454,977,1004,1181,1208,1804,1808,1831,2354,2381,1115,2265,1580,2243,2580,2593,2291,2441,75,82,84,90,134,144,350,389,399,835,839,862,985,997,1006,1009,1189,1201,1210,1213,1225,1262,1367,1447,1451,1474,1582,1619,1634,1639,1681,1684,1721,1906,1910,1933,1962,1969,1971,1977,1990,2027,2059,2063,2086,2117,2144,2149,2191,2250,2362,2374,2383,2386,2531,2541,590,1490,633,735,1083,1085,71,659,761,1021,1058,1958,2409,2411,8,35,408,1376,1785,2576,104,109,151,318,320,359,364,406,438,451,618,720,892,1292,1309,1311,1538,1565,1759,1815,1828,1861,2201,2228,2501,2506,2548,1001,1011,1205,1215,1651,1655,1678,2161,2165,2188,2378,2388,16,28,37,40,816,1428,1887,2040,794,1494,1527,2477,1095,1102,1104,1110,1245,1602,1704,2010,846,859,1458,1471,1546,1558,1567,1570,1917,1930,2070,2083,2209,2221,2230,2233,1271,1628,1730,2036,2135,2285,2421,2428,2430,2436,121,125,148,330,337,339,345,376,380,403,434,971,976,1018,1175,1180,1222,1230,1334,1361,1587,1689,1811,1995,2348,2353,2395,2518,2522,2545,1041,1091,1067,2417,32,42,1632,2142,2294,2594,68,85,87,326,653,755,842,868,905,1026,1342,1354,1363,1366,1454,1562,1572,1662,1675,1735,1772,1837,1874,1913,1955,1972,1974,2066,2103,2105,2172,2185,2225,2235,988,992,1015,1192,1196,1219,2365,2369,2392,2,7,49,102,357,662,764,2499,2562,2564,132,145,387,400,586,1286,1532,1537,1579,2195,2200,2242,2529,2542,452,1265,1358,1368,1622,1658,1724,1829,2030,2115,2122,2124,2130,2168,2252,2279,233,692,1483,1492,888,1088,1105,1107,1755,1857,860,914,1061,1472,1781,1883,1931,2084,2111,2260,2272,2281,2284,2414,2431,2433,19,23,46,969,1173,1274,1631,1733,2039,2346,2574,2581,2583,2589,128,323,340,342,383,420,422,620,647,722,749,790,873,999,1012,1203,1216,1290,1323,1328,1333,1375,1549,1553,1576,1740,1797,1799,1842,2212,2216,2239,2376,2389,2473,2525,1070,2570,62,562,599,628,640,649,652,730,742,751,754,828,830,1440,1442,1899,1901,1949,2052,2054,1676,2186,2276,2286,0,432,439,441,447,995,1199,1232,1259,1345,1349,1372,1589,1616,1691,1718,1809,1816,1818,1824,1997,2024,2372,30,43,1530,2193,1560,1573,2223,2236,66,99,146,401,428,644,654,746,756,766,803,840,847,849,855,908,1028,1055,1240,1252,1261,1264,1452,1459,1461,1467,1597,1609,1618,1621,1644,1646,1699,1711,1720,1723,1775,1805,1877,1911,1918,1920,1926,1953,1986,2005,2017,2026,2029,2064,2071,2073,2079,2108,2125,2127,2154,2156,2246,2251,2293,2449,2486,2543,582,1082,608,836,1036,1048,1057,1060,1448,1907,2060,2408,26,917,1326,1784,1886,2567,2584,2586,114,116,229,317,369,371,567,614,619,661,688,716,721,763,1279,1288,1356,1369,1556,2219,2511,2513,1013,1217,1256,1266,1613,1623,1656,1663,1665,1671,1715,1725,2021,2031,2166,2173,2175,2181,2263,2267,2290,2390,488,539,947,1151,1406,1488,1489,1497,1501,1506,1524,2324,786,1086,1119,2469,812,1052,1062,1652,2162,2412,2445,2495,126,133,135,141,321,354,381,388,390,396,425,442,444,631,635,658,733,737,760,771,875,902,981,983,1185,1187,1226,1231,1273,1352,1583,1588,1630,1685,1690,1732,1742,1769,1802,1819,1821,1844,1871,1991,1996,2038,2358,2360,2454,2523,2530,2532,2538,44,2244,55,64,122,205,242,377,602,664,701,833,850,852,883,895,904,907,1022,1027,1069,1445,1462,1464,1574,1750,1762,1771,1774,1852,1864,1873,1876,1904,1921,1923,1942,1951,2057,2074,2076,2102,2237,2274,2287,2519,993,1000,1002,1008,1197,1204,1206,1212,1243,1247,1270,1600,1604,1627,1702,1706,1729,2008,2012,2035,2370,2377,2379,2385,12,14,611,612,714,2561,642,655,744,757,1542,1544,2205,2207,806,899,909,989,1039,1043,1066,1193,1370,1649,1666,1668,1766,1776,1868,1878,2106,2139,2159,2176,2178,2270,2366,2489,284,1484,225,684,1075,1084,251,710,2401,2410,24,31,33,39,815,1224,1581,1683,1989,2498,2565,2598,119,136,138,210,310,319,374,391,393,419,484,535,569,596,638,669,740,869,874,916,943,1147,1254,1267,1284,1285,1293,1297,1302,1320,1338,1340,1402,1554,1561,1563,1569,1611,1624,1713,1726,1736,1741,1783,1796,1838,1843,1885,2019,2032,2217,2224,2226,2232,2320,2516,2533,2535,20,1020,577,589,598,601,827,1050,1063,1439,1550,1898,2051,2213,2288,423,456,773,800,886,890,913,986,1003,1005,1190,1207,1209,1250,1350,1357,1359,1365,1607,1709,1753,1757,1780,1800,1833,1855,1859,1882,2015,2363,2380,2382,2456,2483,60,61,69,73,78,96,245,460,497,511,548,593,603,656,704,758,781,793,802,805,831,864,919,956,1046,1123,1160,1346,1378,1415,1443,1476,1643,1902,1935,1947,1948,1956,1960,1965,1983,2055,2088,2095,2104,2153,2256,2258,2296,2333,2464,2476,2485,2488,17,34,36,254,713,867,1734,1836,2554,2563,113,280,368,563,568,610,624,626,726,728,897,910,1280,1547,1564,1566,1764,1777,1866,1879,2210,2227,2229,2510,797,807,1268,1625,1647,1680,1727,2033,2157,2190,2268,2275,2277,2283,2480,2490,480,531,939,1080,1081,1089,1093,1098,1116,1143,1398,2316,506,557,965,1064,1169,1424,2264,2342,2406,2407,2415,2419,2424,2442,117,150,212,239,315,316,324,328,333,351,372,405,412,421,465,516,580,584,607,636,643,645,651,671,698,738,745,747,753,767,772,814,893,924,980,1128,1184,1236,1238,1343,1360,1362,1383,1593,1595,1695,1697,1760,1789,1798,1862,2001,2003,2301,2357,2450,2455,2497,2514,2547,56,220,232,241,244,256,293,632,679,691,700,703,734,820,829,1032,1034,1432,1441,1891,1900,1943,2044,2053,784,788,811,984,1017,1188,1221,1248,1255,1257,1263,1605,1612,1614,1620,1707,1714,1716,1722,2013,2020,2022,2028,2361,2394,2467,2471,2494,11,561,591,604,1541,2204,236,246,500,551,695,705,911,959,1044,1051,1053,1059,1163,1244,1418,1601,1636,1645,1703,1778,1880,2009,2100,2101,2109,2113,2118,2136,2146,2155,2261,2278,2280,2336,276,1076,302,1040,2402,15,48,509,560,765,968,1172,1427,2345,2448,2559,2560,2568,2572,2577,2595,106,115,206,211,253,261,311,361,370,587,629,646,648,665,670,712,731,748,750,795,808,879,881,1337,1545,1578,1746,1748,1848,1850,2208,2241,2478,2491,2503,2512,223,227,250,417,418,426,430,435,453,467,494,518,545,682,686,709,791,891,898,900,906,926,953,973,982,1130,1157,1177,1186,1241,1258,1260,1341,1374,1385,1412,1598,1615,1617,1700,1717,1719,1758,1765,1767,1773,1794,1795,1803,1807,1812,1830,1860,1867,1869,1875,2006,2023,2025,2303,2330,2350,2359,2474,296,475,487,496,499,526,538,547,550,605,825,826,834,838,843,861,887,934,946,955,958,1037,1054,1056,1138,1150,1159,1162,1393,1405,1414,1417,1437,1438,1446,1450,1455,1473,1754,1856,1896,1897,1905,1909,1914,1932,2049,2050,2058,2062,2067,2085,2096,2255,2311,2323,2332,2335,4,13,204,305,663,2555,234,247,573,575,623,693,706,725,1534,1543,2197,2206,491,501,542,552,809,950,960,1154,1164,1409,1419,1641,1642,1650,1654,1659,1677,2151,2152,2160,2164,2169,2187,2259,2292,2327,2337,2492,182,1482,111,112,120,124,129,147,230,263,290,366,367,375,379,384,402,413,461,466,508,512,517,559,585,592,594,600,627,660,689,729,762,777,779,884,901,903,920,925,967,1124,1129,1171,1235,1330,1339,1379,1384,1426,1592,1694,1751,1768,1770,1790,1853,1870,1872,2000,2297,2302,2344,2460,2462,2508,2509,2517,2521,2526,2544,271,283,292,295,581,821,1031,1433,1892,2045,478,482,505,529,533,556,789,796,798,804,937,941,964,978,979,987,991,996,1014,1141,1145,1168,1182,1183,1191,1195,1200,1218,1239,1272,1396,1400,1423,1596,1629,1698,1731,2004,2037,2314,2318,2341,2355,2356,2364,2368,2373,2391,2472,2479,2481,2487,248,287,297,707,785,1035,1068,1637,2147,2248,2257,2468,9,10,18,22,27,45,459,510,918,1122,1377,2295,107,178,216,218,257,262,304,362,489,502,540,553,578,595,597,616,625,675,677,718,727,878,948,961,1152,1165,1278,1407,1420,1539,1540,1548,1552,1557,1575,1745,1847,2202,2203,2211,2215,2220,2238,2325,2338,2504,228,235,237,243,274,278,301,485,536,687,694,696,702,782,799,801,882,915,944,974,1148,1178,1228,1237,1335,1336,1344,1348,1353,1371,1403,1585,1594,1687,1696,1749,1782,1851,1884,1993,2002,2321,2351,2465,2482,2484,54,154,191,224,683,1024,1033,1941,5,255,285,298,572,1535,2198,503,554,962,1166,1421,2253,2254,2262,2266,2271,2289,2339,174,1074,200,2400,159,221,238,240,281,309,471,473,522,524,576,609,621,622,630,634,639,657,680,697,699,723,724,732,736,741,759,776,871,880,930,932,1134,1136,1331,1389,1391,1738,1747,1840,1849,2307,2309,2459,483,490,492,498,534,541,543,549,780,813,942,949,951,957,1146,1153,1155,1161,1233,1234,1242,1246,1251,1269,1401,1408,1410,1416,1590,1591,1599,1603,1608,1626,1692,1693,1701,1705,1710,1728,1998,1999,2007,2011,2016,2034,2319,2326,2328,2334,2463,2496,194,299,479,530,938,1029,1030,1038,1042,1047,1065,1142,1397,2094,2249,2315,203,2553,215,267,269,565,574,617,674,719,161,188,219,252,279,286,288,294,411,476,493,495,527,544,546,678,711,769,778,876,877,885,889,894,912,935,952,954,1139,1156,1158,1229,1394,1411,1413,1586,1688,1743,1744,1752,1756,1761,1779,1788,1845,1846,1854,1858,1863,1881,1994,2312,2329,2331,2452,2461,169,181,190,193,275,819,1025,1431,1890,2043,185,195,1635,2145,105,155,160,202,208,217,272,289,291,360,470,521,570,571,579,583,588,606,667,676,872,929,1133,1388,1739,1841,2306,2502,172,176,199,474,507,525,558,774,775,783,787,792,810,933,966,972,1137,1170,1176,1392,1425,2310,2343,2349,2457,2458,2466,2470,2475,2493,3,153,183,196,266,566,1533,2196,179,213,214,222,226,231,249,270,303,463,472,514,523,672,673,681,685,690,708,770,922,931,1126,1135,1329,1381,1390,2299,2308,2453,197,2247,165,167,209,259,268,615,668,717,177,184,186,192,468,469,477,481,486,504,519,520,528,532,537,555,927,928,936,940,945,963,1131,1132,1140,1144,1149,1167,1227,1386,1387,1395,1399,1404,1422,1584,1686,1992,2304,2305,2313,2317,2322,2340,173,1023,170,187,189,264,265,273,277,282,300,464,515,870,923,1127,1382,1737,1839,2300,164,260,564,168,201,768,2451,157,166,207,666,162,163,171,175,180,198,462,513,921,1125,1380,2298,158,258,156};
#include <type_traits>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using h2=__half2;
template<int T,int LDW,int F,int Occ>
__global__ void __launch_bounds__(T*7,Occ) work458(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m,int start){
    int g=perm463[start+blockIdx.y],tid=threadIdx.x,row=tid%T,outer=tid/T,base=blockIdx.x*T;
    constexpr int H=T*7,D=4*H,L=7*D;
    extern __shared__ __align__(16) h2 cache417[];
    X+=g*m*112;
    Y+=g*m*112;
    W+=g*4802;
    B+=g*196;
    float2 *cw=(float2*)(cache417+L);


    #pragma unroll 4
    for(int i=tid;i<4802;i+=H){
        auto f=__half22float2(W[i]);
        if constexpr(LDW==0)cw[i]=f;
        if constexpr(LDW==1)cw[(i/7)*8+i%7]=f;
        if constexpr(LDW==2)cw[i%7<6?i/7*6+i%7:4116+i/7]=f;
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        auto a=X+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        h2 u=a[0],b=a[14],c=a[56*m],d=a[56*m+14],h=__hsub2(c,u);
        auto v=cache417+j*H+tid;
        v[0]=u;v[D]=b;v[2*D]=__hsub2(b,h);v[3*D]=d;v[4*D]=c;v[5*D]=h;v[6*D]=__hsub2(d,h);
    }
    
    __syncthreads();
    auto w=cw+outer*(LDW==2?588:(LDW==1?784:686));
    auto a=cache417+outer*D+row*7;
    using R=typename std::conditional<F,float2,h2>::type;
    R out[4][7];
    #pragma unroll
    for(int i=0;i<2;i++)for(int j=0;j<7;j++){
        auto e=reinterpret_cast<const float2*>(B)[outer*14+i*7+j];
        if constexpr(F)out[i*2][j]=e;else out[i*2][j]=__float22half2_rn(e);
    }
    auto dot=[&](int z,int k,h2 x,int p){
        #pragma unroll
        for(int l=0;l<2;l++){
            auto d=l?x.y:x.x;

            int col=((z*7+k)*2+l);
            auto add=[&](int n,float2 v){
                out[p][n].x=__fmaf_rn(__half2float(d),v.x,out[p][n].x);
                out[p][n].y=__fmaf_rn(__half2float(d),v.y,out[p][n].y);
            };
            if constexpr(LDW==0){
                #pragma unroll
                for(int n=0;n<7;n++)add(n,w[col*7+n]);
            }else{
                #pragma unroll
                for(int n=0;n<3;n++){
                    float4 f=((float4*)w)[col*(LDW==2?3:4)+n];
                    add(2*n,make_float2(f.x,f.y));
                    add(2*n+1,make_float2(f.z,f.w));
                }
                add(6,LDW==2?cw[4116+outer*98+col]:w[col*8+6]);
            }
        }
    };
    h2 t[7],s[7];
    #pragma unroll
    for(int k=0;k<7;k++){
        h2 u=a[k],c=a[2*H+k];
        t[k]=__hsub2(c,u);
        dot(0,k,u,0);dot(4,k,c,2);
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        if constexpr(F)out[1][j]=make_float2(out[0][j].x+out[2][j].x,out[0][j].y+out[2][j].y);
        else out[1][j]=__hadd2(out[0][j],out[2][j]);
    }
    #pragma unroll
    for(int k=0;k<7;k++){
        auto u=a[H+k],v=a[3*H+k],q=t[k];
        dot(1,k,u,0);dot(3,k,v,2);dot(5,k,q,1);
        t[k]=__hsub2(u,q);s[k]=__hsub2(v,q);
    }
    #pragma unroll
    for(int j=0;j<7;j++)out[3][j]=out[1][j];
    #pragma unroll
    for(int k=0;k<7;k++){dot(2,k,t[k],1);dot(6,k,s[k],3);}
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++)for(int j=0;j<7;j++){
        if constexpr(F)a[i*H+j]=__float22half2_rn(out[i][j]);
        else a[i*H+j]=out[i][j];
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++){
        auto dst=Y+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        auto v=cache417+j*H+tid;
        h2 z=__hadd2(__hadd2(v[0],v[4*D]),v[5*D]);
        dst[0]=__hadd2(v[0],v[D]);dst[14]=__hadd2(v[2*D],z);
        dst[56*m]=__hadd2(v[3*D],v[4*D]);dst[56*m+14]=__hadd2(z,v[6*D]);
    }
}
template<int T,int L,int F,int Occ>
int launch458(h2*x,h2*w,float*b,h2*y,int m,int start,int size,cudaStream_t st){
    constexpr int sz=4*(T*196+2*(L==1?5488:4802));
    if(m%T)return -1;
    static int rc=cudaFuncSetAttribute(work458<T,L,F,Occ>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    work458<T,L,F,Occ><<<dim3(m/T,size),T*7,sz,st>>>(x,w,b,y,m,start);
    return cudaGetLastError();
}

template<int T,int LDW,int F>
__global__ void prod(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m,int start){
    int g=perm463[start+blockIdx.y],tid=threadIdx.x,row=tid%T,outer=tid/T,base=blockIdx.x*T;
    constexpr int H=T*7,D=4*H,L=7*D;
    extern __shared__ __align__(16) h2 cache417[];
    X+=g*m*112;
    Y+=g*m*112;
    W+=g*4802;
    B+=g*196;
    h2 *cw=cache417+L;
    if constexpr(LDW){
        for(int i=tid;i<2401;i+=H){
            unsigned a=__cvta_generic_to_shared(cw+2*i);
            asm volatile("cp.async.ca.shared.global [%0],[%1],8;"::"r"(a),"l"(W+2*i):"memory");
        }
        asm volatile("cp.async.commit_group;");
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        auto a=X+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        h2 u=a[0],b=a[14],c=a[56*m],d=a[56*m+14],h=__hsub2(c,u);
        auto v=cache417+j*H+tid;
        v[0]=u;v[D]=b;v[2*D]=__hsub2(b,h);v[3*D]=d;v[4*D]=c;v[5*D]=h;v[6*D]=__hsub2(d,h);
    }
    if constexpr(LDW)asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    auto w=(LDW?cw:W)+outer*686;
    auto a=cache417+outer*D+row*7;
    using R=typename std::conditional<F,float2,h2>::type;
    R out[4][7];
    #pragma unroll
    for(int i=0;i<2;i++)for(int j=0;j<7;j++){
        auto e=reinterpret_cast<const float2*>(B)[outer*14+i*7+j];
        if constexpr(F)out[i*2][j]=e;else out[i*2][j]=__float22half2_rn(e);
    }
    auto dot=[&](int z,int k,h2 x,int p){
        #pragma unroll
        for(int l=0;l<2;l++){
            auto d=l?x.y:x.x;
            #pragma unroll
            for(int n=0;n<7;n++){
                auto v=w[((z*7+k)*2+l)*7+n];
                if constexpr(F){
                    auto vv=__half22float2(v);
                    out[p][n].x=__fmaf_rn(__half2float(d),vv.x,out[p][n].x);
                    out[p][n].y=__fmaf_rn(__half2float(d),vv.y,out[p][n].y);
                }else out[p][n]=__hfma2(__half2half2(d),v,out[p][n]);
            }
        }
    };
    h2 t[7],s[7];
    #pragma unroll
    for(int k=0;k<7;k++){
        h2 u=a[k],c=a[2*H+k];
        t[k]=__hsub2(c,u);
        dot(0,k,u,0);dot(4,k,c,2);
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        if constexpr(F)out[1][j]=make_float2(out[0][j].x+out[2][j].x,out[0][j].y+out[2][j].y);
        else out[1][j]=__hadd2(out[0][j],out[2][j]);
    }
    #pragma unroll
    for(int k=0;k<7;k++){
        auto u=a[H+k],v=a[3*H+k],q=t[k];
        dot(1,k,u,0);dot(3,k,v,2);dot(5,k,q,1);
        t[k]=__hsub2(u,q);s[k]=__hsub2(v,q);
    }
    #pragma unroll
    for(int j=0;j<7;j++)out[3][j]=out[1][j];
    #pragma unroll
    for(int k=0;k<7;k++){dot(2,k,t[k],1);dot(6,k,s[k],3);}
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++)for(int j=0;j<7;j++){
        if constexpr(F)a[i*H+j]=__float22half2_rn(out[i][j]);
        else a[i*H+j]=out[i][j];
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++){
        auto dst=Y+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        auto v=cache417+j*H+tid;
        h2 z=__hadd2(__hadd2(v[0],v[4*D]),v[5*D]);
        dst[0]=__hadd2(v[0],v[D]);dst[14]=__hadd2(v[2*D],z);
        dst[56*m]=__hadd2(v[3*D],v[4*D]);dst[56*m+14]=__hadd2(z,v[6*D]);
    }
}
template<int T,int L,int F>
int launch(h2*x,h2*w,float*b,h2*y,int m,int start,int size,cudaStream_t st){
    constexpr int sz=4*(T*196+L*4802);
    if(m%T)return -1;
    static int rc=cudaFuncSetAttribute(prod<T,L,F>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    prod<T,L,F><<<dim3(m/T,size),T*7,sz,st>>>(x,w,b,y,m,start);
    return cudaGetLastError();
}

extern "C" int prod463(h2*x,h2*w,float*b,h2*y,int m,int top,cudaStream_t st){
    if(top<0||top>2601||m%16)return -1;
    if(top>0){
        int rc=m%32?launch458<16,0,1,4>(x,w,b,y,m,0,top,st):launch458<32,0,1,3>(x,w,b,y,m,0,top,st);
        if(rc)return rc;
    }
    if(top==2601)return 0;
    return m%32?launch<16,1,0>(x,w,b,y,m,top,2601-top,st):launch<32,1,0>(x,w,b,y,m,top,2601-top,st);
}
""",
    'libgf466.so': r"""__constant__ unsigned short perm466[2601]={1508,1304,1504,80,1480,1517,1967,1300,1100,1500,1526,2426,335,1485,76,1276,1313,1963,1520,2120,1529,2579,1096,1296,52,89,1322,1939,1976,2422,331,1281,437,1487,1514,1814,845,1457,1495,1507,1516,1519,1916,2069,72,1072,1109,1959,98,1985,2398,2435,57,307,344,1316,1944,2116,1511,1521,1661,2171,1325,2575,1092,1118,2418,2444,131,386,1481,1486,1528,2528,327,1077,92,353,1979,2092,2129,2403,312,433,1283,1310,1810,101,1988,2551,2588,998,1202,1498,1502,1525,2375,841,1291,1303,1312,1315,1453,1912,2065,1112,2112,2138,2438,59,86,347,409,446,1307,1317,1657,1786,1823,1946,1973,2097,2167,29,1479,1121,2571,2447,2597,1509,1522,1559,2222,67,79,88,91,817,854,1429,1466,1888,1925,1954,1966,1975,1978,2041,2078,356,2556,127,382,1277,1282,1324,2524,1355,1505,429,1079,1106,1806,83,93,455,1633,1670,1832,1970,1980,2132,2143,2180,2405,2432,314,341,414,994,1198,1294,1298,1321,1791,2371,837,1087,1099,1108,1111,1449,1908,2061,863,1475,1934,2087,2413,2425,2434,2437,2141,2591,53,58,100,103,140,322,334,343,346,358,395,822,1434,1893,1940,1945,1987,2046,2500,2537,2600,1523,2273,1103,1113,1653,2163,25,1275,1679,2189,2429,2439,1305,1318,1555,2218,70,74,97,338,348,449,970,1007,1174,1211,1638,1826,1957,1961,1984,2099,2126,2148,2347,2384,641,743,1491,1493,123,378,1073,1078,1120,2520,149,404,857,1469,1928,2081,2107,2119,2128,2131,2399,2404,2446,2546,458,1835,2558,2585,108,308,313,355,363,1301,1351,2505,1,38,51,866,1478,1937,1938,2090,2566,2578,2587,2590,1253,1503,1510,1512,1518,1610,1712,2018,990,1090,1094,1117,1194,2367,81,94,1531,1568,1968,1981,2194,2231,1016,1220,1673,2123,2133,2183,2393,2416,2420,2443,325,329,352,416,443,975,1179,1793,1820,2352,1049,1499,1682,2192,2582,2592,77,143,398,424,436,445,448,824,851,1319,1327,1364,1436,1463,1801,1813,1822,1825,1895,1922,1964,2048,2075,2093,2098,2140,2269,2540,21,1071,47,2397,1101,1114,1551,2214,832,844,853,856,1444,1456,1465,1468,1577,1903,1915,1924,1927,2056,2068,2077,2080,2240,2427,2440,6,152,306,407,2549,2552,2557,2599,336,349,637,739,1287,1289,1536,2199,440,450,1010,1214,1640,1667,1817,1827,2110,2114,2137,2150,2177,2387,896,1496,1513,1515,1763,1865,1097,1347,95,848,858,1373,1460,1470,1648,1660,1669,1672,1919,1929,1982,2072,2082,2158,2170,2179,2182,2245,2282,2423,1019,1223,2396,2569,2573,2596,110,137,332,365,392,410,415,457,1249,1299,1306,1308,1314,1332,1606,1708,1787,1792,1834,2014,2507,2534,41,2091,63,65,118,130,139,142,373,385,394,397,613,650,715,752,818,823,865,1045,1295,1430,1435,1477,1571,1889,1894,1936,1950,1952,2042,2047,2089,2121,2134,2234,2515,2527,2536,2539,1664,1674,2174,2184,50,2550,427,431,454,977,1004,1181,1208,1804,1808,1831,2354,2381,1115,2265,1580,2243,2580,2593,2291,2441,75,82,84,90,134,144,350,389,399,835,839,862,985,997,1006,1009,1189,1201,1210,1213,1225,1262,1367,1447,1451,1474,1582,1619,1634,1639,1681,1684,1721,1906,1910,1933,1962,1969,1971,1977,1990,2027,2059,2063,2086,2117,2144,2149,2191,2250,2362,2374,2383,2386,2531,2541,590,1490,633,735,1083,1085,71,659,761,1021,1058,1958,2409,2411,8,35,408,1376,1785,2576,104,109,151,318,320,359,364,406,438,451,618,720,892,1292,1309,1311,1538,1565,1759,1815,1828,1861,2201,2228,2501,2506,2548,1001,1011,1205,1215,1651,1655,1678,2161,2165,2188,2378,2388,16,28,37,40,816,1428,1887,2040,794,1494,1527,2477,1095,1102,1104,1110,1245,1602,1704,2010,846,859,1458,1471,1546,1558,1567,1570,1917,1930,2070,2083,2209,2221,2230,2233,1271,1628,1730,2036,2135,2285,2421,2428,2430,2436,121,125,148,330,337,339,345,376,380,403,434,971,976,1018,1175,1180,1222,1230,1334,1361,1587,1689,1811,1995,2348,2353,2395,2518,2522,2545,1041,1091,1067,2417,32,42,1632,2142,2294,2594,68,85,87,326,653,755,842,868,905,1026,1342,1354,1363,1366,1454,1562,1572,1662,1675,1735,1772,1837,1874,1913,1955,1972,1974,2066,2103,2105,2172,2185,2225,2235,988,992,1015,1192,1196,1219,2365,2369,2392,2,7,49,102,357,662,764,2499,2562,2564,132,145,387,400,586,1286,1532,1537,1579,2195,2200,2242,2529,2542,452,1265,1358,1368,1622,1658,1724,1829,2030,2115,2122,2124,2130,2168,2252,2279,233,692,1483,1492,888,1088,1105,1107,1755,1857,860,914,1061,1472,1781,1883,1931,2084,2111,2260,2272,2281,2284,2414,2431,2433,19,23,46,969,1173,1274,1631,1733,2039,2346,2574,2581,2583,2589,128,323,340,342,383,420,422,620,647,722,749,790,873,999,1012,1203,1216,1290,1323,1328,1333,1375,1549,1553,1576,1740,1797,1799,1842,2212,2216,2239,2376,2389,2473,2525,1070,2570,62,562,599,628,640,649,652,730,742,751,754,828,830,1440,1442,1899,1901,1949,2052,2054,1676,2186,2276,2286,0,432,439,441,447,995,1199,1232,1259,1345,1349,1372,1589,1616,1691,1718,1809,1816,1818,1824,1997,2024,2372,30,43,1530,2193,1560,1573,2223,2236,66,99,146,401,428,644,654,746,756,766,803,840,847,849,855,908,1028,1055,1240,1252,1261,1264,1452,1459,1461,1467,1597,1609,1618,1621,1644,1646,1699,1711,1720,1723,1775,1805,1877,1911,1918,1920,1926,1953,1986,2005,2017,2026,2029,2064,2071,2073,2079,2108,2125,2127,2154,2156,2246,2251,2293,2449,2486,2543,582,1082,608,836,1036,1048,1057,1060,1448,1907,2060,2408,26,917,1326,1784,1886,2567,2584,2586,114,116,229,317,369,371,567,614,619,661,688,716,721,763,1279,1288,1356,1369,1556,2219,2511,2513,1013,1217,1256,1266,1613,1623,1656,1663,1665,1671,1715,1725,2021,2031,2166,2173,2175,2181,2263,2267,2290,2390,488,539,947,1151,1406,1488,1489,1497,1501,1506,1524,2324,786,1086,1119,2469,812,1052,1062,1652,2162,2412,2445,2495,126,133,135,141,321,354,381,388,390,396,425,442,444,631,635,658,733,737,760,771,875,902,981,983,1185,1187,1226,1231,1273,1352,1583,1588,1630,1685,1690,1732,1742,1769,1802,1819,1821,1844,1871,1991,1996,2038,2358,2360,2454,2523,2530,2532,2538,44,2244,55,64,122,205,242,377,602,664,701,833,850,852,883,895,904,907,1022,1027,1069,1445,1462,1464,1574,1750,1762,1771,1774,1852,1864,1873,1876,1904,1921,1923,1942,1951,2057,2074,2076,2102,2237,2274,2287,2519,993,1000,1002,1008,1197,1204,1206,1212,1243,1247,1270,1600,1604,1627,1702,1706,1729,2008,2012,2035,2370,2377,2379,2385,12,14,611,612,714,2561,642,655,744,757,1542,1544,2205,2207,806,899,909,989,1039,1043,1066,1193,1370,1649,1666,1668,1766,1776,1868,1878,2106,2139,2159,2176,2178,2270,2366,2489,284,1484,225,684,1075,1084,251,710,2401,2410,24,31,33,39,815,1224,1581,1683,1989,2498,2565,2598,119,136,138,210,310,319,374,391,393,419,484,535,569,596,638,669,740,869,874,916,943,1147,1254,1267,1284,1285,1293,1297,1302,1320,1338,1340,1402,1554,1561,1563,1569,1611,1624,1713,1726,1736,1741,1783,1796,1838,1843,1885,2019,2032,2217,2224,2226,2232,2320,2516,2533,2535,20,1020,577,589,598,601,827,1050,1063,1439,1550,1898,2051,2213,2288,423,456,773,800,886,890,913,986,1003,1005,1190,1207,1209,1250,1350,1357,1359,1365,1607,1709,1753,1757,1780,1800,1833,1855,1859,1882,2015,2363,2380,2382,2456,2483,60,61,69,73,78,96,245,460,497,511,548,593,603,656,704,758,781,793,802,805,831,864,919,956,1046,1123,1160,1346,1378,1415,1443,1476,1643,1902,1935,1947,1948,1956,1960,1965,1983,2055,2088,2095,2104,2153,2256,2258,2296,2333,2464,2476,2485,2488,17,34,36,254,713,867,1734,1836,2554,2563,113,280,368,563,568,610,624,626,726,728,897,910,1280,1547,1564,1566,1764,1777,1866,1879,2210,2227,2229,2510,797,807,1268,1625,1647,1680,1727,2033,2157,2190,2268,2275,2277,2283,2480,2490,480,531,939,1080,1081,1089,1093,1098,1116,1143,1398,2316,506,557,965,1064,1169,1424,2264,2342,2406,2407,2415,2419,2424,2442,117,150,212,239,315,316,324,328,333,351,372,405,412,421,465,516,580,584,607,636,643,645,651,671,698,738,745,747,753,767,772,814,893,924,980,1128,1184,1236,1238,1343,1360,1362,1383,1593,1595,1695,1697,1760,1789,1798,1862,2001,2003,2301,2357,2450,2455,2497,2514,2547,56,220,232,241,244,256,293,632,679,691,700,703,734,820,829,1032,1034,1432,1441,1891,1900,1943,2044,2053,784,788,811,984,1017,1188,1221,1248,1255,1257,1263,1605,1612,1614,1620,1707,1714,1716,1722,2013,2020,2022,2028,2361,2394,2467,2471,2494,11,561,591,604,1541,2204,236,246,500,551,695,705,911,959,1044,1051,1053,1059,1163,1244,1418,1601,1636,1645,1703,1778,1880,2009,2100,2101,2109,2113,2118,2136,2146,2155,2261,2278,2280,2336,276,1076,302,1040,2402,15,48,509,560,765,968,1172,1427,2345,2448,2559,2560,2568,2572,2577,2595,106,115,206,211,253,261,311,361,370,587,629,646,648,665,670,712,731,748,750,795,808,879,881,1337,1545,1578,1746,1748,1848,1850,2208,2241,2478,2491,2503,2512,223,227,250,417,418,426,430,435,453,467,494,518,545,682,686,709,791,891,898,900,906,926,953,973,982,1130,1157,1177,1186,1241,1258,1260,1341,1374,1385,1412,1598,1615,1617,1700,1717,1719,1758,1765,1767,1773,1794,1795,1803,1807,1812,1830,1860,1867,1869,1875,2006,2023,2025,2303,2330,2350,2359,2474,296,475,487,496,499,526,538,547,550,605,825,826,834,838,843,861,887,934,946,955,958,1037,1054,1056,1138,1150,1159,1162,1393,1405,1414,1417,1437,1438,1446,1450,1455,1473,1754,1856,1896,1897,1905,1909,1914,1932,2049,2050,2058,2062,2067,2085,2096,2255,2311,2323,2332,2335,4,13,204,305,663,2555,234,247,573,575,623,693,706,725,1534,1543,2197,2206,491,501,542,552,809,950,960,1154,1164,1409,1419,1641,1642,1650,1654,1659,1677,2151,2152,2160,2164,2169,2187,2259,2292,2327,2337,2492,182,1482,111,112,120,124,129,147,230,263,290,366,367,375,379,384,402,413,461,466,508,512,517,559,585,592,594,600,627,660,689,729,762,777,779,884,901,903,920,925,967,1124,1129,1171,1235,1330,1339,1379,1384,1426,1592,1694,1751,1768,1770,1790,1853,1870,1872,2000,2297,2302,2344,2460,2462,2508,2509,2517,2521,2526,2544,271,283,292,295,581,821,1031,1433,1892,2045,478,482,505,529,533,556,789,796,798,804,937,941,964,978,979,987,991,996,1014,1141,1145,1168,1182,1183,1191,1195,1200,1218,1239,1272,1396,1400,1423,1596,1629,1698,1731,2004,2037,2314,2318,2341,2355,2356,2364,2368,2373,2391,2472,2479,2481,2487,248,287,297,707,785,1035,1068,1637,2147,2248,2257,2468,9,10,18,22,27,45,459,510,918,1122,1377,2295,107,178,216,218,257,262,304,362,489,502,540,553,578,595,597,616,625,675,677,718,727,878,948,961,1152,1165,1278,1407,1420,1539,1540,1548,1552,1557,1575,1745,1847,2202,2203,2211,2215,2220,2238,2325,2338,2504,228,235,237,243,274,278,301,485,536,687,694,696,702,782,799,801,882,915,944,974,1148,1178,1228,1237,1335,1336,1344,1348,1353,1371,1403,1585,1594,1687,1696,1749,1782,1851,1884,1993,2002,2321,2351,2465,2482,2484,54,154,191,224,683,1024,1033,1941,5,255,285,298,572,1535,2198,503,554,962,1166,1421,2253,2254,2262,2266,2271,2289,2339,174,1074,200,2400,159,221,238,240,281,309,471,473,522,524,576,609,621,622,630,634,639,657,680,697,699,723,724,732,736,741,759,776,871,880,930,932,1134,1136,1331,1389,1391,1738,1747,1840,1849,2307,2309,2459,483,490,492,498,534,541,543,549,780,813,942,949,951,957,1146,1153,1155,1161,1233,1234,1242,1246,1251,1269,1401,1408,1410,1416,1590,1591,1599,1603,1608,1626,1692,1693,1701,1705,1710,1728,1998,1999,2007,2011,2016,2034,2319,2326,2328,2334,2463,2496,194,299,479,530,938,1029,1030,1038,1042,1047,1065,1142,1397,2094,2249,2315,203,2553,215,267,269,565,574,617,674,719,161,188,219,252,279,286,288,294,411,476,493,495,527,544,546,678,711,769,778,876,877,885,889,894,912,935,952,954,1139,1156,1158,1229,1394,1411,1413,1586,1688,1743,1744,1752,1756,1761,1779,1788,1845,1846,1854,1858,1863,1881,1994,2312,2329,2331,2452,2461,169,181,190,193,275,819,1025,1431,1890,2043,185,195,1635,2145,105,155,160,202,208,217,272,289,291,360,470,521,570,571,579,583,588,606,667,676,872,929,1133,1388,1739,1841,2306,2502,172,176,199,474,507,525,558,774,775,783,787,792,810,933,966,972,1137,1170,1176,1392,1425,2310,2343,2349,2457,2458,2466,2470,2475,2493,3,153,183,196,266,566,1533,2196,179,213,214,222,226,231,249,270,303,463,472,514,523,672,673,681,685,690,708,770,922,931,1126,1135,1329,1381,1390,2299,2308,2453,197,2247,165,167,209,259,268,615,668,717,177,184,186,192,468,469,477,481,486,504,519,520,528,532,537,555,927,928,936,940,945,963,1131,1132,1140,1144,1149,1167,1227,1386,1387,1395,1399,1404,1422,1584,1686,1992,2304,2305,2313,2317,2322,2340,173,1023,170,187,189,264,265,273,277,282,300,464,515,870,923,1127,1382,1737,1839,2300,164,260,564,168,201,768,2451,157,166,207,666,162,163,171,175,180,198,462,513,921,1125,1380,2298,158,258,156};
#include <type_traits>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using h2=__half2;
template<int T,int LDW,int F,int Occ>
__global__ void __launch_bounds__(T*7,Occ) work466(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m,int start){
    int g=perm466[start+blockIdx.y],tid=threadIdx.x,row=tid%T,outer=tid/T,base=blockIdx.x*T;
    constexpr int H=T*7,D=4*H,L=7*D;
    extern __shared__ __align__(16) h2 cache417[];
    X+=g*m*112;
    Y+=g*m*112;
    W+=g*4802;
    B+=g*196;
    float2 *cw=(float2*)(cache417+L);


    #pragma unroll 4
    for(int i=tid;i<4802;i+=H){
        auto f=__half22float2(W[i]);
        if constexpr(LDW==0)cw[i]=f;
        if constexpr(LDW==1)cw[(i/7)*8+i%7]=f;
        if constexpr(LDW==2)cw[i%7<6?i/7*6+i%7:4116+i/7]=f;
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        if(base+tid/7>=m)continue;
        auto a=X+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        h2 u=a[0],b=a[14],c=a[56*m],d=a[56*m+14],h=__hsub2(c,u);
        auto v=cache417+j*H+tid;
        v[0]=u;v[D]=b;v[2*D]=__hsub2(b,h);v[3*D]=d;v[4*D]=c;v[5*D]=h;v[6*D]=__hsub2(d,h);
    }
    
    __syncthreads();
    auto w=cw+outer*(LDW==2?588:(LDW==1?784:686));
    auto a=cache417+outer*D+row*7;
    if(base+row<m){
    using R=typename std::conditional<F,float2,h2>::type;
    R out[4][7];
    #pragma unroll
    for(int i=0;i<2;i++)for(int j=0;j<7;j++){
        auto e=reinterpret_cast<const float2*>(B)[outer*14+i*7+j];
        if constexpr(F)out[i*2][j]=e;else out[i*2][j]=__float22half2_rn(e);
    }
    auto dot=[&](int z,int k,h2 x,int p){
        #pragma unroll
        for(int l=0;l<2;l++){
            auto d=l?x.y:x.x;

            int col=((z*7+k)*2+l);
            auto add=[&](int n,float2 v){
                out[p][n].x=__fmaf_rn(__half2float(d),v.x,out[p][n].x);
                out[p][n].y=__fmaf_rn(__half2float(d),v.y,out[p][n].y);
            };
            if constexpr(LDW==0){
                #pragma unroll
                for(int n=0;n<7;n++)add(n,w[col*7+n]);
            }else{
                #pragma unroll
                for(int n=0;n<3;n++){
                    float4 f=((float4*)w)[col*(LDW==2?3:4)+n];
                    add(2*n,make_float2(f.x,f.y));
                    add(2*n+1,make_float2(f.z,f.w));
                }
                add(6,LDW==2?cw[4116+outer*98+col]:w[col*8+6]);
            }
        }
    };
    h2 t[7],s[7];
    #pragma unroll
    for(int k=0;k<7;k++){
        h2 u=a[k],c=a[2*H+k];
        t[k]=__hsub2(c,u);
        dot(0,k,u,0);dot(4,k,c,2);
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        if constexpr(F)out[1][j]=make_float2(out[0][j].x+out[2][j].x,out[0][j].y+out[2][j].y);
        else out[1][j]=__hadd2(out[0][j],out[2][j]);
    }
    #pragma unroll
    for(int k=0;k<7;k++){
        auto u=a[H+k],v=a[3*H+k],q=t[k];
        dot(1,k,u,0);dot(3,k,v,2);dot(5,k,q,1);
        t[k]=__hsub2(u,q);s[k]=__hsub2(v,q);
    }
    #pragma unroll
    for(int j=0;j<7;j++)out[3][j]=out[1][j];
    #pragma unroll
    for(int k=0;k<7;k++){dot(2,k,t[k],1);dot(6,k,s[k],3);}

    #pragma unroll
    for(int i=0;i<4;i++)for(int j=0;j<7;j++){
        if constexpr(F)a[i*H+j]=__float22half2_rn(out[i][j]);
        else a[i*H+j]=out[i][j];
    }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++){
        if(base+tid/7>=m)continue;
        auto dst=Y+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        auto v=cache417+j*H+tid;
        h2 z=__hadd2(__hadd2(v[0],v[4*D]),v[5*D]);
        dst[0]=__hadd2(v[0],v[D]);dst[14]=__hadd2(v[2*D],z);
        dst[56*m]=__hadd2(v[3*D],v[4*D]);dst[56*m+14]=__hadd2(z,v[6*D]);
    }
}
template<int T,int L,int F,int Occ>
int high466(h2*x,h2*w,float*b,h2*y,int m,int start,int size,cudaStream_t st){
    constexpr int sz=4*(T*196+2*(L==1?5488:4802));
    
    static int rc=cudaFuncSetAttribute(work466<T,L,F,Occ>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    work466<T,L,F,Occ><<<dim3((m+T-1)/T,size),T*7,sz,st>>>(x,w,b,y,m,start);
    return cudaGetLastError();
}

template<int T,int LDW,int F>
__global__ void lowkernel466(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m,int start){
    int g=perm466[start+blockIdx.y],tid=threadIdx.x,row=tid%T,outer=tid/T,base=blockIdx.x*T;
    constexpr int H=T*7,D=4*H,L=7*D;
    extern __shared__ __align__(16) h2 cache417[];
    X+=g*m*112;
    Y+=g*m*112;
    W+=g*4802;
    B+=g*196;
    h2 *cw=cache417+L;
    if constexpr(LDW){
        for(int i=tid;i<2401;i+=H){
            unsigned a=__cvta_generic_to_shared(cw+2*i);
            asm volatile("cp.async.ca.shared.global [%0],[%1],8;"::"r"(a),"l"(W+2*i):"memory");
        }
        asm volatile("cp.async.commit_group;");
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        if(base+tid/7>=m)continue;
        auto a=X+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        h2 u=a[0],b=a[14],c=a[56*m],d=a[56*m+14],h=__hsub2(c,u);
        auto v=cache417+j*H+tid;
        v[0]=u;v[D]=b;v[2*D]=__hsub2(b,h);v[3*D]=d;v[4*D]=c;v[5*D]=h;v[6*D]=__hsub2(d,h);
    }
    if constexpr(LDW)asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    auto w=(LDW?cw:W)+outer*686;
    auto a=cache417+outer*D+row*7;
    if(base+row<m){
    using R=typename std::conditional<F,float2,h2>::type;
    R out[4][7];
    #pragma unroll
    for(int i=0;i<2;i++)for(int j=0;j<7;j++){
        auto e=reinterpret_cast<const float2*>(B)[outer*14+i*7+j];
        if constexpr(F)out[i*2][j]=e;else out[i*2][j]=__float22half2_rn(e);
    }
    auto dot=[&](int z,int k,h2 x,int p){
        #pragma unroll
        for(int l=0;l<2;l++){
            auto d=l?x.y:x.x;
            #pragma unroll
            for(int n=0;n<7;n++){
                auto v=w[((z*7+k)*2+l)*7+n];
                if constexpr(F){
                    auto vv=__half22float2(v);
                    out[p][n].x=__fmaf_rn(__half2float(d),vv.x,out[p][n].x);
                    out[p][n].y=__fmaf_rn(__half2float(d),vv.y,out[p][n].y);
                }else out[p][n]=__hfma2(__half2half2(d),v,out[p][n]);
            }
        }
    };
    h2 t[7],s[7];
    #pragma unroll
    for(int k=0;k<7;k++){
        h2 u=a[k],c=a[2*H+k];
        t[k]=__hsub2(c,u);
        dot(0,k,u,0);dot(4,k,c,2);
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        if constexpr(F)out[1][j]=make_float2(out[0][j].x+out[2][j].x,out[0][j].y+out[2][j].y);
        else out[1][j]=__hadd2(out[0][j],out[2][j]);
    }
    #pragma unroll
    for(int k=0;k<7;k++){
        auto u=a[H+k],v=a[3*H+k],q=t[k];
        dot(1,k,u,0);dot(3,k,v,2);dot(5,k,q,1);
        t[k]=__hsub2(u,q);s[k]=__hsub2(v,q);
    }
    #pragma unroll
    for(int j=0;j<7;j++)out[3][j]=out[1][j];
    #pragma unroll
    for(int k=0;k<7;k++){dot(2,k,t[k],1);dot(6,k,s[k],3);}

    #pragma unroll
    for(int i=0;i<4;i++)for(int j=0;j<7;j++){
        if constexpr(F)a[i*H+j]=__float22half2_rn(out[i][j]);
        else a[i*H+j]=out[i][j];
    }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++){
        if(base+tid/7>=m)continue;
        auto dst=Y+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        auto v=cache417+j*H+tid;
        h2 z=__hadd2(__hadd2(v[0],v[4*D]),v[5*D]);
        dst[0]=__hadd2(v[0],v[D]);dst[14]=__hadd2(v[2*D],z);
        dst[56*m]=__hadd2(v[3*D],v[4*D]);dst[56*m+14]=__hadd2(z,v[6*D]);
    }
}
template<int T,int L,int F>
int low466(h2*x,h2*w,float*b,h2*y,int m,int start,int size,cudaStream_t st){
    constexpr int sz=4*(T*196+L*4802);
    
    static int rc=cudaFuncSetAttribute(lowkernel466<T,L,F>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    lowkernel466<T,L,F><<<dim3((m+T-1)/T,size),T*7,sz,st>>>(x,w,b,y,m,start);
    return cudaGetLastError();
}

extern "C" int prod466(h2*x,h2*w,float*b,h2*y,int m,int top,cudaStream_t st){
    if(top<0||top>2601||m<1)return -1;
    if(top>0){
        int rc=m%32?high466<16,0,1,4>(x,w,b,y,m,0,top,st):high466<32,0,1,3>(x,w,b,y,m,0,top,st);
        if(rc)return rc;
    }
    if(top==2601)return 0;
    return m%32?low466<16,1,0>(x,w,b,y,m,top,2601-top,st):low466<32,1,0>(x,w,b,y,m,top,2601-top,st);
}
""",
    'libgf481.so': r"""#include <cuda_fp16.h>
#include <cuda_runtime.h>
using h=__half;
using h2=__half2;
__device__ __forceinline__ unsigned read2(const h* p){
    return *reinterpret_cast<const unsigned*>(p);
}
__device__ __forceinline__ void mma(float *f,unsigned x0,unsigned x1,unsigned y){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};" :
    "+f"(f[0]),"+f"(f[1]),"+f"(f[2]),"+f"(f[3]) : "r"(x0),"r"(x1),"r"(y));
}

__device__ __forceinline__ void mma16(float* z,unsigned a,unsigned b,unsigned c,unsigned d,unsigned w0,unsigned w1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(a),"r"(b),"r"(c),"r"(d),"r"(w0),"r"(w1));
}
template<int T,int K,int N,int U> __device__ __forceinline__ void prod(const h *a,const h *w,int k,float (&f)[T][4]){
    #pragma unroll U
    for(int u=0;u<K/16;u++){
        auto ap=a+16*u;
        unsigned x=read2(ap),y=read2(ap+8*K),x1=read2(ap+8),y1=read2(ap+8*K+8);
        #pragma unroll
        for(int i=0;i<T;i++){
            auto wp=w+u*16*N+64*i;
            mma16(f[i],x,y,x1,y1,read2(wp),read2(wp+8*N));
        }
    }
    if constexpr(K%16==8){
        auto ap=a+K-8;
        unsigned x=read2(ap),y=read2(ap+8*K);
        #pragma unroll
        for(int i=0;i<T;i++)mma(f[i],x,y,read2(w+(K-8)*N+64*i));
    }
}
template<int T,int K,int N,int U> __global__ void leaf481(const h* x,const h*w,const float*b,h*y,int M,int R){
    int warp=blockIdx.x*4+threadIdx.x/32;
    int lane=threadIdx.x%32;
    int row=warp*16+lane/4;
    if(row>=M)return;
    int g=blockIdx.z;
    int col=blockIdx.y*T*8;
    const h* a=x+(g*7*M+row)*K+(lane%4)*2;
    const h* weights=w+g*7*N*K+(col+lane/4)*8+(lane%4)*2;
    float p[T][4],q[T][4],m[T][4],z[T][4];
    #pragma unroll
    for(int i=0;i<T;i++){
        int j=(g*2)*N+col+8*i+(lane%4)*2;
        p[i][0]=p[i][2]=b[j];p[i][1]=p[i][3]=b[j+1];
        q[i][0]=q[i][2]=b[j+N];q[i][1]=q[i][3]=b[j+N+1];
    }
    prod<T,K,N,U>(a,weights,K,p);
    prod<T,K,N,U>(a+4*M*K,weights+4*N*K,K,q);
    #pragma unroll
    for(int i=0;i<T;i++){
        #pragma unroll
        for(int j=0;j<4;j++)m[i][j]=p[i][j]+q[i][j];
    }
    prod<T,K,N,U>(a+M*K,weights+N*K,K,p);
    prod<T,K,N,U>(a+3*M*K,weights+3*N*K,K,q);
    prod<T,K,N,U>(a+5*M*K,weights+5*N*K,K,m);
    #pragma unroll
    for(int i=0;i<T;i++){
        #pragma unroll
        for(int j=0;j<4;j++)z[i][j]=m[i][j];
    }
    prod<T,K,N,U>(a+2*M*K,weights+2*N*K,K,m);
    prod<T,K,N,U>(a+6*M*K,weights+6*N*K,K,z);
    #pragma unroll
    for(int l=0;l<2;l++){
        int r=row+8*l;
        h* o=y+g*4*M*N+(r+r/R*R)*2*N+col+2*(lane%4);
        #pragma unroll
        for(int i=0;i<T;i++){
            *(h2*)(o+i*8)=__floats2half2_rn(p[i][2*l],p[i][2*l+1]);
            *(h2*)(o+i*8+N)=__floats2half2_rn(m[i][2*l],m[i][2*l+1]);
            *(h2*)(o+i*8+R*2*N)=__floats2half2_rn(q[i][2*l],q[i][2*l+1]);
            *(h2*)(o+i*8+R*2*N+N)=__floats2half2_rn(z[i][2*l],z[i][2*l+1]);
        }
    }
}
extern "C" int run481(const h*x,const h*w,const float*b,h*y,int M,int R,int G,int t,cudaStream_t s){
if(M%16)return -1;
if(t==0){leaf481<4,56,224,1><<<dim3((M+63)/64,7,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
if(t==1){leaf481<4,56,224,2><<<dim3((M+63)/64,7,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
if(t==2){leaf481<4,56,224,4><<<dim3((M+63)/64,7,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
if(t==3){leaf481<7,56,224,1><<<dim3((M+63)/64,4,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
if(t==4){leaf481<7,56,224,2><<<dim3((M+63)/64,4,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
if(t==5){leaf481<7,56,224,4><<<dim3((M+63)/64,4,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
if(t==6){leaf481<7,224,56,1><<<dim3((M+63)/64,1,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
if(t==7){leaf481<7,224,56,2><<<dim3((M+63)/64,1,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
if(t==8){leaf481<7,224,56,4><<<dim3((M+63)/64,1,G),128,0,s>>>(x,w,b,y,M,R);return cudaGetLastError();}
return -2;}
""",
    'libgf495.so': r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
template<int Type>
__device__ __forceinline__ float basis(float x, int row, int col){
    constexpr int A=Type==0?2:1,B=Type==0?1:2;
    float y=__shfl_xor_sync(0xffffffff,x,A*8);
    if((row&A)&&!(col&A))x=Type==0?x+y:y-x;
    y=__shfl_xor_sync(0xffffffff,x,B*8);
    if((row&B)&&!(col&B))x=Type==0?x+y:y-x;
    return x;
}


template<int G>
__global__ void mid495(const __half * __restrict__ x,__half* __restrict__ y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%4*8+tid%8,row=tid/128%4,r=tid/512;
    if(r>=m)return;
    int pos=(row*m+r)*128+32*col+q;
    float val[40];
{
float t1=x[pos+0*m*512];
float t2=x[pos+1*m*512];
float t3=x[pos+2*m*512];
float t4=x[pos+3*m*512];
float t5=x[pos+4*m*512];
float t6=x[pos+5*m*512];
float t7=x[pos+6*m*512];
float t8=x[pos+7*m*512];
float t9=x[pos+8*m*512];
float t10=x[pos+9*m*512];
float t11=x[pos+10*m*512];
float t12=x[pos+11*m*512];
float t13=x[pos+12*m*512];
float t14=x[pos+13*m*512];
float t15=x[pos+14*m*512];
float t16=x[pos+15*m*512];
float t17=x[pos+16*m*512];
float t18=x[pos+17*m*512];
float t19=x[pos+18*m*512];
float t20=x[pos+19*m*512];
float t21=x[pos+20*m*512];
float t22=x[pos+21*m*512];
float t23=x[pos+22*m*512];
float t24=x[pos+23*m*512];
float t25=x[pos+24*m*512];
float t26=x[pos+25*m*512];
float t27=x[pos+26*m*512];
float t28=x[pos+27*m*512];
float t29=x[pos+28*m*512];
float t30=x[pos+29*m*512];
float t31=x[pos+30*m*512];
float t32=x[pos+31*m*512];
float t33=x[pos+32*m*512];
float t34=x[pos+33*m*512];
float t35=x[pos+34*m*512];
float t36=x[pos+35*m*512];
float t37=x[pos+36*m*512];
float t38=x[pos+37*m*512];
float t39=x[pos+38*m*512];
float t40=x[pos+39*m*512];
float t41=x[pos+40*m*512];
float t42=x[pos+41*m*512];
float t43=x[pos+42*m*512];
float t44=x[pos+43*m*512];
float t45=x[pos+44*m*512];
float t46=x[pos+45*m*512];
float t47=x[pos+46*m*512];
float t48=x[pos+47*m*512];
float t49=x[pos+48*m*512];
float t50=x[pos+49*m*512];
float t51=x[pos+50*m*512];
float t52=x[pos+51*m*512];
float t53=x[pos+52*m*512];
float t54=x[pos+53*m*512];
float t55=x[pos+54*m*512];
float t56=x[pos+55*m*512];
float t57=x[pos+56*m*512];
float t58=x[pos+57*m*512];
float t59=x[pos+58*m*512];
float t60=x[pos+59*m*512];
float t61=x[pos+60*m*512];
float t62=x[pos+61*m*512];
float t63=x[pos+62*m*512];
float t64=x[pos+63*m*512];
float t65=x[pos+64*m*512];
float t66=x[pos+65*m*512];
float t67=x[pos+66*m*512];
float t68=x[pos+67*m*512];
float t69=x[pos+68*m*512];
float t70=x[pos+69*m*512];
float t71=x[pos+70*m*512];
float t72=x[pos+71*m*512];
float t73=x[pos+72*m*512];
float t74=x[pos+73*m*512];
float t75=x[pos+74*m*512];
float t76=x[pos+75*m*512];
float t77=x[pos+76*m*512];
float t78=x[pos+77*m*512];
float t79=x[pos+78*m*512];
float t80=x[pos+79*m*512];
float t81=x[pos+80*m*512];
float t82=x[pos+81*m*512];
float t83=x[pos+82*m*512];
float t84=x[pos+83*m*512];
float t85=x[pos+84*m*512];
float t86=x[pos+85*m*512];
float t87=x[pos+86*m*512];
float t88=x[pos+87*m*512];
float t89=x[pos+88*m*512];
float t90=x[pos+89*m*512];
float t91=x[pos+90*m*512];
float t92=x[pos+91*m*512];
float t93=x[pos+92*m*512];
float t94=x[pos+93*m*512];
float t95=x[pos+94*m*512];
float t96=x[pos+95*m*512];
float t97=x[pos+96*m*512];
float t98=x[pos+97*m*512];
float t99=x[pos+98*m*512];
float t100=x[pos+99*m*512];
float t101=x[pos+100*m*512];
float t102=x[pos+101*m*512];
float t103=x[pos+102*m*512];
float t104=x[pos+103*m*512];
float t105=x[pos+104*m*512];
float t106=x[pos+105*m*512];
float t107=x[pos+106*m*512];
float t108=x[pos+107*m*512];
float t109=x[pos+108*m*512];
float t110=x[pos+109*m*512];
float t111=x[pos+110*m*512];
float t112=x[pos+111*m*512];
float t113=x[pos+112*m*512];
float t114=x[pos+113*m*512];
float t115=x[pos+114*m*512];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
val[0]=t218;
val[1]=t221;
val[2]=t223;
val[3]=t224;
val[4]=t229;
val[5]=-t215;
val[6]=t233;
val[7]=t239;
val[8]=t244;
val[9]=t250;
val[10]=t254;
val[11]=t203;
val[12]=t255;
val[13]=t256;
val[14]=t258;
val[15]=t259;
val[16]=t263;
val[17]=t267;
val[18]=t209;
val[19]=t271;
val[20]=t273;
val[21]=t217;
val[22]=t274;
val[23]=t276;
val[24]=t278;
val[25]=t212;
val[26]=t279;
val[27]=t280;
val[28]=t207;
val[29]=t284;
val[30]=t288;
val[31]=t293;
val[32]=t295;
val[33]=t296;
val[34]=t210;
val[35]=t298;
val[36]=t302;
val[37]=t307;
val[38]=t312;
val[39]=t316;
}
    #pragma unroll
    for(int i=0;i<40;i++){
        float v=basis<1>(val[i],row,col);
        v=(v*0.5f)*(1.0f+erff(v*0.7071067811865476f));
        val[i]=basis<0>(v,row,col);
    }
{
float t1=val[0];
float t2=val[1];
float t3=val[2];
float t4=val[3];
float t5=val[4];
float t6=val[5];
float t7=val[6];
float t8=val[7];
float t9=val[8];
float t10=val[9];
float t11=val[10];
float t12=val[11];
float t13=val[12];
float t14=val[13];
float t15=val[14];
float t16=val[15];
float t17=val[16];
float t18=val[17];
float t19=val[18];
float t20=val[19];
float t21=val[20];
float t22=val[21];
float t23=val[22];
float t24=val[23];
float t25=val[24];
float t26=val[25];
float t27=val[26];
float t28=val[27];
float t29=val[28];
float t30=val[29];
float t31=val[30];
float t32=val[31];
float t33=val[32];
float t34=val[33];
float t35=val[34];
float t36=val[35];
float t37=val[36];
float t38=val[37];
float t39=val[38];
float t40=val[39];
float t41=t19+t13;
float t42=t37+t13;
float t43=-t9+t3;
float t44=t14+t41;
float t45=t4+t43;
float t46=-t22+t10;
float t47=-t35+t31;
float t48=t1+t5;
float t49=t7+t3;
float t50=t15+-t19;
float t51=t35+t32;
float t52=-t30+t26;
float t53=-t17+t13;
float t54=-t16+t49;
float t55=t2+-t42;
float t56=t13+-t47;
float t57=-t39+t13;
float t58=t2+-t53;
float t59=-t5+t3;
float t60=-t21+t46;
float t61=t2+t48;
float t62=t11+t3;
float t63=t36+-t40;
float t64=t14+t2;
float t65=t28+t24;
float t66=t8+t4;
float t67=t25+t21;
float t68=t21+-t52;
float t69=-t18+t64;
float t70=t33+t51;
float t71=t12+-t65;
float t72=t14+t57;
float t73=t16+t62;
float t74=t16+t50;
float t75=-t29+t67;
float t76=t23+t68;
float t77=-t38+t34;
float t78=t77+t26;
float t79=t35+t63;
float t80=t16+t66;
float t81=-t23+t60;
float t82=-t24+t81;
float t83=-t35+t71;
float t84=t4+t59;
float t85=t3+-t75;
float t86=-t37+t33;
float t87=t86+t67;
float t88=t44+t74;
float t89=t61+t84;
float t90=t32+t68;
float t91=t21+-t78;
float t92=-t58+t89;
float t93=t33+t79;
float t94=t10+-t82;
float t95=t54+t88;
float t96=t34+t93;
float t97=t6+-t94;
float t98=t69+-t94;
float t99=-t20+t74;
float t100=t99+t92;
float t101=t40+t96;
float t102=t20+t101;
float t103=-t31+t75;
float t104=t103+-t90;
float t105=-t34+t102;
float t106=t49+t66;
float t107=t106+-t84;
float t108=t107+t97;
float t109=t24+t97;
float t110=t80+t101;
float t111=t27+t104;
float t112=-t43+t62;
float t113=t112+t71;
float t114=t113+t81;
float t115=-t25+t104;
float t116=-t28+t108;
float t117=-t27+t114;
float t118=t23+t85;
float t119=t118+t90;
float t120=t119+t111;
float t121=-t39+t79;
float t122=t121+t87;
float t123=t122+-t91;
float t124=t44+t58;
float t125=t124+t102;
float t126=-t25+t123;
float t127=-t69+t125;
float t128=-t26+t127;
float t129=t27+t123;
float t130=-t23+-t109;
float t131=-t16+t12;
float t132=t131+t4;
float t133=t24+t98;
float t134=-t23+-t91;
float t135=t27+-t116;
float t136=-t94+-t100;
float t137=t136+-t108;
float t138=t137+-t125;
float t139=-t24+-t76;
float t140=-t33+t105;
float t141=t28+t114;
float t142=-t14+t95;
float t143=-t45+t89;
float t144=-t34+t110;
float t145=-t72+t88;
float t146=t34+t70;
float t147=-t4+t92;
float t148=t14+t56;
float t149=t26+-t126;
float t150=t26+-t115;
float t151=-t8+t65;
float t152=t33+-t29;
float t153=t152+-t13;
float t154=t98+t100;
float t155=t34+-t26;
float t156=t155+t18;
float t157=-t47+t62;
float t158=t157+-t120;
float t159=-t25+t128;
float t160=-t73+t88;
float t161=t33+-t83;
float t162=-t55+t89;
float t163=-t38+-t64;
float t164=-t4+-t85;
float t165=-t25+t117;
float t166=t28+t111;
y[pos+0*m*512]=t129;
y[pos+1*m*512]=t68;
y[pos+2*m*512]=t130;
y[pos+3*m*512]=t41;
y[pos+4*m*512]=-t101;
y[pos+5*m*512]=t102;
y[pos+6*m*512]=t132;
y[pos+7*m*512]=-t69;
y[pos+8*m*512]=t104;
y[pos+9*m*512]=-t5;
y[pos+10*m*512]=t105;
y[pos+11*m*512]=t133;
y[pos+12*m*512]=-t42;
y[pos+13*m*512]=t13;
y[pos+14*m*512]=t116;
y[pos+15*m*512]=t134;
y[pos+16*m*512]=-t108;
y[pos+17*m*512]=-t43;
y[pos+18*m*512]=t70;
y[pos+19*m*512]=t44;
y[pos+20*m*512]=-t109;
y[pos+21*m*512]=-t45;
y[pos+22*m*512]=t71;
y[pos+23*m*512]=-t46;
y[pos+24*m*512]=t135;
y[pos+25*m*512]=t138;
y[pos+26*m*512]=t47;
y[pos+27*m*512]=t139;
y[pos+28*m*512]=t140;
y[pos+29*m*512]=t141;
y[pos+30*m*512]=t72;
y[pos+31*m*512]=t73;
y[pos+32*m*512]=t91;
y[pos+33*m*512]=-t128;
y[pos+34*m*512]=t142;
y[pos+35*m*512]=t92;
y[pos+36*m*512]=t19;
y[pos+37*m*512]=t143;
y[pos+38*m*512]=-t48;
y[pos+39*m*512]=t144;
y[pos+40*m*512]=-t126;
y[pos+41*m*512]=-t49;
y[pos+42*m*512]=t74;
y[pos+43*m*512]=t145;
y[pos+44*m*512]=t146;
y[pos+45*m*512]=-t32;
y[pos+46*m*512]=t16;
y[pos+47*m*512]=-t50;
y[pos+48*m*512]=t147;
y[pos+49*m*512]=-t110;
y[pos+50*m*512]=-t75;
y[pos+51*m*512]=t148;
y[pos+52*m*512]=t149;
y[pos+53*m*512]=t150;
y[pos+54*m*512]=t76;
y[pos+55*m*512]=t151;
y[pos+56*m*512]=t93;
y[pos+57*m*512]=t153;
y[pos+58*m*512]=t154;
y[pos+59*m*512]=-t51;
y[pos+60*m*512]=t156;
y[pos+61*m*512]=t158;
y[pos+62*m*512]=t6;
y[pos+63*m*512]=-t117;
y[pos+64*m*512]=-t10;
y[pos+65*m*512]=t111;
y[pos+66*m*512]=-t94;
y[pos+67*m*512]=t78;
y[pos+68*m*512]=t159;
y[pos+69*m*512]=-t95;
y[pos+70*m*512]=-t3;
y[pos+71*m*512]=t96;
y[pos+72*m*512]=-t114;
y[pos+73*m*512]=t160;
y[pos+74*m*512]=t52;
y[pos+75*m*512]=-t53;
y[pos+76*m*512]=-t79;
y[pos+77*m*512]=-t80;
y[pos+78*m*512]=-t97;
y[pos+79*m*512]=t81;
y[pos+80*m*512]=t28;
y[pos+81*m*512]=-t120;
y[pos+82*m*512]=t98;
y[pos+83*m*512]=t82;
y[pos+84*m*512]=t123;
y[pos+85*m*512]=-t20;
y[pos+86*m*512]=-t54;
y[pos+87*m*512]=t55;
y[pos+88*m*512]=t21;
y[pos+89*m*512]=t40;
y[pos+90*m*512]=t56;
y[pos+91*m*512]=t57;
y[pos+92*m*512]=t161;
y[pos+93*m*512]=t83;
y[pos+94*m*512]=t58;
y[pos+95*m*512]=t9;
y[pos+96*m*512]=t39;
y[pos+97*m*512]=t162;
y[pos+98*m*512]=t26;
y[pos+99*m*512]=t84;
y[pos+100*m*512]=t163;
y[pos+101*m*512]=t59;
y[pos+102*m*512]=t2;
y[pos+103*m*512]=-t115;
y[pos+104*m*512]=t60;
y[pos+105*m*512]=t85;
y[pos+106*m*512]=t164;
y[pos+107*m*512]=t165;
y[pos+108*m*512]=t35;
y[pos+109*m*512]=-t61;
y[pos+110*m*512]=t62;
y[pos+111*m*512]=t166;
y[pos+112*m*512]=-t127;
y[pos+113*m*512]=t63;
y[pos+114*m*512]=t87;
}
}
extern "C" int mid495run(void *x, void*y,int m,int i,cudaStream_t st){
    if(i==0)mid495<0><<<m*8,64,0,st>>>((__half*)x,(__half*)y,m);
    if(i==1)mid495<1><<<m*4,128,0,st>>>((__half*)x,(__half*)y,m);
    if(i==2)mid495<2><<<m*2,256,0,st>>>((__half*)x,(__half*)y,m);
    return cudaGetLastError();
}
""",
    'libgf504.so': r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
template<int Type>
__device__ __forceinline__ float basis(float x, int row, int col){
    constexpr int A=Type==0?2:1,B=Type==0?1:2;
    float y=__shfl_xor_sync(0xffffffff,x,A*8);
    if((row&A)&&!(col&A))x=Type==0?x+y:y-x;
    y=__shfl_xor_sync(0xffffffff,x,B*8);
    if((row&B)&&!(col&B))x=Type==0?x+y:y-x;
    return x;
}

__global__ void map0(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*32+row)*512+16*col+q;
    int pos=(row*m+r)*64+16*col+q;
    float f[64];

    #pragma unroll
    for(int i=0;i<64;i++)f[i]=basis<0>(q<16?X[blockIdx.y*m*16384+base+(i/8)*4*512+(i%8)*64]:0.f,row,col);
    if(q<16)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=f[24];
float t26=f[25];
float t27=f[26];
float t28=f[27];
float t29=f[28];
float t30=f[29];
float t31=f[30];
float t32=f[31];
float t33=f[32];
float t34=f[33];
float t35=f[34];
float t36=f[35];
float t37=f[36];
float t38=f[37];
float t39=f[38];
float t40=f[39];
float t41=f[40];
float t42=f[41];
float t43=f[42];
float t44=f[43];
float t45=f[44];
float t46=f[45];
float t47=f[46];
float t48=f[47];
float t49=f[48];
float t50=f[49];
float t51=f[50];
float t52=f[51];
float t53=f[52];
float t54=f[53];
float t55=f[54];
float t56=f[55];
float t57=f[56];
float t58=f[57];
float t59=f[58];
float t60=f[59];
float t61=f[60];
float t62=f[61];
float t63=f[62];
float t64=f[63];
float t65=t10+t27;
float t66=t3+-t18;
float t67=t48+t62;
float t68=t39+t55;
float t69=t53+-t54;
float t70=t38+t54;
float t71=t3+t51;
float t72=t30+-t62;
float t73=t6+t54;
float t74=t11+t27;
float t75=t3+-t19;
float t76=t9+t17;
float t77=t26+-t27;
float t78=t62+-t64;
float t79=t54+-t56;
float t80=t59+-t60;
float t81=t15+t31;
float t82=t15+-t16;
float t83=t10+t18;
float t84=t23+-t24;
float t85=t18+t84;
float t86=-t48+t82;
float t87=t33+t49;
float t88=t42+-t48;
float t89=t55+t69;
float t90=-t32+t86;
float t91=t2+-t18;
float t92=t37+t53;
float t93=t10+t42;
float t94=t58+t93;
float t95=t46+t62;
float t96=t12+t28;
float t97=t61+-t62;
float t98=t7+-t23;
float t99=t14+t95;
float t100=t22+t70;
float t101=-t54+t66;
float t102=t17+-t20;
float t103=t24+t40;
float t104=-t50+t66;
float t105=t56+t103;
float t106=-t40+t101;
float t107=t69+t97;
float t108=t57+-t97;
float t109=t70+t95;
float t110=t31+t90;
float t111=t47+-t97;
float t112=t4+t102;
float t113=t72+t90;
float t114=t26+t93;
float t115=-t34+t91;
float t116=t47+t110;
float t117=-t64+t86;
float t118=t23+-t105;
float t119=t27+-t80;
float t120=-t81+t98;
float t121=t1+-t112;
float t122=-t98+t121;
float t123=t10+t85;
float t124=t82+t123;
float t125=t68+t111;
float t126=t8+-t103;
float t127=-t62+t110;
float t128=t9+-t96;
float t129=t51+t104;
float t130=t63+t97;
float t131=-t105+t117;
float t132=t9+-t119;
float t133=t95+-t111;
float t134=t71+-t119;
float t135=t29+t127;
float t136=t15+-t131;
float t137=-t67+t106;
float t138=t66+-t137;
float t139=-t65+t137;
float t140=t94+t119;
float t141=t125+t130;
float t142=-t57+t107;
float t143=t49+-t142;
float t144=t98+-t126;
float t145=t117+t130;
float t146=t60+t134;
float t147=t89+t118;
float t148=-t60+t140;
float t149=-t89+t125;
float t150=-t34+t129;
float t151=t15+-t113;
float t152=t112+t128;
float t153=t73+-t126;
float t154=t128+t151;
float t155=t77+t127;
float t156=t54+t144;
float t157=-t52+t134;
float t158=-t49+t129;
float t159=t81+t122;
float t160=t25+t128;
float t161=t159+-t160;
float t162=t45+t135;
float t163=t91+t144;
float t164=t13+t135;
float t165=-t12+t132;
float t166=t57+t148;
float t167=t61+t162;
float t168=-t76+t152;
float t169=t115+-t144;
float t170=t13+t167;
float t171=t5+t156;
float t172=t135+t165;
float t173=t140+-t141;
float t174=-t52+t150;
float t175=t68+t173;
float t176=t114+-t166;
float t177=-t158+t163;
float t178=-t145+t146;
float t179=-t147+t178;
float t180=t71+-t178;
float t181=t99+-t151;
float t182=-t100+t153;
float t183=t41+t166;
float t184=-t87+t150;
float t185=-t133+t167;
float t186=t149+t150;
float t187=-t148+t186;
float t188=-t111+t186;
float t189=t25+t176;
float t190=t112+t154;
float t191=t153+t190;
float t192=t77+t156;
float t193=-t127+t156;
float t194=-t101+t163;
float t195=t39+t169;
float t196=t95+t164;
float t197=t118+t157;
float t198=t117+t197;
float t199=t119+t197;
float t200=-t88+t166;
float t201=-t21+t171;
float t202=-t138+t201;
float t203=-t43+t183;
float t204=-t74+t203;
float t205=t71+-t171;
float t206=t35+t184;
float t207=-t124+t198;
float t208=-t44+t183;
float t209=t36+t184;
float t210=-t208+t209;
float t211=-t135+t171;
float t212=t136+t172;
float t213=-t105+t212;
float t214=-t173+t174;
float t215=-t65+t203;
float t216=t66+-t206;
float t217=t95+t215;
float t218=-t176+t177;
float t219=-t144+t218;
float t220=-t110+t218;
float t221=t96+t204;
float t222=-t164+t202;
float t223=t67+t202;
float t224=t22+t201;
float t225=-t4+t209;
float t226=-t192+t194;
float t227=t116+t195;
float t228=t115+-t227;
float t229=-t114+t227;
float t230=t196+t204;
float t231=t75+-t206;
float t232=-t170+t208;
float t233=-t87+t231;
float t234=t158+-t200;
float t235=-t40+t234;
float t236=t48+t234;
float t237=-t139+t207;
float t238=-t4+t210;
float t239=-t52+t205;
float t240=-t196+t224;
float t241=t170+t210;
float t242=t1+t219;
float t243=t153+t225;
float t244=t171+t209;
float t245=t210+t211;
float t246=t102+t239;
float t247=t70+t217;
float t248=t216+t247;
float t249=-t25+t242;
float t250=t74+t222;
float t251=t75+-t250;
float t252=-t223+t250;
float t253=-t9+t224;
float t254=t99+t240;
float t255=t17+t224;
float t256=t113+t225;
float t257=t28+t238;
float t258=-t23+t243;
float t259=t196+-t231;
float t260=-t100+t240;
float t261=t204+t231;
float t262=t259+t260;
float t263=t232+t233;
float t264=-t78+t237;
float t265=-t79+t264;
float t266=-t80+t264;
float t267=-t188+t244;
float t268=-t201+t241;
float t269=-t41+t261;
float t270=-t262+t267;
float t271=-t57+t269;
float t272=t212+t246;
float t273=t168+-t261;
float t274=-t73+t249;
float t275=t72+t274;
float t276=t189+t274;
float t277=-t253+t254;
float t278=t256+-t257;
float t279=-t256+t258;
float t280=t92+t268;
float t281=-t87+t271;
float t282=t263+t280;
float t283=t182+t273;
float t284=-t181+t283;
float t285=t221+t283;
float t286=-t270+t282;
float t287=t263+-t281;
float t288=t185+t286;
float t289=t184+-t288;
float t290=-t183+t288;
Y[pos+(blockIdx.y*180+0)*m*256]=t244;
Y[pos+(blockIdx.y*180+1)*m*256]=t244;
Y[pos+(blockIdx.y*180+2)*m*256]=t245;
Y[pos+(blockIdx.y*180+3)*m*256]=t245;
Y[pos+(blockIdx.y*180+4)*m*256]=t209;
Y[pos+(blockIdx.y*180+5)*m*256]=-t209;
Y[pos+(blockIdx.y*180+6)*m*256]=t210;
Y[pos+(blockIdx.y*180+7)*m*256]=-t210;
Y[pos+(blockIdx.y*180+8)*m*256]=t211;
Y[pos+(blockIdx.y*180+9)*m*256]=t171;
Y[pos+(blockIdx.y*180+10)*m*256]=-t211;
Y[pos+(blockIdx.y*180+11)*m*256]=-t171;
Y[pos+(blockIdx.y*180+12)*m*256]=t212;
Y[pos+(blockIdx.y*180+13)*m*256]=-t172;
Y[pos+(blockIdx.y*180+14)*m*256]=t272;
Y[pos+(blockIdx.y*180+15)*m*256]=t136;
Y[pos+(blockIdx.y*180+16)*m*256]=t246;
Y[pos+(blockIdx.y*180+17)*m*256]=t213;
Y[pos+(blockIdx.y*180+18)*m*256]=t105;
Y[pos+(blockIdx.y*180+19)*m*256]=-t137;
Y[pos+(blockIdx.y*180+20)*m*256]=t65;
Y[pos+(blockIdx.y*180+21)*m*256]=t138;
Y[pos+(blockIdx.y*180+22)*m*256]=-t139;
Y[pos+(blockIdx.y*180+23)*m*256]=t66;
Y[pos+(blockIdx.y*180+24)*m*256]=t67;
Y[pos+(blockIdx.y*180+25)*m*256]=-t106;
Y[pos+(blockIdx.y*180+26)*m*256]=-t173;
Y[pos+(blockIdx.y*180+27)*m*256]=t140;
Y[pos+(blockIdx.y*180+28)*m*256]=t214;
Y[pos+(blockIdx.y*180+29)*m*256]=t141;
Y[pos+(blockIdx.y*180+30)*m*256]=t174;
Y[pos+(blockIdx.y*180+31)*m*256]=-t175;
Y[pos+(blockIdx.y*180+32)*m*256]=t68;
Y[pos+(blockIdx.y*180+33)*m*256]=-t142;
Y[pos+(blockIdx.y*180+34)*m*256]=-t57;
Y[pos+(blockIdx.y*180+35)*m*256]=t143;
Y[pos+(blockIdx.y*180+36)*m*256]=-t107;
Y[pos+(blockIdx.y*180+37)*m*256]=t49;
Y[pos+(blockIdx.y*180+38)*m*256]=t108;
Y[pos+(blockIdx.y*180+39)*m*256]=-t69;
Y[pos+(blockIdx.y*180+40)*m*256]=t247;
Y[pos+(blockIdx.y*180+41)*m*256]=-t215;
Y[pos+(blockIdx.y*180+42)*m*256]=t248;
Y[pos+(blockIdx.y*180+43)*m*256]=t109;
Y[pos+(blockIdx.y*180+44)*m*256]=t216;
Y[pos+(blockIdx.y*180+45)*m*256]=t217;
Y[pos+(blockIdx.y*180+46)*m*256]=t70;
Y[pos+(blockIdx.y*180+47)*m*256]=-t218;
Y[pos+(blockIdx.y*180+48)*m*256]=t110;
Y[pos+(blockIdx.y*180+49)*m*256]=-t219;
Y[pos+(blockIdx.y*180+50)*m*256]=-t220;
Y[pos+(blockIdx.y*180+51)*m*256]=t144;
Y[pos+(blockIdx.y*180+52)*m*256]=t176;
Y[pos+(blockIdx.y*180+53)*m*256]=-t177;
Y[pos+(blockIdx.y*180+54)*m*256]=t178;
Y[pos+(blockIdx.y*180+55)*m*256]=t145;
Y[pos+(blockIdx.y*180+56)*m*256]=t179;
Y[pos+(blockIdx.y*180+57)*m*256]=t146;
Y[pos+(blockIdx.y*180+58)*m*256]=-t147;
Y[pos+(blockIdx.y*180+59)*m*256]=-t180;
Y[pos+(blockIdx.y*180+60)*m*256]=t71;
Y[pos+(blockIdx.y*180+61)*m*256]=t283;
Y[pos+(blockIdx.y*180+62)*m*256]=-t181;
Y[pos+(blockIdx.y*180+63)*m*256]=t273;
Y[pos+(blockIdx.y*180+64)*m*256]=t284;
Y[pos+(blockIdx.y*180+65)*m*256]=-t182;
Y[pos+(blockIdx.y*180+66)*m*256]=-t221;
Y[pos+(blockIdx.y*180+67)*m*256]=t285;
Y[pos+(blockIdx.y*180+68)*m*256]=-t288;
Y[pos+(blockIdx.y*180+69)*m*256]=t183;
Y[pos+(blockIdx.y*180+70)*m*256]=t289;
Y[pos+(blockIdx.y*180+71)*m*256]=-t290;
Y[pos+(blockIdx.y*180+72)*m*256]=t184;
Y[pos+(blockIdx.y*180+73)*m*256]=-t185;
Y[pos+(blockIdx.y*180+74)*m*256]=-t286;
Y[pos+(blockIdx.y*180+75)*m*256]=t186;
Y[pos+(blockIdx.y*180+76)*m*256]=-t148;
Y[pos+(blockIdx.y*180+77)*m*256]=t149;
Y[pos+(blockIdx.y*180+78)*m*256]=t187;
Y[pos+(blockIdx.y*180+79)*m*256]=-t150;
Y[pos+(blockIdx.y*180+80)*m*256]=t111;
Y[pos+(blockIdx.y*180+81)*m*256]=t188;
Y[pos+(blockIdx.y*180+82)*m*256]=-t274;
Y[pos+(blockIdx.y*180+83)*m*256]=-t72;
Y[pos+(blockIdx.y*180+84)*m*256]=-t249;
Y[pos+(blockIdx.y*180+85)*m*256]=-t275;
Y[pos+(blockIdx.y*180+86)*m*256]=-t73;
Y[pos+(blockIdx.y*180+87)*m*256]=t189;
Y[pos+(blockIdx.y*180+88)*m*256]=-t276;
Y[pos+(blockIdx.y*180+89)*m*256]=-t190;
Y[pos+(blockIdx.y*180+90)*m*256]=t151;
Y[pos+(blockIdx.y*180+91)*m*256]=-t191;
Y[pos+(blockIdx.y*180+92)*m*256]=-t152;
Y[pos+(blockIdx.y*180+93)*m*256]=-t153;
Y[pos+(blockIdx.y*180+94)*m*256]=-t154;
Y[pos+(blockIdx.y*180+95)*m*256]=-t112;
Y[pos+(blockIdx.y*180+96)*m*256]=t250;
Y[pos+(blockIdx.y*180+97)*m*256]=-t74;
Y[pos+(blockIdx.y*180+98)*m*256]=-t251;
Y[pos+(blockIdx.y*180+99)*m*256]=t222;
Y[pos+(blockIdx.y*180+100)*m*256]=-t75;
Y[pos+(blockIdx.y*180+101)*m*256]=t252;
Y[pos+(blockIdx.y*180+102)*m*256]=t223;
Y[pos+(blockIdx.y*180+103)*m*256]=t253;
Y[pos+(blockIdx.y*180+104)*m*256]=t277;
Y[pos+(blockIdx.y*180+105)*m*256]=-t76;
Y[pos+(blockIdx.y*180+106)*m*256]=t254;
Y[pos+(blockIdx.y*180+107)*m*256]=-t255;
Y[pos+(blockIdx.y*180+108)*m*256]=-t9;
Y[pos+(blockIdx.y*180+109)*m*256]=t224;
Y[pos+(blockIdx.y*180+110)*m*256]=t256;
Y[pos+(blockIdx.y*180+111)*m*256]=-t278;
Y[pos+(blockIdx.y*180+112)*m*256]=-t279;
Y[pos+(blockIdx.y*180+113)*m*256]=t257;
Y[pos+(blockIdx.y*180+114)*m*256]=-t258;
Y[pos+(blockIdx.y*180+115)*m*256]=t113;
Y[pos+(blockIdx.y*180+116)*m*256]=t225;
Y[pos+(blockIdx.y*180+117)*m*256]=t192;
Y[pos+(blockIdx.y*180+118)*m*256]=-t155;
Y[pos+(blockIdx.y*180+119)*m*256]=-t226;
Y[pos+(blockIdx.y*180+120)*m*256]=t193;
Y[pos+(blockIdx.y*180+121)*m*256]=-t194;
Y[pos+(blockIdx.y*180+122)*m*256]=t77;
Y[pos+(blockIdx.y*180+123)*m*256]=t156;
Y[pos+(blockIdx.y*180+124)*m*256]=-t227;
Y[pos+(blockIdx.y*180+125)*m*256]=t114;
Y[pos+(blockIdx.y*180+126)*m*256]=t228;
Y[pos+(blockIdx.y*180+127)*m*256]=-t229;
Y[pos+(blockIdx.y*180+128)*m*256]=t115;
Y[pos+(blockIdx.y*180+129)*m*256]=-t116;
Y[pos+(blockIdx.y*180+130)*m*256]=-t195;
Y[pos+(blockIdx.y*180+131)*m*256]=t259;
Y[pos+(blockIdx.y*180+132)*m*256]=-t230;
Y[pos+(blockIdx.y*180+133)*m*256]=-t260;
Y[pos+(blockIdx.y*180+134)*m*256]=-t261;
Y[pos+(blockIdx.y*180+135)*m*256]=-t262;
Y[pos+(blockIdx.y*180+136)*m*256]=t196;
Y[pos+(blockIdx.y*180+137)*m*256]=-t231;
Y[pos+(blockIdx.y*180+138)*m*256]=-t197;
Y[pos+(blockIdx.y*180+139)*m*256]=-t117;
Y[pos+(blockIdx.y*180+140)*m*256]=-t157;
Y[pos+(blockIdx.y*180+141)*m*256]=-t198;
Y[pos+(blockIdx.y*180+142)*m*256]=t118;
Y[pos+(blockIdx.y*180+143)*m*256]=t119;
Y[pos+(blockIdx.y*180+144)*m*256]=-t199;
Y[pos+(blockIdx.y*180+145)*m*256]=-t263;
Y[pos+(blockIdx.y*180+146)*m*256]=t287;
Y[pos+(blockIdx.y*180+147)*m*256]=t280;
Y[pos+(blockIdx.y*180+148)*m*256]=-t281;
Y[pos+(blockIdx.y*180+149)*m*256]=t282;
Y[pos+(blockIdx.y*180+150)*m*256]=-t232;
Y[pos+(blockIdx.y*180+151)*m*256]=-t233;
Y[pos+(blockIdx.y*180+152)*m*256]=t234;
Y[pos+(blockIdx.y*180+153)*m*256]=t48;
Y[pos+(blockIdx.y*180+154)*m*256]=t235;
Y[pos+(blockIdx.y*180+155)*m*256]=t236;
Y[pos+(blockIdx.y*180+156)*m*256]=-t40;
Y[pos+(blockIdx.y*180+157)*m*256]=-t200;
Y[pos+(blockIdx.y*180+158)*m*256]=t158;
Y[pos+(blockIdx.y*180+159)*m*256]=-t264;
Y[pos+(blockIdx.y*180+160)*m*256]=-t78;
Y[pos+(blockIdx.y*180+161)*m*256]=-t265;
Y[pos+(blockIdx.y*180+162)*m*256]=-t237;
Y[pos+(blockIdx.y*180+163)*m*256]=t79;
Y[pos+(blockIdx.y*180+164)*m*256]=-t80;
Y[pos+(blockIdx.y*180+165)*m*256]=-t266;
Y[pos+(blockIdx.y*180+166)*m*256]=t159;
Y[pos+(blockIdx.y*180+167)*m*256]=-t160;
Y[pos+(blockIdx.y*180+168)*m*256]=-t120;
Y[pos+(blockIdx.y*180+169)*m*256]=t161;
Y[pos+(blockIdx.y*180+170)*m*256]=-t121;
Y[pos+(blockIdx.y*180+171)*m*256]=t81;
Y[pos+(blockIdx.y*180+172)*m*256]=t122;
Y[pos+(blockIdx.y*180+173)*m*256]=-t123;
Y[pos+(blockIdx.y*180+174)*m*256]=-t82;
Y[pos+(blockIdx.y*180+175)*m*256]=-t83;
Y[pos+(blockIdx.y*180+176)*m*256]=-t124;
Y[pos+(blockIdx.y*180+177)*m*256]=t84;
Y[pos+(blockIdx.y*180+178)*m*256]=-t10;
Y[pos+(blockIdx.y*180+179)*m*256]=-t85;
}}

__global__ void map1(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*32+row)*224+14*col+q;
    int pos=(row*m+r)*56+14*col+q;
    float f[32];
{
float t1=q<14?__half2float(X[pos+(blockIdx.y*180+0)*m*224]):0.f;
float t2=q<14?__half2float(X[pos+(blockIdx.y*180+1)*m*224]):0.f;
float t3=q<14?__half2float(X[pos+(blockIdx.y*180+2)*m*224]):0.f;
float t4=q<14?__half2float(X[pos+(blockIdx.y*180+3)*m*224]):0.f;
float t5=q<14?__half2float(X[pos+(blockIdx.y*180+4)*m*224]):0.f;
float t6=q<14?__half2float(X[pos+(blockIdx.y*180+5)*m*224]):0.f;
float t7=q<14?__half2float(X[pos+(blockIdx.y*180+6)*m*224]):0.f;
float t8=q<14?__half2float(X[pos+(blockIdx.y*180+7)*m*224]):0.f;
float t9=q<14?__half2float(X[pos+(blockIdx.y*180+8)*m*224]):0.f;
float t10=q<14?__half2float(X[pos+(blockIdx.y*180+9)*m*224]):0.f;
float t11=q<14?__half2float(X[pos+(blockIdx.y*180+10)*m*224]):0.f;
float t12=q<14?__half2float(X[pos+(blockIdx.y*180+11)*m*224]):0.f;
float t13=q<14?__half2float(X[pos+(blockIdx.y*180+12)*m*224]):0.f;
float t14=q<14?__half2float(X[pos+(blockIdx.y*180+13)*m*224]):0.f;
float t15=q<14?__half2float(X[pos+(blockIdx.y*180+14)*m*224]):0.f;
float t16=q<14?__half2float(X[pos+(blockIdx.y*180+15)*m*224]):0.f;
float t17=q<14?__half2float(X[pos+(blockIdx.y*180+16)*m*224]):0.f;
float t18=q<14?__half2float(X[pos+(blockIdx.y*180+17)*m*224]):0.f;
float t19=q<14?__half2float(X[pos+(blockIdx.y*180+18)*m*224]):0.f;
float t20=q<14?__half2float(X[pos+(blockIdx.y*180+19)*m*224]):0.f;
float t21=q<14?__half2float(X[pos+(blockIdx.y*180+20)*m*224]):0.f;
float t22=q<14?__half2float(X[pos+(blockIdx.y*180+21)*m*224]):0.f;
float t23=q<14?__half2float(X[pos+(blockIdx.y*180+22)*m*224]):0.f;
float t24=q<14?__half2float(X[pos+(blockIdx.y*180+23)*m*224]):0.f;
float t25=q<14?__half2float(X[pos+(blockIdx.y*180+24)*m*224]):0.f;
float t26=q<14?__half2float(X[pos+(blockIdx.y*180+25)*m*224]):0.f;
float t27=q<14?__half2float(X[pos+(blockIdx.y*180+26)*m*224]):0.f;
float t28=q<14?__half2float(X[pos+(blockIdx.y*180+27)*m*224]):0.f;
float t29=q<14?__half2float(X[pos+(blockIdx.y*180+28)*m*224]):0.f;
float t30=q<14?__half2float(X[pos+(blockIdx.y*180+29)*m*224]):0.f;
float t31=q<14?__half2float(X[pos+(blockIdx.y*180+30)*m*224]):0.f;
float t32=q<14?__half2float(X[pos+(blockIdx.y*180+31)*m*224]):0.f;
float t33=q<14?__half2float(X[pos+(blockIdx.y*180+32)*m*224]):0.f;
float t34=q<14?__half2float(X[pos+(blockIdx.y*180+33)*m*224]):0.f;
float t35=q<14?__half2float(X[pos+(blockIdx.y*180+34)*m*224]):0.f;
float t36=q<14?__half2float(X[pos+(blockIdx.y*180+35)*m*224]):0.f;
float t37=q<14?__half2float(X[pos+(blockIdx.y*180+36)*m*224]):0.f;
float t38=q<14?__half2float(X[pos+(blockIdx.y*180+37)*m*224]):0.f;
float t39=q<14?__half2float(X[pos+(blockIdx.y*180+38)*m*224]):0.f;
float t40=q<14?__half2float(X[pos+(blockIdx.y*180+39)*m*224]):0.f;
float t41=q<14?__half2float(X[pos+(blockIdx.y*180+40)*m*224]):0.f;
float t42=q<14?__half2float(X[pos+(blockIdx.y*180+41)*m*224]):0.f;
float t43=q<14?__half2float(X[pos+(blockIdx.y*180+42)*m*224]):0.f;
float t44=q<14?__half2float(X[pos+(blockIdx.y*180+43)*m*224]):0.f;
float t45=q<14?__half2float(X[pos+(blockIdx.y*180+44)*m*224]):0.f;
float t46=q<14?__half2float(X[pos+(blockIdx.y*180+45)*m*224]):0.f;
float t47=q<14?__half2float(X[pos+(blockIdx.y*180+46)*m*224]):0.f;
float t48=q<14?__half2float(X[pos+(blockIdx.y*180+47)*m*224]):0.f;
float t49=q<14?__half2float(X[pos+(blockIdx.y*180+48)*m*224]):0.f;
float t50=q<14?__half2float(X[pos+(blockIdx.y*180+49)*m*224]):0.f;
float t51=q<14?__half2float(X[pos+(blockIdx.y*180+50)*m*224]):0.f;
float t52=q<14?__half2float(X[pos+(blockIdx.y*180+51)*m*224]):0.f;
float t53=q<14?__half2float(X[pos+(blockIdx.y*180+52)*m*224]):0.f;
float t54=q<14?__half2float(X[pos+(blockIdx.y*180+53)*m*224]):0.f;
float t55=q<14?__half2float(X[pos+(blockIdx.y*180+54)*m*224]):0.f;
float t56=q<14?__half2float(X[pos+(blockIdx.y*180+55)*m*224]):0.f;
float t57=q<14?__half2float(X[pos+(blockIdx.y*180+56)*m*224]):0.f;
float t58=q<14?__half2float(X[pos+(blockIdx.y*180+57)*m*224]):0.f;
float t59=q<14?__half2float(X[pos+(blockIdx.y*180+58)*m*224]):0.f;
float t60=q<14?__half2float(X[pos+(blockIdx.y*180+59)*m*224]):0.f;
float t61=q<14?__half2float(X[pos+(blockIdx.y*180+60)*m*224]):0.f;
float t62=q<14?__half2float(X[pos+(blockIdx.y*180+61)*m*224]):0.f;
float t63=q<14?__half2float(X[pos+(blockIdx.y*180+62)*m*224]):0.f;
float t64=q<14?__half2float(X[pos+(blockIdx.y*180+63)*m*224]):0.f;
float t65=q<14?__half2float(X[pos+(blockIdx.y*180+64)*m*224]):0.f;
float t66=q<14?__half2float(X[pos+(blockIdx.y*180+65)*m*224]):0.f;
float t67=q<14?__half2float(X[pos+(blockIdx.y*180+66)*m*224]):0.f;
float t68=q<14?__half2float(X[pos+(blockIdx.y*180+67)*m*224]):0.f;
float t69=q<14?__half2float(X[pos+(blockIdx.y*180+68)*m*224]):0.f;
float t70=q<14?__half2float(X[pos+(blockIdx.y*180+69)*m*224]):0.f;
float t71=q<14?__half2float(X[pos+(blockIdx.y*180+70)*m*224]):0.f;
float t72=q<14?__half2float(X[pos+(blockIdx.y*180+71)*m*224]):0.f;
float t73=q<14?__half2float(X[pos+(blockIdx.y*180+72)*m*224]):0.f;
float t74=q<14?__half2float(X[pos+(blockIdx.y*180+73)*m*224]):0.f;
float t75=q<14?__half2float(X[pos+(blockIdx.y*180+74)*m*224]):0.f;
float t76=q<14?__half2float(X[pos+(blockIdx.y*180+75)*m*224]):0.f;
float t77=q<14?__half2float(X[pos+(blockIdx.y*180+76)*m*224]):0.f;
float t78=q<14?__half2float(X[pos+(blockIdx.y*180+77)*m*224]):0.f;
float t79=q<14?__half2float(X[pos+(blockIdx.y*180+78)*m*224]):0.f;
float t80=q<14?__half2float(X[pos+(blockIdx.y*180+79)*m*224]):0.f;
float t81=q<14?__half2float(X[pos+(blockIdx.y*180+80)*m*224]):0.f;
float t82=q<14?__half2float(X[pos+(blockIdx.y*180+81)*m*224]):0.f;
float t83=q<14?__half2float(X[pos+(blockIdx.y*180+82)*m*224]):0.f;
float t84=q<14?__half2float(X[pos+(blockIdx.y*180+83)*m*224]):0.f;
float t85=q<14?__half2float(X[pos+(blockIdx.y*180+84)*m*224]):0.f;
float t86=q<14?__half2float(X[pos+(blockIdx.y*180+85)*m*224]):0.f;
float t87=q<14?__half2float(X[pos+(blockIdx.y*180+86)*m*224]):0.f;
float t88=q<14?__half2float(X[pos+(blockIdx.y*180+87)*m*224]):0.f;
float t89=q<14?__half2float(X[pos+(blockIdx.y*180+88)*m*224]):0.f;
float t90=q<14?__half2float(X[pos+(blockIdx.y*180+89)*m*224]):0.f;
float t91=q<14?__half2float(X[pos+(blockIdx.y*180+90)*m*224]):0.f;
float t92=q<14?__half2float(X[pos+(blockIdx.y*180+91)*m*224]):0.f;
float t93=q<14?__half2float(X[pos+(blockIdx.y*180+92)*m*224]):0.f;
float t94=q<14?__half2float(X[pos+(blockIdx.y*180+93)*m*224]):0.f;
float t95=q<14?__half2float(X[pos+(blockIdx.y*180+94)*m*224]):0.f;
float t96=q<14?__half2float(X[pos+(blockIdx.y*180+95)*m*224]):0.f;
float t97=q<14?__half2float(X[pos+(blockIdx.y*180+96)*m*224]):0.f;
float t98=q<14?__half2float(X[pos+(blockIdx.y*180+97)*m*224]):0.f;
float t99=q<14?__half2float(X[pos+(blockIdx.y*180+98)*m*224]):0.f;
float t100=q<14?__half2float(X[pos+(blockIdx.y*180+99)*m*224]):0.f;
float t101=q<14?__half2float(X[pos+(blockIdx.y*180+100)*m*224]):0.f;
float t102=q<14?__half2float(X[pos+(blockIdx.y*180+101)*m*224]):0.f;
float t103=q<14?__half2float(X[pos+(blockIdx.y*180+102)*m*224]):0.f;
float t104=q<14?__half2float(X[pos+(blockIdx.y*180+103)*m*224]):0.f;
float t105=q<14?__half2float(X[pos+(blockIdx.y*180+104)*m*224]):0.f;
float t106=q<14?__half2float(X[pos+(blockIdx.y*180+105)*m*224]):0.f;
float t107=q<14?__half2float(X[pos+(blockIdx.y*180+106)*m*224]):0.f;
float t108=q<14?__half2float(X[pos+(blockIdx.y*180+107)*m*224]):0.f;
float t109=q<14?__half2float(X[pos+(blockIdx.y*180+108)*m*224]):0.f;
float t110=q<14?__half2float(X[pos+(blockIdx.y*180+109)*m*224]):0.f;
float t111=q<14?__half2float(X[pos+(blockIdx.y*180+110)*m*224]):0.f;
float t112=q<14?__half2float(X[pos+(blockIdx.y*180+111)*m*224]):0.f;
float t113=q<14?__half2float(X[pos+(blockIdx.y*180+112)*m*224]):0.f;
float t114=q<14?__half2float(X[pos+(blockIdx.y*180+113)*m*224]):0.f;
float t115=q<14?__half2float(X[pos+(blockIdx.y*180+114)*m*224]):0.f;
float t116=q<14?__half2float(X[pos+(blockIdx.y*180+115)*m*224]):0.f;
float t117=q<14?__half2float(X[pos+(blockIdx.y*180+116)*m*224]):0.f;
float t118=q<14?__half2float(X[pos+(blockIdx.y*180+117)*m*224]):0.f;
float t119=q<14?__half2float(X[pos+(blockIdx.y*180+118)*m*224]):0.f;
float t120=q<14?__half2float(X[pos+(blockIdx.y*180+119)*m*224]):0.f;
float t121=q<14?__half2float(X[pos+(blockIdx.y*180+120)*m*224]):0.f;
float t122=q<14?__half2float(X[pos+(blockIdx.y*180+121)*m*224]):0.f;
float t123=q<14?__half2float(X[pos+(blockIdx.y*180+122)*m*224]):0.f;
float t124=q<14?__half2float(X[pos+(blockIdx.y*180+123)*m*224]):0.f;
float t125=q<14?__half2float(X[pos+(blockIdx.y*180+124)*m*224]):0.f;
float t126=q<14?__half2float(X[pos+(blockIdx.y*180+125)*m*224]):0.f;
float t127=q<14?__half2float(X[pos+(blockIdx.y*180+126)*m*224]):0.f;
float t128=q<14?__half2float(X[pos+(blockIdx.y*180+127)*m*224]):0.f;
float t129=q<14?__half2float(X[pos+(blockIdx.y*180+128)*m*224]):0.f;
float t130=q<14?__half2float(X[pos+(blockIdx.y*180+129)*m*224]):0.f;
float t131=q<14?__half2float(X[pos+(blockIdx.y*180+130)*m*224]):0.f;
float t132=q<14?__half2float(X[pos+(blockIdx.y*180+131)*m*224]):0.f;
float t133=q<14?__half2float(X[pos+(blockIdx.y*180+132)*m*224]):0.f;
float t134=q<14?__half2float(X[pos+(blockIdx.y*180+133)*m*224]):0.f;
float t135=q<14?__half2float(X[pos+(blockIdx.y*180+134)*m*224]):0.f;
float t136=q<14?__half2float(X[pos+(blockIdx.y*180+135)*m*224]):0.f;
float t137=q<14?__half2float(X[pos+(blockIdx.y*180+136)*m*224]):0.f;
float t138=q<14?__half2float(X[pos+(blockIdx.y*180+137)*m*224]):0.f;
float t139=q<14?__half2float(X[pos+(blockIdx.y*180+138)*m*224]):0.f;
float t140=q<14?__half2float(X[pos+(blockIdx.y*180+139)*m*224]):0.f;
float t141=q<14?__half2float(X[pos+(blockIdx.y*180+140)*m*224]):0.f;
float t142=q<14?__half2float(X[pos+(blockIdx.y*180+141)*m*224]):0.f;
float t143=q<14?__half2float(X[pos+(blockIdx.y*180+142)*m*224]):0.f;
float t144=q<14?__half2float(X[pos+(blockIdx.y*180+143)*m*224]):0.f;
float t145=q<14?__half2float(X[pos+(blockIdx.y*180+144)*m*224]):0.f;
float t146=q<14?__half2float(X[pos+(blockIdx.y*180+145)*m*224]):0.f;
float t147=q<14?__half2float(X[pos+(blockIdx.y*180+146)*m*224]):0.f;
float t148=q<14?__half2float(X[pos+(blockIdx.y*180+147)*m*224]):0.f;
float t149=q<14?__half2float(X[pos+(blockIdx.y*180+148)*m*224]):0.f;
float t150=q<14?__half2float(X[pos+(blockIdx.y*180+149)*m*224]):0.f;
float t151=q<14?__half2float(X[pos+(blockIdx.y*180+150)*m*224]):0.f;
float t152=q<14?__half2float(X[pos+(blockIdx.y*180+151)*m*224]):0.f;
float t153=q<14?__half2float(X[pos+(blockIdx.y*180+152)*m*224]):0.f;
float t154=q<14?__half2float(X[pos+(blockIdx.y*180+153)*m*224]):0.f;
float t155=q<14?__half2float(X[pos+(blockIdx.y*180+154)*m*224]):0.f;
float t156=q<14?__half2float(X[pos+(blockIdx.y*180+155)*m*224]):0.f;
float t157=q<14?__half2float(X[pos+(blockIdx.y*180+156)*m*224]):0.f;
float t158=q<14?__half2float(X[pos+(blockIdx.y*180+157)*m*224]):0.f;
float t159=q<14?__half2float(X[pos+(blockIdx.y*180+158)*m*224]):0.f;
float t160=q<14?__half2float(X[pos+(blockIdx.y*180+159)*m*224]):0.f;
float t161=q<14?__half2float(X[pos+(blockIdx.y*180+160)*m*224]):0.f;
float t162=q<14?__half2float(X[pos+(blockIdx.y*180+161)*m*224]):0.f;
float t163=q<14?__half2float(X[pos+(blockIdx.y*180+162)*m*224]):0.f;
float t164=q<14?__half2float(X[pos+(blockIdx.y*180+163)*m*224]):0.f;
float t165=q<14?__half2float(X[pos+(blockIdx.y*180+164)*m*224]):0.f;
float t166=q<14?__half2float(X[pos+(blockIdx.y*180+165)*m*224]):0.f;
float t167=q<14?__half2float(X[pos+(blockIdx.y*180+166)*m*224]):0.f;
float t168=q<14?__half2float(X[pos+(blockIdx.y*180+167)*m*224]):0.f;
float t169=q<14?__half2float(X[pos+(blockIdx.y*180+168)*m*224]):0.f;
float t170=q<14?__half2float(X[pos+(blockIdx.y*180+169)*m*224]):0.f;
float t171=q<14?__half2float(X[pos+(blockIdx.y*180+170)*m*224]):0.f;
float t172=q<14?__half2float(X[pos+(blockIdx.y*180+171)*m*224]):0.f;
float t173=q<14?__half2float(X[pos+(blockIdx.y*180+172)*m*224]):0.f;
float t174=q<14?__half2float(X[pos+(blockIdx.y*180+173)*m*224]):0.f;
float t175=q<14?__half2float(X[pos+(blockIdx.y*180+174)*m*224]):0.f;
float t176=q<14?__half2float(X[pos+(blockIdx.y*180+175)*m*224]):0.f;
float t177=q<14?__half2float(X[pos+(blockIdx.y*180+176)*m*224]):0.f;
float t178=q<14?__half2float(X[pos+(blockIdx.y*180+177)*m*224]):0.f;
float t179=q<14?__half2float(X[pos+(blockIdx.y*180+178)*m*224]):0.f;
float t180=q<14?__half2float(X[pos+(blockIdx.y*180+179)*m*224]):0.f;
float t181=t180+-t26;
float t182=-t174+t20;
float t183=t153+-t159;
float t184=t183+-t158;
float t185=-t145+t181;
float t186=t185+t166;
float t187=t139+t182;
float t188=t187+-t160;
float t189=-t118+t124;
float t190=t189+t123;
float t191=-t48+t53;
float t192=-t19+-t12;
float t193=t192+t186;
float t194=t13+t188;
float t195=t179+-t25;
float t196=t177+-t23;
float t197=t167+-t173;
float t198=t156+t184;
float t199=-t144+t195;
float t200=t199+t165;
float t201=-t142+t196;
float t202=t201+t163;
float t203=-t131+t54;
float t204=t125+-t130;
float t205=-t121+t190;
float t206=t97+-t102;
float t207=-t96+t193;
float t208=t90+t194;
float t209=t82+t40;
float t210=t209+t203;
float t211=t81+t39;
float t212=-t76+-t34;
float t213=t51+-t191;
float t214=t213+t198;
float t215=t214+-t205;
float t216=t37+-t198;
float t217=-t18+-t10;
float t218=t217+t200;
float t219=-t16+-t11;
float t220=t219+t202;
float t221=-t2+t12;
float t222=t221+t6;
float t223=-t178+t24;
float t224=-t176+t22;
float t225=-t175+t21;
float t226=-t172+t197;
float t227=t170+t205;
float t228=t157+t159;
float t229=t155+t184;
float t230=-t154+-t158;
float t231=-t152+t210;
float t232=t231+t6;
float t233=-t151+t211;
float t234=t233+t5;
float t235=t146+t212;
float t236=t235+t232;
float t237=t143+t223;
float t238=t237+-t164;
float t239=t141+t224;
float t240=t239+-t162;
float t241=t140+t225;
float t242=t241+-t161;
float t243=t138+-t103;
float t244=t137+t234;
float t245=-t132+t244;
float t246=-t128+-t204;
float t247=t246+t215;
float t248=-t117+-t181;
float t249=t248+t207;
float t250=t249+t222;
float t251=t111+-t182;
float t252=t251+t208;
float t253=t252+t250;
float t254=t100+t206;
float t255=-t95+t218;
float t256=t255+t226;
float t257=-t93+t220;
float t258=t257+-t227;
float t259=t79+t216;
float t260=t259+t247;
float t261=-t47+t26;
float t262=t261+t243;
float t263=-t46+t25;
float t264=t41+-t20;
float t265=t264+t262;
float t266=t265+t263;
float t267=-t38+t228;
float t268=-t36+t229;
float t269=-t35+-t230;
float t270=t17+t238;
float t271=t15+t240;
float t272=t14+t9;
float t273=t272+t242;
float t274=t3+t11;
float t275=t274+-t8;
float t276=t1+t10;
float t277=t276+t5;
float t278=-t149+-t236;
float t279=t278+t260;
float t280=t279+-t8;
float t281=-t135+t245;
float t282=t281+t254;
float t283=t282+-t280;
float t284=-t122+-t124;
float t285=-t120+t190;
float t286=t119+t123;
float t287=-t116+-t195;
float t288=t287+t253;
float t289=t288+t256;
float t290=t289+t277;
float t291=-t114+-t196;
float t292=t291+t258;
float t293=t292+t275;
float t294=t109+-t218;
float t295=-t104+-t194;
float t296=t295+t294;
float t297=-t99+-t206;
float t298=-t98+-t102;
float t299=t94+t270;
float t300=t92+t271;
float t301=t91+t273;
float t302=t88+t256;
float t303=-t83+t208;
float t304=t303+t302;
float t305=-t80+t267;
float t306=-t78+t268;
float t307=-t77+t269;
float t308=t74+-t277;
float t309=-t69+t308;
float t310=t62+-t68;
float t311=-t60+-t39;
float t312=t311+-t200;
float t313=t55+-t188;
float t314=t313+t34;
float t315=t314+t312;
float t316=-t52+-t228;
float t317=-t50+t191;
float t318=t317+-t229;
float t319=-t49+-t53;
float t320=t319+t230;
float t321=t44+-t23;
float t322=t321+t266;
float t323=t322+t283;
float t324=-t33+-t166;
float t325=t324+-t210;
float t326=t27+t160;
float t327=t326+-t212;
float t328=t327+t325;
float t329=t4+-t9;
float t330=-t290+t293;
float t331=t330+-t7;
float t332=t171+t173;
float t333=t332+t299;
float t334=t169+t300;
float t335=-t168+-t197;
float t336=t335+-t301;
float t337=t150+-t232;
float t338=t337+t305;
float t339=t148+t236;
float t340=t339+t306;
float t341=t147+t307;
float t342=t136+-t101;
float t343=t342+-t338;
float t344=t134+-t245;
float t345=t344+t297;
float t346=t345+-t340;
float t347=t133+t244;
float t348=t347+t298;
float t349=t348+-t341;
float t350=t129+t284;
float t351=t350+t316;
float t352=t127+t204;
float t353=t352+t285;
float t354=t353+t318;
float t355=t126+t130;
float t356=t355+-t286;
float t357=t356+t320;
float t358=t115+-t223;
float t359=t358+-t250;
float t360=t113+-t224;
float t361=t360+t290;
float t362=t112+-t225;
float t363=t362+t253;
float t364=t363+-t293;
float t365=t364+t329;
float t366=t110+-t193;
float t367=t366+-t103;
float t368=t106+t271;
float t369=t368+-t296;
float t370=t369+t297;
float t371=t89+-t54;
float t372=t371+t207;
float t373=-t85+t304;
float t374=t373+-t318;
float t375=t374+t334;
float t376=t75+-t203;
float t377=t376+-t222;
float t378=t377+t243;
float t379=-t71+t309;
float t380=t379+-t346;
float t381=-t67+t226;
float t382=t381+-t234;
float t383=t65+t227;
float t384=t383+t280;
float t385=t384+t310;
float t386=-t61+-t186;
float t387=t386+-t40;
float t388=t57+-t240;
float t389=t388+-t268;
float t390=t389+t315;
float t391=-t45+t24;
float t392=t391+t262;
float t393=t392+t343;
float t394=-t43+t22;
float t395=t394+-t266;
float t396=t395+t346;
float t397=-t42+t21;
float t398=t397+t263;
float t399=t398+-t323;
float t400=t399+t349;
float t401=-t32+-t165;
float t402=t401+-t211;
float t403=-t30+-t163;
float t404=t403+-t260;
float t405=t404+-t328;
float t406=t285+t334;
float t407=t406+t361;
float t408=t284+t333;
float t409=t408+t359;
float t410=t372+t375;
float t411=-t87+-t316;
float t412=t411+t333;
float t413=t412+t375;
float t414=t331+t323;
float t415=t414+t382;
float t416=t415+t385;
float t417=-t63+t301;
float t418=t417+t341;
float t419=t418+t365;
float t420=t419+-t385;
float t421=t420+t400;
float t422=-t107+t220;
float t423=t422+t254;
float t424=t423+t296;
float t425=t424+t367;
float t426=t105+t273;
float t427=t426+t294;
float t428=t427+t298;
float t429=-t64+t300;
float t430=t429+-t310;
float t431=t430+t340;
float t432=t431+t361;
float t433=t432+-t382;
float t434=t433+t396;
float t435=-t66+t299;
float t436=t435+-t68;
float t437=t436+t338;
float t438=t437+t359;
float t439=t438+t393;
float t440=-t367+t370;
float t441=t108+t270;
float t442=t441+-t101;
float t443=t442+t370;
float t444=t286+t336;
float t445=t444+-t365;
float t446=-t86+t215;
float t447=t446+-t258;
float t448=t447+t304;
float t449=t448+t372;
float t450=t84+t302;
float t451=t450+t320;
float t452=t451+t336;
float t453=t354+-t396;
float t454=t351+-t393;
float t455=t378+t380;
float t456=-t73+-t343;
float t457=t456+t380;
float t458=-t323+-t7;
float t459=t357+-t400;
float t460=t72+-t247;
float t461=t460+-t275;
float t462=t461+-t283;
float t463=t462+-t309;
float t464=t463+-t378;
float t465=-t70+-t308;
float t466=t465+-t329;
float t467=t466+-t349;
float t468=t29+t162;
float t469=t468+-t306;
float t470=t469+t328;
float t471=t470+-t354;
float t472=t471+t402;
float t473=t31+t164;
float t474=t473+-t305;
float t475=t474+-t325;
float t476=t475+-t351;
float t477=t387+t390;
float t478=t59+-t238;
float t479=t478+-t267;
float t480=t479+t390;
float t481=-t402+t405;
float t482=t28+t161;
float t483=t482+-t307;
float t484=t483+-t357;
float t485=t484+-t405;
float t486=-t58+-t202;
float t487=t486+-t216;
float t488=t487+-t315;
float t489=t488+-t387;
float t490=t56+-t242;
float t491=t490+-t269;
float t492=t491+-t312;
f[0]=t407;
f[1]=t409;
f[2]=t410;
f[3]=t413;
f[4]=t416;
f[5]=t421;
f[6]=t425;
f[7]=t428;
f[8]=t434;
f[9]=t439;
f[10]=t440;
f[11]=t443;
f[12]=-t331;
f[13]=t445;
f[14]=t449;
f[15]=t452;
f[16]=t453;
f[17]=t454;
f[18]=t455;
f[19]=t457;
f[20]=t458;
f[21]=t459;
f[22]=t464;
f[23]=t467;
f[24]=t472;
f[25]=t476;
f[26]=t477;
f[27]=t480;
f[28]=t481;
f[29]=t485;
f[30]=t489;
f[31]=t492;
}
    #pragma unroll
    for(int i=0;i<32;i++){
        float v=basis<1>(f[i],row,col);
        if(q<14)Y[blockIdx.y*m*7168+base+(i/4)*4*224+(i%4)*56]=v;
    }
}

__global__ void map2(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*32+row)*256+16*col+q;
    int pos=(row*m+r)*64+16*col+q;
    float f[32];

    #pragma unroll
    for(int i=0;i<32;i++)f[i]=basis<0>(q<16?X[blockIdx.y*m*8192+base+(i/4)*4*256+(i%4)*64]:0.f,row,col);
    if(q<16)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=f[24];
float t26=f[25];
float t27=f[26];
float t28=f[27];
float t29=f[28];
float t30=f[29];
float t31=f[30];
float t32=f[31];
float t33=-t16+-t14;
float t34=t13+t33;
float t35=-t30+t10;
float t36=t28+-t25;
float t37=-t15+t34;
float t38=t11+t3;
float t39=t16+t4;
float t40=t14+-t4;
float t41=t19+t18;
float t42=t7+t3;
float t43=-t37+t42;
float t44=t2+t6;
float t45=t4+t44;
float t46=-t28+t24;
float t47=t9+-t29;
float t48=t22+t35;
float t49=-t26+t48;
float t50=t46+-t35;
float t51=t49+t50;
float t52=t31+-t23;
float t53=t37+t38;
float t54=t13+t43;
float t55=t26+t36;
float t56=t20+t41;
float t57=-t20+t39;
float t58=t1+t40;
float t59=-t6+t3;
float t60=-t1+t45;
float t61=t59+t60;
float t62=t10+-t3;
float t63=-t18+t58;
float t64=-t3+t48;
float t65=t61+t62;
float t66=-t31+t11;
float t67=-t32+t35;
float t68=t24+-t35;
float t69=t66+t67;
float t70=t12+-t47;
float t71=t69+t70;
float t72=-t8+-t47;
float t73=t66+-t68;
float t74=-t71+t72;
float t75=t57+-t47;
float t76=-t27+t23;
float t77=-t25+-t51;
float t78=-t76+t77;
float t79=t21+t78;
float t80=t5+t47;
float t81=t79+t80;
float t82=t29+-t79;
float t83=t17+-t13;
float t84=t83+-t1;
float t85=-t76+t82;
float t86=t32+t30;
float t87=t86+-t85;
float t88=t87+t52;
float t89=-t8+t5;
float t90=t89+-t60;
float t91=t90+-t43;
float t92=-t17+t56;
float t93=-t52+t38;
float t94=t19+t14;
float t95=t81+t76;
float t96=t61+t63;
float t97=t61+t64;
float t98=-t19+t15;
float t99=-t27+-t55;
float t100=t91+t92;
float t101=t88+-t55;
float t102=t18+-t14;
float t103=t1+t65;
float t104=-t27+-t88;
float t105=t71+-t73;
float t106=-t17+t91;
float t107=-t13+t53;
float t108=-t5+t84;
float t109=-t16+t54;
float t110=-t18+t40;
float t111=-t76+-t51;
float t112=-t66+t50;
float t113=t71+-t75;
float t114=-t26+t22;
float t115=t114+-t85;
float t116=t7+t6;
float t117=t116+-t81;
float t118=t117+-t74;
float t119=t66+t74;
float t120=-t29+t65;
float t121=t120+t53;
float t122=t121+t70;
float t123=t25+t46;
float t124=-t19+t33;
float t125=-t84+-t47;
float t126=-t19+t34;
Y[pos+(blockIdx.y*96+0)*m*256]=t47;
Y[pos+(blockIdx.y*96+1)*m*256]=t93;
Y[pos+(blockIdx.y*96+2)*m*256]=t94;
Y[pos+(blockIdx.y*96+3)*m*256]=-t62;
Y[pos+(blockIdx.y*96+4)*m*256]=t33;
Y[pos+(blockIdx.y*96+5)*m*256]=t95;
Y[pos+(blockIdx.y*96+6)*m*256]=t63;
Y[pos+(blockIdx.y*96+7)*m*256]=t44;
Y[pos+(blockIdx.y*96+8)*m*256]=-t72;
Y[pos+(blockIdx.y*96+9)*m*256]=t10;
Y[pos+(blockIdx.y*96+10)*m*256]=-t78;
Y[pos+(blockIdx.y*96+11)*m*256]=-t19;
Y[pos+(blockIdx.y*96+12)*m*256]=t96;
Y[pos+(blockIdx.y*96+13)*m*256]=t46;
Y[pos+(blockIdx.y*96+14)*m*256]=t97;
Y[pos+(blockIdx.y*96+15)*m*256]=-t12;
Y[pos+(blockIdx.y*96+16)*m*256]=-t21;
Y[pos+(blockIdx.y*96+17)*m*256]=t98;
Y[pos+(blockIdx.y*96+18)*m*256]=t68;
Y[pos+(blockIdx.y*96+19)*m*256]=t27;
Y[pos+(blockIdx.y*96+20)*m*256]=t65;
Y[pos+(blockIdx.y*96+21)*m*256]=t14;
Y[pos+(blockIdx.y*96+22)*m*256]=-t79;
Y[pos+(blockIdx.y*96+23)*m*256]=t34;
Y[pos+(blockIdx.y*96+24)*m*256]=t77;
Y[pos+(blockIdx.y*96+25)*m*256]=-t3;
Y[pos+(blockIdx.y*96+26)*m*256]=t51;
Y[pos+(blockIdx.y*96+27)*m*256]=t67;
Y[pos+(blockIdx.y*96+28)*m*256]=t88;
Y[pos+(blockIdx.y*96+29)*m*256]=t45;
Y[pos+(blockIdx.y*96+30)*m*256]=t99;
Y[pos+(blockIdx.y*96+31)*m*256]=t58;
Y[pos+(blockIdx.y*96+32)*m*256]=t100;
Y[pos+(blockIdx.y*96+33)*m*256]=t101;
Y[pos+(blockIdx.y*96+34)*m*256]=-t35;
Y[pos+(blockIdx.y*96+35)*m*256]=t85;
Y[pos+(blockIdx.y*96+36)*m*256]=t48;
Y[pos+(blockIdx.y*96+37)*m*256]=t17;
Y[pos+(blockIdx.y*96+38)*m*256]=-t52;
Y[pos+(blockIdx.y*96+39)*m*256]=t102;
Y[pos+(blockIdx.y*96+40)*m*256]=-t29;
Y[pos+(blockIdx.y*96+41)*m*256]=t103;
Y[pos+(blockIdx.y*96+42)*m*256]=-t92;
Y[pos+(blockIdx.y*96+43)*m*256]=-t46;
Y[pos+(blockIdx.y*96+44)*m*256]=t104;
Y[pos+(blockIdx.y*96+45)*m*256]=t105;
Y[pos+(blockIdx.y*96+46)*m*256]=t106;
Y[pos+(blockIdx.y*96+47)*m*256]=-t50;
Y[pos+(blockIdx.y*96+48)*m*256]=-t81;
Y[pos+(blockIdx.y*96+49)*m*256]=-t64;
Y[pos+(blockIdx.y*96+50)*m*256]=t40;
Y[pos+(blockIdx.y*96+51)*m*256]=t43;
Y[pos+(blockIdx.y*96+52)*m*256]=t107;
Y[pos+(blockIdx.y*96+53)*m*256]=t108;
Y[pos+(blockIdx.y*96+54)*m*256]=t6;
Y[pos+(blockIdx.y*96+55)*m*256]=t14;
Y[pos+(blockIdx.y*96+56)*m*256]=-t24;
Y[pos+(blockIdx.y*96+57)*m*256]=-t57;
Y[pos+(blockIdx.y*96+58)*m*256]=-t69;
Y[pos+(blockIdx.y*96+59)*m*256]=t39;
Y[pos+(blockIdx.y*96+60)*m*256]=t109;
Y[pos+(blockIdx.y*96+61)*m*256]=t8;
Y[pos+(blockIdx.y*96+62)*m*256]=t70;
Y[pos+(blockIdx.y*96+63)*m*256]=t54;
Y[pos+(blockIdx.y*96+64)*m*256]=t110;
Y[pos+(blockIdx.y*96+65)*m*256]=-t59;
Y[pos+(blockIdx.y*96+66)*m*256]=t25;
Y[pos+(blockIdx.y*96+67)*m*256]=t111;
Y[pos+(blockIdx.y*96+68)*m*256]=t112;
Y[pos+(blockIdx.y*96+69)*m*256]=t113;
Y[pos+(blockIdx.y*96+70)*m*256]=t115;
Y[pos+(blockIdx.y*96+71)*m*256]=t118;
Y[pos+(blockIdx.y*96+72)*m*256]=t91;
Y[pos+(blockIdx.y*96+73)*m*256]=t73;
Y[pos+(blockIdx.y*96+74)*m*256]=t75;
Y[pos+(blockIdx.y*96+75)*m*256]=t56;
Y[pos+(blockIdx.y*96+76)*m*256]=t37;
Y[pos+(blockIdx.y*96+77)*m*256]=-t36;
Y[pos+(blockIdx.y*96+78)*m*256]=t55;
Y[pos+(blockIdx.y*96+79)*m*256]=t119;
Y[pos+(blockIdx.y*96+80)*m*256]=-t4;
Y[pos+(blockIdx.y*96+81)*m*256]=t53;
Y[pos+(blockIdx.y*96+82)*m*256]=-t82;
Y[pos+(blockIdx.y*96+83)*m*256]=-t74;
Y[pos+(blockIdx.y*96+84)*m*256]=-t49;
Y[pos+(blockIdx.y*96+85)*m*256]=t122;
Y[pos+(blockIdx.y*96+86)*m*256]=t38;
Y[pos+(blockIdx.y*96+87)*m*256]=-t80;
Y[pos+(blockIdx.y*96+88)*m*256]=-t41;
Y[pos+(blockIdx.y*96+89)*m*256]=-t60;
Y[pos+(blockIdx.y*96+90)*m*256]=t123;
Y[pos+(blockIdx.y*96+91)*m*256]=t32;
Y[pos+(blockIdx.y*96+92)*m*256]=t124;
Y[pos+(blockIdx.y*96+93)*m*256]=t42;
Y[pos+(blockIdx.y*96+94)*m*256]=t125;
Y[pos+(blockIdx.y*96+95)*m*256]=t126;
}}

__global__ void map3(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*32+row)*224+14*col+q;
    int pos=(row*m+r)*56+14*col+q;
    float f[32];
{
float t1=q<14?__half2float(X[pos+(blockIdx.y*96+0)*m*224]):0.f;
float t2=q<14?__half2float(X[pos+(blockIdx.y*96+1)*m*224]):0.f;
float t3=q<14?__half2float(X[pos+(blockIdx.y*96+2)*m*224]):0.f;
float t4=q<14?__half2float(X[pos+(blockIdx.y*96+3)*m*224]):0.f;
float t5=q<14?__half2float(X[pos+(blockIdx.y*96+4)*m*224]):0.f;
float t6=q<14?__half2float(X[pos+(blockIdx.y*96+5)*m*224]):0.f;
float t7=q<14?__half2float(X[pos+(blockIdx.y*96+6)*m*224]):0.f;
float t8=q<14?__half2float(X[pos+(blockIdx.y*96+7)*m*224]):0.f;
float t9=q<14?__half2float(X[pos+(blockIdx.y*96+8)*m*224]):0.f;
float t10=q<14?__half2float(X[pos+(blockIdx.y*96+9)*m*224]):0.f;
float t11=q<14?__half2float(X[pos+(blockIdx.y*96+10)*m*224]):0.f;
float t12=q<14?__half2float(X[pos+(blockIdx.y*96+11)*m*224]):0.f;
float t13=q<14?__half2float(X[pos+(blockIdx.y*96+12)*m*224]):0.f;
float t14=q<14?__half2float(X[pos+(blockIdx.y*96+13)*m*224]):0.f;
float t15=q<14?__half2float(X[pos+(blockIdx.y*96+14)*m*224]):0.f;
float t16=q<14?__half2float(X[pos+(blockIdx.y*96+15)*m*224]):0.f;
float t17=q<14?__half2float(X[pos+(blockIdx.y*96+16)*m*224]):0.f;
float t18=q<14?__half2float(X[pos+(blockIdx.y*96+17)*m*224]):0.f;
float t19=q<14?__half2float(X[pos+(blockIdx.y*96+18)*m*224]):0.f;
float t20=q<14?__half2float(X[pos+(blockIdx.y*96+19)*m*224]):0.f;
float t21=q<14?__half2float(X[pos+(blockIdx.y*96+20)*m*224]):0.f;
float t22=q<14?__half2float(X[pos+(blockIdx.y*96+21)*m*224]):0.f;
float t23=q<14?__half2float(X[pos+(blockIdx.y*96+22)*m*224]):0.f;
float t24=q<14?__half2float(X[pos+(blockIdx.y*96+23)*m*224]):0.f;
float t25=q<14?__half2float(X[pos+(blockIdx.y*96+24)*m*224]):0.f;
float t26=q<14?__half2float(X[pos+(blockIdx.y*96+25)*m*224]):0.f;
float t27=q<14?__half2float(X[pos+(blockIdx.y*96+26)*m*224]):0.f;
float t28=q<14?__half2float(X[pos+(blockIdx.y*96+27)*m*224]):0.f;
float t29=q<14?__half2float(X[pos+(blockIdx.y*96+28)*m*224]):0.f;
float t30=q<14?__half2float(X[pos+(blockIdx.y*96+29)*m*224]):0.f;
float t31=q<14?__half2float(X[pos+(blockIdx.y*96+30)*m*224]):0.f;
float t32=q<14?__half2float(X[pos+(blockIdx.y*96+31)*m*224]):0.f;
float t33=q<14?__half2float(X[pos+(blockIdx.y*96+32)*m*224]):0.f;
float t34=q<14?__half2float(X[pos+(blockIdx.y*96+33)*m*224]):0.f;
float t35=q<14?__half2float(X[pos+(blockIdx.y*96+34)*m*224]):0.f;
float t36=q<14?__half2float(X[pos+(blockIdx.y*96+35)*m*224]):0.f;
float t37=q<14?__half2float(X[pos+(blockIdx.y*96+36)*m*224]):0.f;
float t38=q<14?__half2float(X[pos+(blockIdx.y*96+37)*m*224]):0.f;
float t39=q<14?__half2float(X[pos+(blockIdx.y*96+38)*m*224]):0.f;
float t40=q<14?__half2float(X[pos+(blockIdx.y*96+39)*m*224]):0.f;
float t41=q<14?__half2float(X[pos+(blockIdx.y*96+40)*m*224]):0.f;
float t42=q<14?__half2float(X[pos+(blockIdx.y*96+41)*m*224]):0.f;
float t43=q<14?__half2float(X[pos+(blockIdx.y*96+42)*m*224]):0.f;
float t44=q<14?__half2float(X[pos+(blockIdx.y*96+43)*m*224]):0.f;
float t45=q<14?__half2float(X[pos+(blockIdx.y*96+44)*m*224]):0.f;
float t46=q<14?__half2float(X[pos+(blockIdx.y*96+45)*m*224]):0.f;
float t47=q<14?__half2float(X[pos+(blockIdx.y*96+46)*m*224]):0.f;
float t48=q<14?__half2float(X[pos+(blockIdx.y*96+47)*m*224]):0.f;
float t49=q<14?__half2float(X[pos+(blockIdx.y*96+48)*m*224]):0.f;
float t50=q<14?__half2float(X[pos+(blockIdx.y*96+49)*m*224]):0.f;
float t51=q<14?__half2float(X[pos+(blockIdx.y*96+50)*m*224]):0.f;
float t52=q<14?__half2float(X[pos+(blockIdx.y*96+51)*m*224]):0.f;
float t53=q<14?__half2float(X[pos+(blockIdx.y*96+52)*m*224]):0.f;
float t54=q<14?__half2float(X[pos+(blockIdx.y*96+53)*m*224]):0.f;
float t55=q<14?__half2float(X[pos+(blockIdx.y*96+54)*m*224]):0.f;
float t56=q<14?__half2float(X[pos+(blockIdx.y*96+55)*m*224]):0.f;
float t57=q<14?__half2float(X[pos+(blockIdx.y*96+56)*m*224]):0.f;
float t58=q<14?__half2float(X[pos+(blockIdx.y*96+57)*m*224]):0.f;
float t59=q<14?__half2float(X[pos+(blockIdx.y*96+58)*m*224]):0.f;
float t60=q<14?__half2float(X[pos+(blockIdx.y*96+59)*m*224]):0.f;
float t61=q<14?__half2float(X[pos+(blockIdx.y*96+60)*m*224]):0.f;
float t62=q<14?__half2float(X[pos+(blockIdx.y*96+61)*m*224]):0.f;
float t63=q<14?__half2float(X[pos+(blockIdx.y*96+62)*m*224]):0.f;
float t64=q<14?__half2float(X[pos+(blockIdx.y*96+63)*m*224]):0.f;
float t65=q<14?__half2float(X[pos+(blockIdx.y*96+64)*m*224]):0.f;
float t66=q<14?__half2float(X[pos+(blockIdx.y*96+65)*m*224]):0.f;
float t67=q<14?__half2float(X[pos+(blockIdx.y*96+66)*m*224]):0.f;
float t68=q<14?__half2float(X[pos+(blockIdx.y*96+67)*m*224]):0.f;
float t69=q<14?__half2float(X[pos+(blockIdx.y*96+68)*m*224]):0.f;
float t70=q<14?__half2float(X[pos+(blockIdx.y*96+69)*m*224]):0.f;
float t71=q<14?__half2float(X[pos+(blockIdx.y*96+70)*m*224]):0.f;
float t72=q<14?__half2float(X[pos+(blockIdx.y*96+71)*m*224]):0.f;
float t73=q<14?__half2float(X[pos+(blockIdx.y*96+72)*m*224]):0.f;
float t74=q<14?__half2float(X[pos+(blockIdx.y*96+73)*m*224]):0.f;
float t75=q<14?__half2float(X[pos+(blockIdx.y*96+74)*m*224]):0.f;
float t76=q<14?__half2float(X[pos+(blockIdx.y*96+75)*m*224]):0.f;
float t77=q<14?__half2float(X[pos+(blockIdx.y*96+76)*m*224]):0.f;
float t78=q<14?__half2float(X[pos+(blockIdx.y*96+77)*m*224]):0.f;
float t79=q<14?__half2float(X[pos+(blockIdx.y*96+78)*m*224]):0.f;
float t80=q<14?__half2float(X[pos+(blockIdx.y*96+79)*m*224]):0.f;
float t81=q<14?__half2float(X[pos+(blockIdx.y*96+80)*m*224]):0.f;
float t82=q<14?__half2float(X[pos+(blockIdx.y*96+81)*m*224]):0.f;
float t83=q<14?__half2float(X[pos+(blockIdx.y*96+82)*m*224]):0.f;
float t84=q<14?__half2float(X[pos+(blockIdx.y*96+83)*m*224]):0.f;
float t85=q<14?__half2float(X[pos+(blockIdx.y*96+84)*m*224]):0.f;
float t86=q<14?__half2float(X[pos+(blockIdx.y*96+85)*m*224]):0.f;
float t87=q<14?__half2float(X[pos+(blockIdx.y*96+86)*m*224]):0.f;
float t88=q<14?__half2float(X[pos+(blockIdx.y*96+87)*m*224]):0.f;
float t89=q<14?__half2float(X[pos+(blockIdx.y*96+88)*m*224]):0.f;
float t90=q<14?__half2float(X[pos+(blockIdx.y*96+89)*m*224]):0.f;
float t91=q<14?__half2float(X[pos+(blockIdx.y*96+90)*m*224]):0.f;
float t92=q<14?__half2float(X[pos+(blockIdx.y*96+91)*m*224]):0.f;
float t93=q<14?__half2float(X[pos+(blockIdx.y*96+92)*m*224]):0.f;
float t94=q<14?__half2float(X[pos+(blockIdx.y*96+93)*m*224]):0.f;
float t95=q<14?__half2float(X[pos+(blockIdx.y*96+94)*m*224]):0.f;
float t96=q<14?__half2float(X[pos+(blockIdx.y*96+95)*m*224]):0.f;
float t97=t50+t37;
float t98=t97+t26;
float t99=t74+t57;
float t100=t99+t19;
float t101=t2+-t98;
float t102=t101+t100;
float t103=t31+t57;
float t104=t11+t102;
float t105=t37+-t19;
float t106=t105+-t103;
float t107=t106+t104;
float t108=t15+t98;
float t109=t51+-t81;
float t110=t4+t26;
float t111=t110+t10;
float t112=t82+t87;
float t113=t112+-t77;
float t114=t21+-t108;
float t115=t114+t111;
float t116=t32+t56;
float t117=t116+-t109;
float t118=t60+t109;
float t119=t6+t88;
float t120=t119+t49;
float t121=t66+-t26;
float t122=t87+-t41;
float t123=t122+t111;
float t124=t24+-t56;
float t125=t124+t118;
float t126=-t86+t113;
float t127=t126+t115;
float t128=t7+t117;
float t129=t5+t118;
float t130=t83+t41;
float t131=t75+-t1;
float t132=t36+t120;
float t133=t132+t130;
float t134=t29+t45;
float t135=t134+t20;
float t136=t55+-t121;
float t137=t59+t123;
float t138=t3+-t22;
float t139=t63+-t123;
float t140=t52+t77;
float t141=t90+t108;
float t142=t44+-t69;
float t143=t142+-t48;
float t144=t96+t125;
float t145=t127+t139;
float t146=t9+-t62;
float t147=t68+t69;
float t148=t35+-t23;
float t149=t148+-t143;
float t150=-t95+t128;
float t151=t150+t131;
float t152=t93+-t129;
float t153=t12+t138;
float t154=t153+t144;
float t155=-t45+t10;
float t156=t155+-t130;
float t157=t156+-t137;
float t158=t70+t58;
float t159=t158+t23;
float t160=t159+t131;
float t161=t65+-t81;
float t162=t161+t40;
float t163=t39+t133;
float t164=t163+t135;
float t165=-t34+t78;
float t166=t165+-t91;
float t167=t166+-t57;
float t168=t167+-t135;
float t169=t53+-t113;
float t170=t47+-t73;
float t171=t64+-t94;
float t172=t171+-t140;
float t173=t30+-t136;
float t174=t173+t141;
float t175=t42+-t115;
float t176=t46+t100;
float t177=t176+t145;
float t178=t28+t137;
float t179=t178+t164;
float t180=t67+t91;
float t181=t180+t14;
float t182=t25+t104;
float t183=t17+-t102;
float t184=t79+t20;
float t185=t184+t103;
float t186=t58+t152;
float t187=t186+t162;
float t188=t33+t89;
float t189=t188+t138;
float t190=t189+t170;
float t191=t61+t22;
float t192=t191+t172;
float t193=t80+t84;
float t194=t193+t139;
float t195=t194+t146;
float t196=t195+t179;
float t197=t73+t62;
float t198=t197+t140;
float t199=t198+-t141;
float t200=t8+t174;
float t201=t81+t200;
float t202=t175+-t200;
float t203=t13+t26;
float t204=t203+t128;
float t205=t204+t162;
float t206=t108+t117;
float t207=t94+t136;
float t208=t207+t199;
float t209=t54+t38;
float t210=t209+t169;
float t211=t210+t170;
float t212=t211+t172;
float t213=t212+t174;
float t214=t213+-t175;
float t215=t72+-t94;
float t216=t215+-t84;
float t217=t216+-t49;
float t218=t217+t121;
float t219=t218+t160;
float t220=t88+-t1;
float t221=t220+t146;
float t222=t221+t199;
float t223=t127+t196;
float t224=-t16+-t196;
float t225=t157+-t160;
float t226=t1+t145;
float t227=t129+t192;
float t228=-t169+-t192;
float t229=t18+t152;
float t230=t229+t154;
float t231=-t77+t125;
float t232=-t76+-t187;
float t233=t232+-t190;
float t234=t40+t38;
float t235=t234+t190;
float t236=t151+t154;
float t237=t236+t187;
float t238=-t43+t144;
float t239=t238+t151;
float t240=t120+-t182;
float t241=t240+-t183;
float t242=t241+t185;
float t243=-t71+-t133;
float t244=t243+t168;
float t245=t107+t149;
float t246=-t143+-t183;
float t247=t181+t185;
float t248=-t14+t168;
float t249=t85+t107;
float t250=t249+t147;
float t251=t27+t48;
float t252=t251+t147;
float t253=t252+t181;
float t254=t253+t182;
float t255=t177+t179;
float t256=t92+-t164;
float t257=t149+t157;
float t258=-t143+t177;
f[0]=t201;
f[1]=t202;
f[2]=t205;
f[3]=t206;
f[4]=t208;
f[5]=t214;
f[6]=t219;
f[7]=t222;
f[8]=t223;
f[9]=t224;
f[10]=t225;
f[11]=t226;
f[12]=t227;
f[13]=t228;
f[14]=t230;
f[15]=t231;
f[16]=t233;
f[17]=t235;
f[18]=t237;
f[19]=t239;
f[20]=t242;
f[21]=t244;
f[22]=t245;
f[23]=t246;
f[24]=t247;
f[25]=t248;
f[26]=t250;
f[27]=t254;
f[28]=t255;
f[29]=t256;
f[30]=t257;
f[31]=t258;
}
    #pragma unroll
    for(int i=0;i<32;i++){
        float v=basis<1>(f[i],row,col);
        if(q<14)Y[blockIdx.y*m*7168+base+(i/4)*4*224+(i%4)*56]=v;
    }
}

__global__ void map4(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%4*8+tid%8,row=tid/128%4,r=tid/512;
    int base=(r*16+row)*896+28*col+q;
    int pos=(row*m+r)*112+28*col+q;
    float f[32];

    #pragma unroll
    for(int i=0;i<32;i++)f[i]=basis<0>(q<28?X[blockIdx.y*m*14336+base+(i/8)*4*896+(i%8)*112]:0.f,row,col);
    if(q<28)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=f[24];
float t26=f[25];
float t27=f[26];
float t28=f[27];
float t29=f[28];
float t30=f[29];
float t31=f[30];
float t32=f[31];
float t33=-t28+-t12;
float t34=t4+t33;
float t35=-t16+t11;
float t36=t31+-t7;
float t37=-t20+t34;
float t38=t19+t17;
float t39=t28+t25;
float t40=t12+-t25;
float t41=t21+t13;
float t42=t18+t17;
float t43=-t37+t42;
float t44=t9+t10;
float t45=t25+t44;
float t46=-t31+t30;
float t47=t3+-t8;
float t48=t14+t35;
float t49=-t15+t48;
float t50=t46+-t35;
float t51=t49+t50;
float t52=t24+-t22;
float t53=t37+t38;
float t54=t4+t43;
float t55=t15+t36;
float t56=t29+t41;
float t57=-t29+t39;
float t58=t1+t40;
float t59=-t10+t17;
float t60=-t1+t45;
float t61=t59+t60;
float t62=t11+-t17;
float t63=-t13+t58;
float t64=-t17+t48;
float t65=t61+t62;
float t66=-t24+t19;
float t67=-t32+t35;
float t68=t30+-t35;
float t69=t66+t67;
float t70=t27+-t47;
float t71=t69+t70;
float t72=-t26+-t47;
float t73=t66+-t68;
float t74=-t71+t72;
float t75=t57+-t47;
float t76=-t23+t22;
float t77=-t7+-t51;
float t78=-t76+t77;
float t79=t6+t78;
float t80=t2+t47;
float t81=t79+t80;
float t82=t8+-t79;
float t83=t5+-t4;
float t84=t83+-t1;
float t85=-t76+t82;
float t86=t32+t16;
float t87=t86+-t85;
float t88=t87+t52;
float t89=-t26+t2;
float t90=t89+-t60;
float t91=t90+-t43;
float t92=-t5+t56;
float t93=-t52+t38;
float t94=t21+t12;
float t95=t81+t76;
float t96=t61+t63;
float t97=t61+t64;
float t98=-t21+t20;
float t99=-t23+-t55;
float t100=t91+t92;
float t101=t88+-t55;
float t102=t13+-t12;
float t103=t1+t65;
float t104=-t23+-t88;
float t105=t71+-t73;
float t106=-t5+t91;
float t107=-t4+t53;
float t108=-t2+t84;
float t109=-t28+t54;
float t110=-t13+t40;
float t111=-t76+-t51;
float t112=-t66+t50;
float t113=t71+-t75;
float t114=-t15+t14;
float t115=t114+-t85;
float t116=t18+t10;
float t117=t116+-t81;
float t118=t117+-t74;
float t119=t66+t74;
float t120=-t8+t65;
float t121=t120+t53;
float t122=t121+t70;
float t123=t7+t46;
float t124=-t21+t33;
float t125=-t84+-t47;
float t126=-t21+t34;
Y[pos+(blockIdx.y*96+0)*m*448]=t47;
Y[pos+(blockIdx.y*96+1)*m*448]=t93;
Y[pos+(blockIdx.y*96+2)*m*448]=t94;
Y[pos+(blockIdx.y*96+3)*m*448]=-t62;
Y[pos+(blockIdx.y*96+4)*m*448]=t33;
Y[pos+(blockIdx.y*96+5)*m*448]=t95;
Y[pos+(blockIdx.y*96+6)*m*448]=t63;
Y[pos+(blockIdx.y*96+7)*m*448]=t44;
Y[pos+(blockIdx.y*96+8)*m*448]=-t72;
Y[pos+(blockIdx.y*96+9)*m*448]=t11;
Y[pos+(blockIdx.y*96+10)*m*448]=-t78;
Y[pos+(blockIdx.y*96+11)*m*448]=-t21;
Y[pos+(blockIdx.y*96+12)*m*448]=t96;
Y[pos+(blockIdx.y*96+13)*m*448]=t46;
Y[pos+(blockIdx.y*96+14)*m*448]=t97;
Y[pos+(blockIdx.y*96+15)*m*448]=-t27;
Y[pos+(blockIdx.y*96+16)*m*448]=-t6;
Y[pos+(blockIdx.y*96+17)*m*448]=t98;
Y[pos+(blockIdx.y*96+18)*m*448]=t68;
Y[pos+(blockIdx.y*96+19)*m*448]=t23;
Y[pos+(blockIdx.y*96+20)*m*448]=t65;
Y[pos+(blockIdx.y*96+21)*m*448]=t12;
Y[pos+(blockIdx.y*96+22)*m*448]=-t79;
Y[pos+(blockIdx.y*96+23)*m*448]=t34;
Y[pos+(blockIdx.y*96+24)*m*448]=t77;
Y[pos+(blockIdx.y*96+25)*m*448]=-t17;
Y[pos+(blockIdx.y*96+26)*m*448]=t51;
Y[pos+(blockIdx.y*96+27)*m*448]=t67;
Y[pos+(blockIdx.y*96+28)*m*448]=t88;
Y[pos+(blockIdx.y*96+29)*m*448]=t45;
Y[pos+(blockIdx.y*96+30)*m*448]=t99;
Y[pos+(blockIdx.y*96+31)*m*448]=t58;
Y[pos+(blockIdx.y*96+32)*m*448]=t100;
Y[pos+(blockIdx.y*96+33)*m*448]=t101;
Y[pos+(blockIdx.y*96+34)*m*448]=-t35;
Y[pos+(blockIdx.y*96+35)*m*448]=t85;
Y[pos+(blockIdx.y*96+36)*m*448]=t48;
Y[pos+(blockIdx.y*96+37)*m*448]=t5;
Y[pos+(blockIdx.y*96+38)*m*448]=-t52;
Y[pos+(blockIdx.y*96+39)*m*448]=t102;
Y[pos+(blockIdx.y*96+40)*m*448]=-t8;
Y[pos+(blockIdx.y*96+41)*m*448]=t103;
Y[pos+(blockIdx.y*96+42)*m*448]=-t92;
Y[pos+(blockIdx.y*96+43)*m*448]=-t46;
Y[pos+(blockIdx.y*96+44)*m*448]=t104;
Y[pos+(blockIdx.y*96+45)*m*448]=t105;
Y[pos+(blockIdx.y*96+46)*m*448]=t106;
Y[pos+(blockIdx.y*96+47)*m*448]=-t50;
Y[pos+(blockIdx.y*96+48)*m*448]=-t81;
Y[pos+(blockIdx.y*96+49)*m*448]=-t64;
Y[pos+(blockIdx.y*96+50)*m*448]=t40;
Y[pos+(blockIdx.y*96+51)*m*448]=t43;
Y[pos+(blockIdx.y*96+52)*m*448]=t107;
Y[pos+(blockIdx.y*96+53)*m*448]=t108;
Y[pos+(blockIdx.y*96+54)*m*448]=t10;
Y[pos+(blockIdx.y*96+55)*m*448]=t12;
Y[pos+(blockIdx.y*96+56)*m*448]=-t30;
Y[pos+(blockIdx.y*96+57)*m*448]=-t57;
Y[pos+(blockIdx.y*96+58)*m*448]=-t69;
Y[pos+(blockIdx.y*96+59)*m*448]=t39;
Y[pos+(blockIdx.y*96+60)*m*448]=t109;
Y[pos+(blockIdx.y*96+61)*m*448]=t26;
Y[pos+(blockIdx.y*96+62)*m*448]=t70;
Y[pos+(blockIdx.y*96+63)*m*448]=t54;
Y[pos+(blockIdx.y*96+64)*m*448]=t110;
Y[pos+(blockIdx.y*96+65)*m*448]=-t59;
Y[pos+(blockIdx.y*96+66)*m*448]=t7;
Y[pos+(blockIdx.y*96+67)*m*448]=t111;
Y[pos+(blockIdx.y*96+68)*m*448]=t112;
Y[pos+(blockIdx.y*96+69)*m*448]=t113;
Y[pos+(blockIdx.y*96+70)*m*448]=t115;
Y[pos+(blockIdx.y*96+71)*m*448]=t118;
Y[pos+(blockIdx.y*96+72)*m*448]=t91;
Y[pos+(blockIdx.y*96+73)*m*448]=t73;
Y[pos+(blockIdx.y*96+74)*m*448]=t75;
Y[pos+(blockIdx.y*96+75)*m*448]=t56;
Y[pos+(blockIdx.y*96+76)*m*448]=t37;
Y[pos+(blockIdx.y*96+77)*m*448]=-t36;
Y[pos+(blockIdx.y*96+78)*m*448]=t55;
Y[pos+(blockIdx.y*96+79)*m*448]=t119;
Y[pos+(blockIdx.y*96+80)*m*448]=-t25;
Y[pos+(blockIdx.y*96+81)*m*448]=t53;
Y[pos+(blockIdx.y*96+82)*m*448]=-t82;
Y[pos+(blockIdx.y*96+83)*m*448]=-t74;
Y[pos+(blockIdx.y*96+84)*m*448]=-t49;
Y[pos+(blockIdx.y*96+85)*m*448]=t122;
Y[pos+(blockIdx.y*96+86)*m*448]=t38;
Y[pos+(blockIdx.y*96+87)*m*448]=-t80;
Y[pos+(blockIdx.y*96+88)*m*448]=-t41;
Y[pos+(blockIdx.y*96+89)*m*448]=-t60;
Y[pos+(blockIdx.y*96+90)*m*448]=t123;
Y[pos+(blockIdx.y*96+91)*m*448]=t32;
Y[pos+(blockIdx.y*96+92)*m*448]=t124;
Y[pos+(blockIdx.y*96+93)*m*448]=t42;
Y[pos+(blockIdx.y*96+94)*m*448]=t125;
Y[pos+(blockIdx.y*96+95)*m*448]=t126;
}}

__global__ void map5(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*16+row)*160+10*col+q;
    int pos=(row*m+r)*40+10*col+q;
    float f[16];
{
float t1=q<10?__half2float(X[pos+(blockIdx.y*96+0)*m*160]):0.f;
float t2=q<10?__half2float(X[pos+(blockIdx.y*96+1)*m*160]):0.f;
float t3=q<10?__half2float(X[pos+(blockIdx.y*96+2)*m*160]):0.f;
float t4=q<10?__half2float(X[pos+(blockIdx.y*96+3)*m*160]):0.f;
float t5=q<10?__half2float(X[pos+(blockIdx.y*96+4)*m*160]):0.f;
float t6=q<10?__half2float(X[pos+(blockIdx.y*96+5)*m*160]):0.f;
float t7=q<10?__half2float(X[pos+(blockIdx.y*96+6)*m*160]):0.f;
float t8=q<10?__half2float(X[pos+(blockIdx.y*96+7)*m*160]):0.f;
float t9=q<10?__half2float(X[pos+(blockIdx.y*96+8)*m*160]):0.f;
float t10=q<10?__half2float(X[pos+(blockIdx.y*96+9)*m*160]):0.f;
float t11=q<10?__half2float(X[pos+(blockIdx.y*96+10)*m*160]):0.f;
float t12=q<10?__half2float(X[pos+(blockIdx.y*96+11)*m*160]):0.f;
float t13=q<10?__half2float(X[pos+(blockIdx.y*96+12)*m*160]):0.f;
float t14=q<10?__half2float(X[pos+(blockIdx.y*96+13)*m*160]):0.f;
float t15=q<10?__half2float(X[pos+(blockIdx.y*96+14)*m*160]):0.f;
float t16=q<10?__half2float(X[pos+(blockIdx.y*96+15)*m*160]):0.f;
float t17=q<10?__half2float(X[pos+(blockIdx.y*96+16)*m*160]):0.f;
float t18=q<10?__half2float(X[pos+(blockIdx.y*96+17)*m*160]):0.f;
float t19=q<10?__half2float(X[pos+(blockIdx.y*96+18)*m*160]):0.f;
float t20=q<10?__half2float(X[pos+(blockIdx.y*96+19)*m*160]):0.f;
float t21=q<10?__half2float(X[pos+(blockIdx.y*96+20)*m*160]):0.f;
float t22=q<10?__half2float(X[pos+(blockIdx.y*96+21)*m*160]):0.f;
float t23=q<10?__half2float(X[pos+(blockIdx.y*96+22)*m*160]):0.f;
float t24=q<10?__half2float(X[pos+(blockIdx.y*96+23)*m*160]):0.f;
float t25=q<10?__half2float(X[pos+(blockIdx.y*96+24)*m*160]):0.f;
float t26=q<10?__half2float(X[pos+(blockIdx.y*96+25)*m*160]):0.f;
float t27=q<10?__half2float(X[pos+(blockIdx.y*96+26)*m*160]):0.f;
float t28=q<10?__half2float(X[pos+(blockIdx.y*96+27)*m*160]):0.f;
float t29=q<10?__half2float(X[pos+(blockIdx.y*96+28)*m*160]):0.f;
float t30=q<10?__half2float(X[pos+(blockIdx.y*96+29)*m*160]):0.f;
float t31=q<10?__half2float(X[pos+(blockIdx.y*96+30)*m*160]):0.f;
float t32=q<10?__half2float(X[pos+(blockIdx.y*96+31)*m*160]):0.f;
float t33=q<10?__half2float(X[pos+(blockIdx.y*96+32)*m*160]):0.f;
float t34=q<10?__half2float(X[pos+(blockIdx.y*96+33)*m*160]):0.f;
float t35=q<10?__half2float(X[pos+(blockIdx.y*96+34)*m*160]):0.f;
float t36=q<10?__half2float(X[pos+(blockIdx.y*96+35)*m*160]):0.f;
float t37=q<10?__half2float(X[pos+(blockIdx.y*96+36)*m*160]):0.f;
float t38=q<10?__half2float(X[pos+(blockIdx.y*96+37)*m*160]):0.f;
float t39=q<10?__half2float(X[pos+(blockIdx.y*96+38)*m*160]):0.f;
float t40=q<10?__half2float(X[pos+(blockIdx.y*96+39)*m*160]):0.f;
float t41=q<10?__half2float(X[pos+(blockIdx.y*96+40)*m*160]):0.f;
float t42=q<10?__half2float(X[pos+(blockIdx.y*96+41)*m*160]):0.f;
float t43=q<10?__half2float(X[pos+(blockIdx.y*96+42)*m*160]):0.f;
float t44=q<10?__half2float(X[pos+(blockIdx.y*96+43)*m*160]):0.f;
float t45=q<10?__half2float(X[pos+(blockIdx.y*96+44)*m*160]):0.f;
float t46=q<10?__half2float(X[pos+(blockIdx.y*96+45)*m*160]):0.f;
float t47=q<10?__half2float(X[pos+(blockIdx.y*96+46)*m*160]):0.f;
float t48=q<10?__half2float(X[pos+(blockIdx.y*96+47)*m*160]):0.f;
float t49=q<10?__half2float(X[pos+(blockIdx.y*96+48)*m*160]):0.f;
float t50=q<10?__half2float(X[pos+(blockIdx.y*96+49)*m*160]):0.f;
float t51=q<10?__half2float(X[pos+(blockIdx.y*96+50)*m*160]):0.f;
float t52=q<10?__half2float(X[pos+(blockIdx.y*96+51)*m*160]):0.f;
float t53=q<10?__half2float(X[pos+(blockIdx.y*96+52)*m*160]):0.f;
float t54=q<10?__half2float(X[pos+(blockIdx.y*96+53)*m*160]):0.f;
float t55=q<10?__half2float(X[pos+(blockIdx.y*96+54)*m*160]):0.f;
float t56=q<10?__half2float(X[pos+(blockIdx.y*96+55)*m*160]):0.f;
float t57=q<10?__half2float(X[pos+(blockIdx.y*96+56)*m*160]):0.f;
float t58=q<10?__half2float(X[pos+(blockIdx.y*96+57)*m*160]):0.f;
float t59=q<10?__half2float(X[pos+(blockIdx.y*96+58)*m*160]):0.f;
float t60=q<10?__half2float(X[pos+(blockIdx.y*96+59)*m*160]):0.f;
float t61=q<10?__half2float(X[pos+(blockIdx.y*96+60)*m*160]):0.f;
float t62=q<10?__half2float(X[pos+(blockIdx.y*96+61)*m*160]):0.f;
float t63=q<10?__half2float(X[pos+(blockIdx.y*96+62)*m*160]):0.f;
float t64=q<10?__half2float(X[pos+(blockIdx.y*96+63)*m*160]):0.f;
float t65=q<10?__half2float(X[pos+(blockIdx.y*96+64)*m*160]):0.f;
float t66=q<10?__half2float(X[pos+(blockIdx.y*96+65)*m*160]):0.f;
float t67=q<10?__half2float(X[pos+(blockIdx.y*96+66)*m*160]):0.f;
float t68=q<10?__half2float(X[pos+(blockIdx.y*96+67)*m*160]):0.f;
float t69=q<10?__half2float(X[pos+(blockIdx.y*96+68)*m*160]):0.f;
float t70=q<10?__half2float(X[pos+(blockIdx.y*96+69)*m*160]):0.f;
float t71=q<10?__half2float(X[pos+(blockIdx.y*96+70)*m*160]):0.f;
float t72=q<10?__half2float(X[pos+(blockIdx.y*96+71)*m*160]):0.f;
float t73=q<10?__half2float(X[pos+(blockIdx.y*96+72)*m*160]):0.f;
float t74=q<10?__half2float(X[pos+(blockIdx.y*96+73)*m*160]):0.f;
float t75=q<10?__half2float(X[pos+(blockIdx.y*96+74)*m*160]):0.f;
float t76=q<10?__half2float(X[pos+(blockIdx.y*96+75)*m*160]):0.f;
float t77=q<10?__half2float(X[pos+(blockIdx.y*96+76)*m*160]):0.f;
float t78=q<10?__half2float(X[pos+(blockIdx.y*96+77)*m*160]):0.f;
float t79=q<10?__half2float(X[pos+(blockIdx.y*96+78)*m*160]):0.f;
float t80=q<10?__half2float(X[pos+(blockIdx.y*96+79)*m*160]):0.f;
float t81=q<10?__half2float(X[pos+(blockIdx.y*96+80)*m*160]):0.f;
float t82=q<10?__half2float(X[pos+(blockIdx.y*96+81)*m*160]):0.f;
float t83=q<10?__half2float(X[pos+(blockIdx.y*96+82)*m*160]):0.f;
float t84=q<10?__half2float(X[pos+(blockIdx.y*96+83)*m*160]):0.f;
float t85=q<10?__half2float(X[pos+(blockIdx.y*96+84)*m*160]):0.f;
float t86=q<10?__half2float(X[pos+(blockIdx.y*96+85)*m*160]):0.f;
float t87=q<10?__half2float(X[pos+(blockIdx.y*96+86)*m*160]):0.f;
float t88=q<10?__half2float(X[pos+(blockIdx.y*96+87)*m*160]):0.f;
float t89=q<10?__half2float(X[pos+(blockIdx.y*96+88)*m*160]):0.f;
float t90=q<10?__half2float(X[pos+(blockIdx.y*96+89)*m*160]):0.f;
float t91=q<10?__half2float(X[pos+(blockIdx.y*96+90)*m*160]):0.f;
float t92=q<10?__half2float(X[pos+(blockIdx.y*96+91)*m*160]):0.f;
float t93=q<10?__half2float(X[pos+(blockIdx.y*96+92)*m*160]):0.f;
float t94=q<10?__half2float(X[pos+(blockIdx.y*96+93)*m*160]):0.f;
float t95=q<10?__half2float(X[pos+(blockIdx.y*96+94)*m*160]):0.f;
float t96=q<10?__half2float(X[pos+(blockIdx.y*96+95)*m*160]):0.f;
float t97=t12+t55;
float t98=t97+t10;
float t99=t80+-t98;
float t100=-t93+-t76;
float t101=t100+-t28;
float t102=t101+t27;
float t103=t102+t25;
float t104=t103+-t99;
float t105=t36+t28;
float t106=t64+t93;
float t107=t6+t99;
float t108=t107+t105;
float t109=t49+t108;
float t110=t88+t108;
float t111=t22+t39;
float t112=t111+-t10;
float t113=t112+t105;
float t114=t19+t25;
float t115=t35+t89;
float t116=t115+t40;
float t117=t116+t3;
float t118=t117+t98;
float t119=t118+t114;
float t120=t26+t85;
float t121=t120+t119;
float t122=t48+t27;
float t123=t122+t119;
float t124=t53+t5;
float t125=t124+t106;
float t126=t87+t125;
float t127=t82+t125;
float t128=t47+t76;
float t129=t69+t123;
float t130=t44+t123;
float t131=t56+t130;
float t132=t32+-t131;
float t133=t51+t131;
float t134=t37+-t114;
float t135=t61+-t3;
float t136=t16+t67;
float t137=t136+t42;
float t138=t137+-t5;
float t139=t14+-t54;
float t140=t139+-t106;
float t141=t140+t138;
float t142=t1+t60;
float t143=t142+t5;
float t144=t143+t133;
float t145=t62+t30;
float t146=t145+t104;
float t147=t146+t138;
float t148=t50+t134;
float t149=t71+t91;
float t150=t58+-t65;
float t151=t150+t104;
float t152=t75+t151;
float t153=t78+t81;
float t154=t153+t91;
float t155=t154+t65;
float t156=t155+t42;
float t157=t156+t30;
float t158=t157+t133;
float t159=t8+t92;
float t160=t159+-t40;
float t161=t160+t130;
float t162=t161+-t158;
float t163=t57+t158;
float t164=t43+t96;
float t165=t164+t7;
float t166=t165+t152;
float t167=t45+t83;
float t168=t167+t59;
float t169=t168+t29;
float t170=t169+-t4;
float t171=t170+t126;
float t172=t38+t86;
float t173=t172+t63;
float t174=t173+t41;
float t175=t174+t21;
float t176=t175+t127;
float t177=t20+t72;
float t178=t177+t84;
float t179=t178+-t66;
float t180=t179+t109;
float t181=t180+t171;
float t182=t31+t79;
float t183=t182+t74;
float t184=t183+t11;
float t185=t184+-t148;
float t186=t185+t181;
float t187=t73+t90;
float t188=t187+t52;
float t189=t188+t9;
float t190=t189+t110;
float t191=t190+t128;
float t192=t191+t147;
float t193=t192+t176;
float t194=t141+-t149;
float t195=t194+t176;
float t196=t23+t95;
float t197=t196+t83;
float t198=t197+t68;
float t199=t198+t11;
float t200=t199+t109;
float t201=t200+t166;
float t202=t17+-t41;
float t203=t202+t24;
float t204=t203+-t110;
float t205=t204+t132;
float t206=t205+t144;
float t207=t206+-t166;
float t208=t79+t163;
float t209=t34+-t29;
float t210=t209+-t113;
float t211=t210+-t149;
float t212=t211+-t162;
float t213=t13+t66;
float t214=t213+t4;
float t215=t214+t121;
float t216=t215+t148;
float t217=t15+t90;
float t218=t217+t21;
float t219=t218+-t7;
float t220=t219+t132;
float t221=t220+-t134;
float t222=t94+t181;
float t223=t113+-t135;
float t224=t223+t171;
float t225=t18+t68;
float t226=t225+-t121;
float t227=t226+-t126;
float t228=t227+t129;
float t229=t228+t186;
float t230=t2+t77;
float t231=t230+-t96;
float t232=t231+-t94;
float t233=t232+t52;
float t234=t233+t24;
float t235=t234+t127;
float t236=t235+-t186;
float t237=t147+-t163;
float t238=t33+-t128;
float t239=t238+t135;
float t240=t239+t141;
float t241=t240+t162;
float t242=-t70+-t84;
float t243=t242+-t74;
float t244=t243+-t59;
float t245=t244+-t129;
float t246=t245+t151;
float t247=-t46+t63;
float t248=t247+t9;
float t249=t248+t144;
float t250=t249+-t152;
f[0]=t193;
f[1]=t195;
f[2]=t201;
f[3]=t207;
f[4]=t208;
f[5]=t212;
f[6]=t216;
f[7]=t221;
f[8]=t222;
f[9]=t224;
f[10]=t229;
f[11]=t236;
f[12]=t237;
f[13]=t241;
f[14]=t246;
f[15]=t250;
}
    #pragma unroll
    for(int i=0;i<16;i++){
        float v=basis<1>(f[i],row,col);
        if(q<10)Y[blockIdx.y*m*2560+base+(i/4)*4*160+(i%4)*40]=v;
    }
}

__global__ void map6(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*16+row)*448+14*col+q;
    int pos=(row*m+r)*56+14*col+q;
    float f[32];

    #pragma unroll
    for(int i=0;i<32;i++)f[i]=basis<0>(q<14?X[blockIdx.y*m*7168+base+(i/8)*4*448+(i%8)*56]:0.f,row,col);
    if(q<14)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=f[24];
float t26=f[25];
float t27=f[26];
float t28=f[27];
float t29=f[28];
float t30=f[29];
float t31=f[30];
float t32=f[31];
float t33=-t28+-t12;
float t34=t4+t33;
float t35=-t16+t11;
float t36=t31+-t7;
float t37=-t20+t34;
float t38=t19+t17;
float t39=t28+t25;
float t40=t12+-t25;
float t41=t21+t13;
float t42=t18+t17;
float t43=-t37+t42;
float t44=t9+t10;
float t45=t25+t44;
float t46=-t31+t30;
float t47=t3+-t8;
float t48=t14+t35;
float t49=-t15+t48;
float t50=t46+-t35;
float t51=t49+t50;
float t52=t24+-t22;
float t53=t37+t38;
float t54=t4+t43;
float t55=t15+t36;
float t56=t29+t41;
float t57=-t29+t39;
float t58=t1+t40;
float t59=-t10+t17;
float t60=-t1+t45;
float t61=t59+t60;
float t62=t11+-t17;
float t63=-t13+t58;
float t64=-t17+t48;
float t65=t61+t62;
float t66=-t24+t19;
float t67=-t32+t35;
float t68=t30+-t35;
float t69=t66+t67;
float t70=t27+-t47;
float t71=t69+t70;
float t72=-t26+-t47;
float t73=t66+-t68;
float t74=-t71+t72;
float t75=t57+-t47;
float t76=-t23+t22;
float t77=-t7+-t51;
float t78=-t76+t77;
float t79=t6+t78;
float t80=t2+t47;
float t81=t79+t80;
float t82=t8+-t79;
float t83=t5+-t4;
float t84=t83+-t1;
float t85=-t76+t82;
float t86=t32+t16;
float t87=t86+-t85;
float t88=t87+t52;
float t89=-t26+t2;
float t90=t89+-t60;
float t91=t90+-t43;
float t92=-t5+t56;
float t93=-t52+t38;
float t94=t21+t12;
float t95=t81+t76;
float t96=t61+t63;
float t97=t61+t64;
float t98=-t21+t20;
float t99=-t23+-t55;
float t100=t91+t92;
float t101=t88+-t55;
float t102=t13+-t12;
float t103=t1+t65;
float t104=-t23+-t88;
float t105=t71+-t73;
float t106=-t5+t91;
float t107=-t4+t53;
float t108=-t2+t84;
float t109=-t28+t54;
float t110=-t13+t40;
float t111=-t76+-t51;
float t112=-t66+t50;
float t113=t71+-t75;
float t114=-t15+t14;
float t115=t114+-t85;
float t116=t18+t10;
float t117=t116+-t81;
float t118=t117+-t74;
float t119=t66+t74;
float t120=-t8+t65;
float t121=t120+t53;
float t122=t121+t70;
float t123=t7+t46;
float t124=-t21+t33;
float t125=-t84+-t47;
float t126=-t21+t34;
Y[pos+(blockIdx.y*96+0)*m*224]=t47;
Y[pos+(blockIdx.y*96+1)*m*224]=t93;
Y[pos+(blockIdx.y*96+2)*m*224]=t94;
Y[pos+(blockIdx.y*96+3)*m*224]=-t62;
Y[pos+(blockIdx.y*96+4)*m*224]=t33;
Y[pos+(blockIdx.y*96+5)*m*224]=t95;
Y[pos+(blockIdx.y*96+6)*m*224]=t63;
Y[pos+(blockIdx.y*96+7)*m*224]=t44;
Y[pos+(blockIdx.y*96+8)*m*224]=-t72;
Y[pos+(blockIdx.y*96+9)*m*224]=t11;
Y[pos+(blockIdx.y*96+10)*m*224]=-t78;
Y[pos+(blockIdx.y*96+11)*m*224]=-t21;
Y[pos+(blockIdx.y*96+12)*m*224]=t96;
Y[pos+(blockIdx.y*96+13)*m*224]=t46;
Y[pos+(blockIdx.y*96+14)*m*224]=t97;
Y[pos+(blockIdx.y*96+15)*m*224]=-t27;
Y[pos+(blockIdx.y*96+16)*m*224]=-t6;
Y[pos+(blockIdx.y*96+17)*m*224]=t98;
Y[pos+(blockIdx.y*96+18)*m*224]=t68;
Y[pos+(blockIdx.y*96+19)*m*224]=t23;
Y[pos+(blockIdx.y*96+20)*m*224]=t65;
Y[pos+(blockIdx.y*96+21)*m*224]=t12;
Y[pos+(blockIdx.y*96+22)*m*224]=-t79;
Y[pos+(blockIdx.y*96+23)*m*224]=t34;
Y[pos+(blockIdx.y*96+24)*m*224]=t77;
Y[pos+(blockIdx.y*96+25)*m*224]=-t17;
Y[pos+(blockIdx.y*96+26)*m*224]=t51;
Y[pos+(blockIdx.y*96+27)*m*224]=t67;
Y[pos+(blockIdx.y*96+28)*m*224]=t88;
Y[pos+(blockIdx.y*96+29)*m*224]=t45;
Y[pos+(blockIdx.y*96+30)*m*224]=t99;
Y[pos+(blockIdx.y*96+31)*m*224]=t58;
Y[pos+(blockIdx.y*96+32)*m*224]=t100;
Y[pos+(blockIdx.y*96+33)*m*224]=t101;
Y[pos+(blockIdx.y*96+34)*m*224]=-t35;
Y[pos+(blockIdx.y*96+35)*m*224]=t85;
Y[pos+(blockIdx.y*96+36)*m*224]=t48;
Y[pos+(blockIdx.y*96+37)*m*224]=t5;
Y[pos+(blockIdx.y*96+38)*m*224]=-t52;
Y[pos+(blockIdx.y*96+39)*m*224]=t102;
Y[pos+(blockIdx.y*96+40)*m*224]=-t8;
Y[pos+(blockIdx.y*96+41)*m*224]=t103;
Y[pos+(blockIdx.y*96+42)*m*224]=-t92;
Y[pos+(blockIdx.y*96+43)*m*224]=-t46;
Y[pos+(blockIdx.y*96+44)*m*224]=t104;
Y[pos+(blockIdx.y*96+45)*m*224]=t105;
Y[pos+(blockIdx.y*96+46)*m*224]=t106;
Y[pos+(blockIdx.y*96+47)*m*224]=-t50;
Y[pos+(blockIdx.y*96+48)*m*224]=-t81;
Y[pos+(blockIdx.y*96+49)*m*224]=-t64;
Y[pos+(blockIdx.y*96+50)*m*224]=t40;
Y[pos+(blockIdx.y*96+51)*m*224]=t43;
Y[pos+(blockIdx.y*96+52)*m*224]=t107;
Y[pos+(blockIdx.y*96+53)*m*224]=t108;
Y[pos+(blockIdx.y*96+54)*m*224]=t10;
Y[pos+(blockIdx.y*96+55)*m*224]=t12;
Y[pos+(blockIdx.y*96+56)*m*224]=-t30;
Y[pos+(blockIdx.y*96+57)*m*224]=-t57;
Y[pos+(blockIdx.y*96+58)*m*224]=-t69;
Y[pos+(blockIdx.y*96+59)*m*224]=t39;
Y[pos+(blockIdx.y*96+60)*m*224]=t109;
Y[pos+(blockIdx.y*96+61)*m*224]=t26;
Y[pos+(blockIdx.y*96+62)*m*224]=t70;
Y[pos+(blockIdx.y*96+63)*m*224]=t54;
Y[pos+(blockIdx.y*96+64)*m*224]=t110;
Y[pos+(blockIdx.y*96+65)*m*224]=-t59;
Y[pos+(blockIdx.y*96+66)*m*224]=t7;
Y[pos+(blockIdx.y*96+67)*m*224]=t111;
Y[pos+(blockIdx.y*96+68)*m*224]=t112;
Y[pos+(blockIdx.y*96+69)*m*224]=t113;
Y[pos+(blockIdx.y*96+70)*m*224]=t115;
Y[pos+(blockIdx.y*96+71)*m*224]=t118;
Y[pos+(blockIdx.y*96+72)*m*224]=t91;
Y[pos+(blockIdx.y*96+73)*m*224]=t73;
Y[pos+(blockIdx.y*96+74)*m*224]=t75;
Y[pos+(blockIdx.y*96+75)*m*224]=t56;
Y[pos+(blockIdx.y*96+76)*m*224]=t37;
Y[pos+(blockIdx.y*96+77)*m*224]=-t36;
Y[pos+(blockIdx.y*96+78)*m*224]=t55;
Y[pos+(blockIdx.y*96+79)*m*224]=t119;
Y[pos+(blockIdx.y*96+80)*m*224]=-t25;
Y[pos+(blockIdx.y*96+81)*m*224]=t53;
Y[pos+(blockIdx.y*96+82)*m*224]=-t82;
Y[pos+(blockIdx.y*96+83)*m*224]=-t74;
Y[pos+(blockIdx.y*96+84)*m*224]=-t49;
Y[pos+(blockIdx.y*96+85)*m*224]=t122;
Y[pos+(blockIdx.y*96+86)*m*224]=t38;
Y[pos+(blockIdx.y*96+87)*m*224]=-t80;
Y[pos+(blockIdx.y*96+88)*m*224]=-t41;
Y[pos+(blockIdx.y*96+89)*m*224]=-t60;
Y[pos+(blockIdx.y*96+90)*m*224]=t123;
Y[pos+(blockIdx.y*96+91)*m*224]=t32;
Y[pos+(blockIdx.y*96+92)*m*224]=t124;
Y[pos+(blockIdx.y*96+93)*m*224]=t42;
Y[pos+(blockIdx.y*96+94)*m*224]=t125;
Y[pos+(blockIdx.y*96+95)*m*224]=t126;
}}

__global__ void map7(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*16+row)*160+10*col+q;
    int pos=(row*m+r)*40+10*col+q;
    float f[16];
{
float t1=q<10?__half2float(X[pos+(blockIdx.y*96+0)*m*160]):0.f;
float t2=q<10?__half2float(X[pos+(blockIdx.y*96+1)*m*160]):0.f;
float t3=q<10?__half2float(X[pos+(blockIdx.y*96+2)*m*160]):0.f;
float t4=q<10?__half2float(X[pos+(blockIdx.y*96+3)*m*160]):0.f;
float t5=q<10?__half2float(X[pos+(blockIdx.y*96+4)*m*160]):0.f;
float t6=q<10?__half2float(X[pos+(blockIdx.y*96+5)*m*160]):0.f;
float t7=q<10?__half2float(X[pos+(blockIdx.y*96+6)*m*160]):0.f;
float t8=q<10?__half2float(X[pos+(blockIdx.y*96+7)*m*160]):0.f;
float t9=q<10?__half2float(X[pos+(blockIdx.y*96+8)*m*160]):0.f;
float t10=q<10?__half2float(X[pos+(blockIdx.y*96+9)*m*160]):0.f;
float t11=q<10?__half2float(X[pos+(blockIdx.y*96+10)*m*160]):0.f;
float t12=q<10?__half2float(X[pos+(blockIdx.y*96+11)*m*160]):0.f;
float t13=q<10?__half2float(X[pos+(blockIdx.y*96+12)*m*160]):0.f;
float t14=q<10?__half2float(X[pos+(blockIdx.y*96+13)*m*160]):0.f;
float t15=q<10?__half2float(X[pos+(blockIdx.y*96+14)*m*160]):0.f;
float t16=q<10?__half2float(X[pos+(blockIdx.y*96+15)*m*160]):0.f;
float t17=q<10?__half2float(X[pos+(blockIdx.y*96+16)*m*160]):0.f;
float t18=q<10?__half2float(X[pos+(blockIdx.y*96+17)*m*160]):0.f;
float t19=q<10?__half2float(X[pos+(blockIdx.y*96+18)*m*160]):0.f;
float t20=q<10?__half2float(X[pos+(blockIdx.y*96+19)*m*160]):0.f;
float t21=q<10?__half2float(X[pos+(blockIdx.y*96+20)*m*160]):0.f;
float t22=q<10?__half2float(X[pos+(blockIdx.y*96+21)*m*160]):0.f;
float t23=q<10?__half2float(X[pos+(blockIdx.y*96+22)*m*160]):0.f;
float t24=q<10?__half2float(X[pos+(blockIdx.y*96+23)*m*160]):0.f;
float t25=q<10?__half2float(X[pos+(blockIdx.y*96+24)*m*160]):0.f;
float t26=q<10?__half2float(X[pos+(blockIdx.y*96+25)*m*160]):0.f;
float t27=q<10?__half2float(X[pos+(blockIdx.y*96+26)*m*160]):0.f;
float t28=q<10?__half2float(X[pos+(blockIdx.y*96+27)*m*160]):0.f;
float t29=q<10?__half2float(X[pos+(blockIdx.y*96+28)*m*160]):0.f;
float t30=q<10?__half2float(X[pos+(blockIdx.y*96+29)*m*160]):0.f;
float t31=q<10?__half2float(X[pos+(blockIdx.y*96+30)*m*160]):0.f;
float t32=q<10?__half2float(X[pos+(blockIdx.y*96+31)*m*160]):0.f;
float t33=q<10?__half2float(X[pos+(blockIdx.y*96+32)*m*160]):0.f;
float t34=q<10?__half2float(X[pos+(blockIdx.y*96+33)*m*160]):0.f;
float t35=q<10?__half2float(X[pos+(blockIdx.y*96+34)*m*160]):0.f;
float t36=q<10?__half2float(X[pos+(blockIdx.y*96+35)*m*160]):0.f;
float t37=q<10?__half2float(X[pos+(blockIdx.y*96+36)*m*160]):0.f;
float t38=q<10?__half2float(X[pos+(blockIdx.y*96+37)*m*160]):0.f;
float t39=q<10?__half2float(X[pos+(blockIdx.y*96+38)*m*160]):0.f;
float t40=q<10?__half2float(X[pos+(blockIdx.y*96+39)*m*160]):0.f;
float t41=q<10?__half2float(X[pos+(blockIdx.y*96+40)*m*160]):0.f;
float t42=q<10?__half2float(X[pos+(blockIdx.y*96+41)*m*160]):0.f;
float t43=q<10?__half2float(X[pos+(blockIdx.y*96+42)*m*160]):0.f;
float t44=q<10?__half2float(X[pos+(blockIdx.y*96+43)*m*160]):0.f;
float t45=q<10?__half2float(X[pos+(blockIdx.y*96+44)*m*160]):0.f;
float t46=q<10?__half2float(X[pos+(blockIdx.y*96+45)*m*160]):0.f;
float t47=q<10?__half2float(X[pos+(blockIdx.y*96+46)*m*160]):0.f;
float t48=q<10?__half2float(X[pos+(blockIdx.y*96+47)*m*160]):0.f;
float t49=q<10?__half2float(X[pos+(blockIdx.y*96+48)*m*160]):0.f;
float t50=q<10?__half2float(X[pos+(blockIdx.y*96+49)*m*160]):0.f;
float t51=q<10?__half2float(X[pos+(blockIdx.y*96+50)*m*160]):0.f;
float t52=q<10?__half2float(X[pos+(blockIdx.y*96+51)*m*160]):0.f;
float t53=q<10?__half2float(X[pos+(blockIdx.y*96+52)*m*160]):0.f;
float t54=q<10?__half2float(X[pos+(blockIdx.y*96+53)*m*160]):0.f;
float t55=q<10?__half2float(X[pos+(blockIdx.y*96+54)*m*160]):0.f;
float t56=q<10?__half2float(X[pos+(blockIdx.y*96+55)*m*160]):0.f;
float t57=q<10?__half2float(X[pos+(blockIdx.y*96+56)*m*160]):0.f;
float t58=q<10?__half2float(X[pos+(blockIdx.y*96+57)*m*160]):0.f;
float t59=q<10?__half2float(X[pos+(blockIdx.y*96+58)*m*160]):0.f;
float t60=q<10?__half2float(X[pos+(blockIdx.y*96+59)*m*160]):0.f;
float t61=q<10?__half2float(X[pos+(blockIdx.y*96+60)*m*160]):0.f;
float t62=q<10?__half2float(X[pos+(blockIdx.y*96+61)*m*160]):0.f;
float t63=q<10?__half2float(X[pos+(blockIdx.y*96+62)*m*160]):0.f;
float t64=q<10?__half2float(X[pos+(blockIdx.y*96+63)*m*160]):0.f;
float t65=q<10?__half2float(X[pos+(blockIdx.y*96+64)*m*160]):0.f;
float t66=q<10?__half2float(X[pos+(blockIdx.y*96+65)*m*160]):0.f;
float t67=q<10?__half2float(X[pos+(blockIdx.y*96+66)*m*160]):0.f;
float t68=q<10?__half2float(X[pos+(blockIdx.y*96+67)*m*160]):0.f;
float t69=q<10?__half2float(X[pos+(blockIdx.y*96+68)*m*160]):0.f;
float t70=q<10?__half2float(X[pos+(blockIdx.y*96+69)*m*160]):0.f;
float t71=q<10?__half2float(X[pos+(blockIdx.y*96+70)*m*160]):0.f;
float t72=q<10?__half2float(X[pos+(blockIdx.y*96+71)*m*160]):0.f;
float t73=q<10?__half2float(X[pos+(blockIdx.y*96+72)*m*160]):0.f;
float t74=q<10?__half2float(X[pos+(blockIdx.y*96+73)*m*160]):0.f;
float t75=q<10?__half2float(X[pos+(blockIdx.y*96+74)*m*160]):0.f;
float t76=q<10?__half2float(X[pos+(blockIdx.y*96+75)*m*160]):0.f;
float t77=q<10?__half2float(X[pos+(blockIdx.y*96+76)*m*160]):0.f;
float t78=q<10?__half2float(X[pos+(blockIdx.y*96+77)*m*160]):0.f;
float t79=q<10?__half2float(X[pos+(blockIdx.y*96+78)*m*160]):0.f;
float t80=q<10?__half2float(X[pos+(blockIdx.y*96+79)*m*160]):0.f;
float t81=q<10?__half2float(X[pos+(blockIdx.y*96+80)*m*160]):0.f;
float t82=q<10?__half2float(X[pos+(blockIdx.y*96+81)*m*160]):0.f;
float t83=q<10?__half2float(X[pos+(blockIdx.y*96+82)*m*160]):0.f;
float t84=q<10?__half2float(X[pos+(blockIdx.y*96+83)*m*160]):0.f;
float t85=q<10?__half2float(X[pos+(blockIdx.y*96+84)*m*160]):0.f;
float t86=q<10?__half2float(X[pos+(blockIdx.y*96+85)*m*160]):0.f;
float t87=q<10?__half2float(X[pos+(blockIdx.y*96+86)*m*160]):0.f;
float t88=q<10?__half2float(X[pos+(blockIdx.y*96+87)*m*160]):0.f;
float t89=q<10?__half2float(X[pos+(blockIdx.y*96+88)*m*160]):0.f;
float t90=q<10?__half2float(X[pos+(blockIdx.y*96+89)*m*160]):0.f;
float t91=q<10?__half2float(X[pos+(blockIdx.y*96+90)*m*160]):0.f;
float t92=q<10?__half2float(X[pos+(blockIdx.y*96+91)*m*160]):0.f;
float t93=q<10?__half2float(X[pos+(blockIdx.y*96+92)*m*160]):0.f;
float t94=q<10?__half2float(X[pos+(blockIdx.y*96+93)*m*160]):0.f;
float t95=q<10?__half2float(X[pos+(blockIdx.y*96+94)*m*160]):0.f;
float t96=q<10?__half2float(X[pos+(blockIdx.y*96+95)*m*160]):0.f;
float t97=t12+t55;
float t98=t97+t10;
float t99=t80+-t98;
float t100=-t93+-t76;
float t101=t100+-t28;
float t102=t101+t27;
float t103=t102+t25;
float t104=t103+-t99;
float t105=t36+t28;
float t106=t64+t93;
float t107=t6+t99;
float t108=t107+t105;
float t109=t49+t108;
float t110=t88+t108;
float t111=t22+t39;
float t112=t111+-t10;
float t113=t112+t105;
float t114=t19+t25;
float t115=t35+t89;
float t116=t115+t40;
float t117=t116+t3;
float t118=t117+t98;
float t119=t118+t114;
float t120=t26+t85;
float t121=t120+t119;
float t122=t48+t27;
float t123=t122+t119;
float t124=t53+t5;
float t125=t124+t106;
float t126=t87+t125;
float t127=t82+t125;
float t128=t47+t76;
float t129=t69+t123;
float t130=t44+t123;
float t131=t56+t130;
float t132=t32+-t131;
float t133=t51+t131;
float t134=t37+-t114;
float t135=t61+-t3;
float t136=t16+t67;
float t137=t136+t42;
float t138=t137+-t5;
float t139=t14+-t54;
float t140=t139+-t106;
float t141=t140+t138;
float t142=t1+t60;
float t143=t142+t5;
float t144=t143+t133;
float t145=t62+t30;
float t146=t145+t104;
float t147=t146+t138;
float t148=t50+t134;
float t149=t71+t91;
float t150=t58+-t65;
float t151=t150+t104;
float t152=t75+t151;
float t153=t78+t81;
float t154=t153+t91;
float t155=t154+t65;
float t156=t155+t42;
float t157=t156+t30;
float t158=t157+t133;
float t159=t8+t92;
float t160=t159+-t40;
float t161=t160+t130;
float t162=t161+-t158;
float t163=t57+t158;
float t164=t43+t96;
float t165=t164+t7;
float t166=t165+t152;
float t167=t45+t83;
float t168=t167+t59;
float t169=t168+t29;
float t170=t169+-t4;
float t171=t170+t126;
float t172=t38+t86;
float t173=t172+t63;
float t174=t173+t41;
float t175=t174+t21;
float t176=t175+t127;
float t177=t20+t72;
float t178=t177+t84;
float t179=t178+-t66;
float t180=t179+t109;
float t181=t180+t171;
float t182=t31+t79;
float t183=t182+t74;
float t184=t183+t11;
float t185=t184+-t148;
float t186=t185+t181;
float t187=t73+t90;
float t188=t187+t52;
float t189=t188+t9;
float t190=t189+t110;
float t191=t190+t128;
float t192=t191+t147;
float t193=t192+t176;
float t194=t141+-t149;
float t195=t194+t176;
float t196=t23+t95;
float t197=t196+t83;
float t198=t197+t68;
float t199=t198+t11;
float t200=t199+t109;
float t201=t200+t166;
float t202=t17+-t41;
float t203=t202+t24;
float t204=t203+-t110;
float t205=t204+t132;
float t206=t205+t144;
float t207=t206+-t166;
float t208=t79+t163;
float t209=t34+-t29;
float t210=t209+-t113;
float t211=t210+-t149;
float t212=t211+-t162;
float t213=t13+t66;
float t214=t213+t4;
float t215=t214+t121;
float t216=t215+t148;
float t217=t15+t90;
float t218=t217+t21;
float t219=t218+-t7;
float t220=t219+t132;
float t221=t220+-t134;
float t222=t94+t181;
float t223=t113+-t135;
float t224=t223+t171;
float t225=t18+t68;
float t226=t225+-t121;
float t227=t226+-t126;
float t228=t227+t129;
float t229=t228+t186;
float t230=t2+t77;
float t231=t230+-t96;
float t232=t231+-t94;
float t233=t232+t52;
float t234=t233+t24;
float t235=t234+t127;
float t236=t235+-t186;
float t237=t147+-t163;
float t238=t33+-t128;
float t239=t238+t135;
float t240=t239+t141;
float t241=t240+t162;
float t242=-t70+-t84;
float t243=t242+-t74;
float t244=t243+-t59;
float t245=t244+-t129;
float t246=t245+t151;
float t247=-t46+t63;
float t248=t247+t9;
float t249=t248+t144;
float t250=t249+-t152;
f[0]=t193;
f[1]=t195;
f[2]=t201;
f[3]=t207;
f[4]=t208;
f[5]=t212;
f[6]=t216;
f[7]=t221;
f[8]=t222;
f[9]=t224;
f[10]=t229;
f[11]=t236;
f[12]=t237;
f[13]=t241;
f[14]=t246;
f[15]=t250;
}
    #pragma unroll
    for(int i=0;i<16;i++){
        float v=basis<1>(f[i],row,col);
        if(q<10)Y[blockIdx.y*m*2560+base+(i/4)*4*160+(i%4)*40]=v;
    }
}

__global__ void map8(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%4*8+tid%8,row=tid/128%4,r=tid/512;
    int base=(r*16+row)*896+28*col+q;
    int pos=(row*m+r)*112+28*col+q;
    float f[32];

    #pragma unroll
    for(int i=0;i<32;i++)f[i]=basis<0>(q<28?X[blockIdx.y*m*14336+base+(i/8)*4*896+(i%8)*112]:0.f,row,col);
    if(q<28)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=f[24];
float t26=f[25];
float t27=f[26];
float t28=f[27];
float t29=f[28];
float t30=f[29];
float t31=f[30];
float t32=f[31];
float t33=-t28+-t12;
float t34=t4+t33;
float t35=-t16+t11;
float t36=t31+-t7;
float t37=-t20+t34;
float t38=t19+t17;
float t39=t28+t25;
float t40=t12+-t25;
float t41=t21+t13;
float t42=t18+t17;
float t43=-t37+t42;
float t44=t9+t10;
float t45=t25+t44;
float t46=-t31+t30;
float t47=t3+-t8;
float t48=t14+t35;
float t49=-t15+t48;
float t50=t46+-t35;
float t51=t49+t50;
float t52=t24+-t22;
float t53=t37+t38;
float t54=t4+t43;
float t55=t15+t36;
float t56=t29+t41;
float t57=-t29+t39;
float t58=t1+t40;
float t59=-t10+t17;
float t60=-t1+t45;
float t61=t59+t60;
float t62=t11+-t17;
float t63=-t13+t58;
float t64=-t17+t48;
float t65=t61+t62;
float t66=-t24+t19;
float t67=-t32+t35;
float t68=t30+-t35;
float t69=t66+t67;
float t70=t27+-t47;
float t71=t69+t70;
float t72=-t26+-t47;
float t73=t66+-t68;
float t74=-t71+t72;
float t75=t57+-t47;
float t76=-t23+t22;
float t77=-t7+-t51;
float t78=-t76+t77;
float t79=t6+t78;
float t80=t2+t47;
float t81=t79+t80;
float t82=t8+-t79;
float t83=t5+-t4;
float t84=t83+-t1;
float t85=-t76+t82;
float t86=t32+t16;
float t87=t86+-t85;
float t88=t87+t52;
float t89=-t26+t2;
float t90=t89+-t60;
float t91=t90+-t43;
float t92=-t5+t56;
float t93=-t52+t38;
float t94=t21+t12;
float t95=t81+t76;
float t96=t61+t63;
float t97=t61+t64;
float t98=-t21+t20;
float t99=-t23+-t55;
float t100=t91+t92;
float t101=t88+-t55;
float t102=t13+-t12;
float t103=t1+t65;
float t104=-t23+-t88;
float t105=t71+-t73;
float t106=-t5+t91;
float t107=-t4+t53;
float t108=-t2+t84;
float t109=-t28+t54;
float t110=-t13+t40;
float t111=-t76+-t51;
float t112=-t66+t50;
float t113=t71+-t75;
float t114=-t15+t14;
float t115=t114+-t85;
float t116=t18+t10;
float t117=t116+-t81;
float t118=t117+-t74;
float t119=t66+t74;
float t120=-t8+t65;
float t121=t120+t53;
float t122=t121+t70;
float t123=t7+t46;
float t124=-t21+t33;
float t125=-t84+-t47;
float t126=-t21+t34;
Y[pos+(blockIdx.y*96+0)*m*448]=t47;
Y[pos+(blockIdx.y*96+1)*m*448]=t93;
Y[pos+(blockIdx.y*96+2)*m*448]=t94;
Y[pos+(blockIdx.y*96+3)*m*448]=-t62;
Y[pos+(blockIdx.y*96+4)*m*448]=t33;
Y[pos+(blockIdx.y*96+5)*m*448]=t95;
Y[pos+(blockIdx.y*96+6)*m*448]=t63;
Y[pos+(blockIdx.y*96+7)*m*448]=t44;
Y[pos+(blockIdx.y*96+8)*m*448]=-t72;
Y[pos+(blockIdx.y*96+9)*m*448]=t11;
Y[pos+(blockIdx.y*96+10)*m*448]=-t78;
Y[pos+(blockIdx.y*96+11)*m*448]=-t21;
Y[pos+(blockIdx.y*96+12)*m*448]=t96;
Y[pos+(blockIdx.y*96+13)*m*448]=t46;
Y[pos+(blockIdx.y*96+14)*m*448]=t97;
Y[pos+(blockIdx.y*96+15)*m*448]=-t27;
Y[pos+(blockIdx.y*96+16)*m*448]=-t6;
Y[pos+(blockIdx.y*96+17)*m*448]=t98;
Y[pos+(blockIdx.y*96+18)*m*448]=t68;
Y[pos+(blockIdx.y*96+19)*m*448]=t23;
Y[pos+(blockIdx.y*96+20)*m*448]=t65;
Y[pos+(blockIdx.y*96+21)*m*448]=t12;
Y[pos+(blockIdx.y*96+22)*m*448]=-t79;
Y[pos+(blockIdx.y*96+23)*m*448]=t34;
Y[pos+(blockIdx.y*96+24)*m*448]=t77;
Y[pos+(blockIdx.y*96+25)*m*448]=-t17;
Y[pos+(blockIdx.y*96+26)*m*448]=t51;
Y[pos+(blockIdx.y*96+27)*m*448]=t67;
Y[pos+(blockIdx.y*96+28)*m*448]=t88;
Y[pos+(blockIdx.y*96+29)*m*448]=t45;
Y[pos+(blockIdx.y*96+30)*m*448]=t99;
Y[pos+(blockIdx.y*96+31)*m*448]=t58;
Y[pos+(blockIdx.y*96+32)*m*448]=t100;
Y[pos+(blockIdx.y*96+33)*m*448]=t101;
Y[pos+(blockIdx.y*96+34)*m*448]=-t35;
Y[pos+(blockIdx.y*96+35)*m*448]=t85;
Y[pos+(blockIdx.y*96+36)*m*448]=t48;
Y[pos+(blockIdx.y*96+37)*m*448]=t5;
Y[pos+(blockIdx.y*96+38)*m*448]=-t52;
Y[pos+(blockIdx.y*96+39)*m*448]=t102;
Y[pos+(blockIdx.y*96+40)*m*448]=-t8;
Y[pos+(blockIdx.y*96+41)*m*448]=t103;
Y[pos+(blockIdx.y*96+42)*m*448]=-t92;
Y[pos+(blockIdx.y*96+43)*m*448]=-t46;
Y[pos+(blockIdx.y*96+44)*m*448]=t104;
Y[pos+(blockIdx.y*96+45)*m*448]=t105;
Y[pos+(blockIdx.y*96+46)*m*448]=t106;
Y[pos+(blockIdx.y*96+47)*m*448]=-t50;
Y[pos+(blockIdx.y*96+48)*m*448]=-t81;
Y[pos+(blockIdx.y*96+49)*m*448]=-t64;
Y[pos+(blockIdx.y*96+50)*m*448]=t40;
Y[pos+(blockIdx.y*96+51)*m*448]=t43;
Y[pos+(blockIdx.y*96+52)*m*448]=t107;
Y[pos+(blockIdx.y*96+53)*m*448]=t108;
Y[pos+(blockIdx.y*96+54)*m*448]=t10;
Y[pos+(blockIdx.y*96+55)*m*448]=t12;
Y[pos+(blockIdx.y*96+56)*m*448]=-t30;
Y[pos+(blockIdx.y*96+57)*m*448]=-t57;
Y[pos+(blockIdx.y*96+58)*m*448]=-t69;
Y[pos+(blockIdx.y*96+59)*m*448]=t39;
Y[pos+(blockIdx.y*96+60)*m*448]=t109;
Y[pos+(blockIdx.y*96+61)*m*448]=t26;
Y[pos+(blockIdx.y*96+62)*m*448]=t70;
Y[pos+(blockIdx.y*96+63)*m*448]=t54;
Y[pos+(blockIdx.y*96+64)*m*448]=t110;
Y[pos+(blockIdx.y*96+65)*m*448]=-t59;
Y[pos+(blockIdx.y*96+66)*m*448]=t7;
Y[pos+(blockIdx.y*96+67)*m*448]=t111;
Y[pos+(blockIdx.y*96+68)*m*448]=t112;
Y[pos+(blockIdx.y*96+69)*m*448]=t113;
Y[pos+(blockIdx.y*96+70)*m*448]=t115;
Y[pos+(blockIdx.y*96+71)*m*448]=t118;
Y[pos+(blockIdx.y*96+72)*m*448]=t91;
Y[pos+(blockIdx.y*96+73)*m*448]=t73;
Y[pos+(blockIdx.y*96+74)*m*448]=t75;
Y[pos+(blockIdx.y*96+75)*m*448]=t56;
Y[pos+(blockIdx.y*96+76)*m*448]=t37;
Y[pos+(blockIdx.y*96+77)*m*448]=-t36;
Y[pos+(blockIdx.y*96+78)*m*448]=t55;
Y[pos+(blockIdx.y*96+79)*m*448]=t119;
Y[pos+(blockIdx.y*96+80)*m*448]=-t25;
Y[pos+(blockIdx.y*96+81)*m*448]=t53;
Y[pos+(blockIdx.y*96+82)*m*448]=-t82;
Y[pos+(blockIdx.y*96+83)*m*448]=-t74;
Y[pos+(blockIdx.y*96+84)*m*448]=-t49;
Y[pos+(blockIdx.y*96+85)*m*448]=t122;
Y[pos+(blockIdx.y*96+86)*m*448]=t38;
Y[pos+(blockIdx.y*96+87)*m*448]=-t80;
Y[pos+(blockIdx.y*96+88)*m*448]=-t41;
Y[pos+(blockIdx.y*96+89)*m*448]=-t60;
Y[pos+(blockIdx.y*96+90)*m*448]=t123;
Y[pos+(blockIdx.y*96+91)*m*448]=t32;
Y[pos+(blockIdx.y*96+92)*m*448]=t124;
Y[pos+(blockIdx.y*96+93)*m*448]=t42;
Y[pos+(blockIdx.y*96+94)*m*448]=t125;
Y[pos+(blockIdx.y*96+95)*m*448]=t126;
}}

__global__ void map9(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%3*8+tid%8,row=tid/96%4,r=tid/384;
    int base=(r*16+row)*352+22*col+q;
    int pos=(row*m+r)*88+22*col+q;
    float f[16];
{
float t1=q<22?__half2float(X[pos+(blockIdx.y*96+0)*m*352]):0.f;
float t2=q<22?__half2float(X[pos+(blockIdx.y*96+1)*m*352]):0.f;
float t3=q<22?__half2float(X[pos+(blockIdx.y*96+2)*m*352]):0.f;
float t4=q<22?__half2float(X[pos+(blockIdx.y*96+3)*m*352]):0.f;
float t5=q<22?__half2float(X[pos+(blockIdx.y*96+4)*m*352]):0.f;
float t6=q<22?__half2float(X[pos+(blockIdx.y*96+5)*m*352]):0.f;
float t7=q<22?__half2float(X[pos+(blockIdx.y*96+6)*m*352]):0.f;
float t8=q<22?__half2float(X[pos+(blockIdx.y*96+7)*m*352]):0.f;
float t9=q<22?__half2float(X[pos+(blockIdx.y*96+8)*m*352]):0.f;
float t10=q<22?__half2float(X[pos+(blockIdx.y*96+9)*m*352]):0.f;
float t11=q<22?__half2float(X[pos+(blockIdx.y*96+10)*m*352]):0.f;
float t12=q<22?__half2float(X[pos+(blockIdx.y*96+11)*m*352]):0.f;
float t13=q<22?__half2float(X[pos+(blockIdx.y*96+12)*m*352]):0.f;
float t14=q<22?__half2float(X[pos+(blockIdx.y*96+13)*m*352]):0.f;
float t15=q<22?__half2float(X[pos+(blockIdx.y*96+14)*m*352]):0.f;
float t16=q<22?__half2float(X[pos+(blockIdx.y*96+15)*m*352]):0.f;
float t17=q<22?__half2float(X[pos+(blockIdx.y*96+16)*m*352]):0.f;
float t18=q<22?__half2float(X[pos+(blockIdx.y*96+17)*m*352]):0.f;
float t19=q<22?__half2float(X[pos+(blockIdx.y*96+18)*m*352]):0.f;
float t20=q<22?__half2float(X[pos+(blockIdx.y*96+19)*m*352]):0.f;
float t21=q<22?__half2float(X[pos+(blockIdx.y*96+20)*m*352]):0.f;
float t22=q<22?__half2float(X[pos+(blockIdx.y*96+21)*m*352]):0.f;
float t23=q<22?__half2float(X[pos+(blockIdx.y*96+22)*m*352]):0.f;
float t24=q<22?__half2float(X[pos+(blockIdx.y*96+23)*m*352]):0.f;
float t25=q<22?__half2float(X[pos+(blockIdx.y*96+24)*m*352]):0.f;
float t26=q<22?__half2float(X[pos+(blockIdx.y*96+25)*m*352]):0.f;
float t27=q<22?__half2float(X[pos+(blockIdx.y*96+26)*m*352]):0.f;
float t28=q<22?__half2float(X[pos+(blockIdx.y*96+27)*m*352]):0.f;
float t29=q<22?__half2float(X[pos+(blockIdx.y*96+28)*m*352]):0.f;
float t30=q<22?__half2float(X[pos+(blockIdx.y*96+29)*m*352]):0.f;
float t31=q<22?__half2float(X[pos+(blockIdx.y*96+30)*m*352]):0.f;
float t32=q<22?__half2float(X[pos+(blockIdx.y*96+31)*m*352]):0.f;
float t33=q<22?__half2float(X[pos+(blockIdx.y*96+32)*m*352]):0.f;
float t34=q<22?__half2float(X[pos+(blockIdx.y*96+33)*m*352]):0.f;
float t35=q<22?__half2float(X[pos+(blockIdx.y*96+34)*m*352]):0.f;
float t36=q<22?__half2float(X[pos+(blockIdx.y*96+35)*m*352]):0.f;
float t37=q<22?__half2float(X[pos+(blockIdx.y*96+36)*m*352]):0.f;
float t38=q<22?__half2float(X[pos+(blockIdx.y*96+37)*m*352]):0.f;
float t39=q<22?__half2float(X[pos+(blockIdx.y*96+38)*m*352]):0.f;
float t40=q<22?__half2float(X[pos+(blockIdx.y*96+39)*m*352]):0.f;
float t41=q<22?__half2float(X[pos+(blockIdx.y*96+40)*m*352]):0.f;
float t42=q<22?__half2float(X[pos+(blockIdx.y*96+41)*m*352]):0.f;
float t43=q<22?__half2float(X[pos+(blockIdx.y*96+42)*m*352]):0.f;
float t44=q<22?__half2float(X[pos+(blockIdx.y*96+43)*m*352]):0.f;
float t45=q<22?__half2float(X[pos+(blockIdx.y*96+44)*m*352]):0.f;
float t46=q<22?__half2float(X[pos+(blockIdx.y*96+45)*m*352]):0.f;
float t47=q<22?__half2float(X[pos+(blockIdx.y*96+46)*m*352]):0.f;
float t48=q<22?__half2float(X[pos+(blockIdx.y*96+47)*m*352]):0.f;
float t49=q<22?__half2float(X[pos+(blockIdx.y*96+48)*m*352]):0.f;
float t50=q<22?__half2float(X[pos+(blockIdx.y*96+49)*m*352]):0.f;
float t51=q<22?__half2float(X[pos+(blockIdx.y*96+50)*m*352]):0.f;
float t52=q<22?__half2float(X[pos+(blockIdx.y*96+51)*m*352]):0.f;
float t53=q<22?__half2float(X[pos+(blockIdx.y*96+52)*m*352]):0.f;
float t54=q<22?__half2float(X[pos+(blockIdx.y*96+53)*m*352]):0.f;
float t55=q<22?__half2float(X[pos+(blockIdx.y*96+54)*m*352]):0.f;
float t56=q<22?__half2float(X[pos+(blockIdx.y*96+55)*m*352]):0.f;
float t57=q<22?__half2float(X[pos+(blockIdx.y*96+56)*m*352]):0.f;
float t58=q<22?__half2float(X[pos+(blockIdx.y*96+57)*m*352]):0.f;
float t59=q<22?__half2float(X[pos+(blockIdx.y*96+58)*m*352]):0.f;
float t60=q<22?__half2float(X[pos+(blockIdx.y*96+59)*m*352]):0.f;
float t61=q<22?__half2float(X[pos+(blockIdx.y*96+60)*m*352]):0.f;
float t62=q<22?__half2float(X[pos+(blockIdx.y*96+61)*m*352]):0.f;
float t63=q<22?__half2float(X[pos+(blockIdx.y*96+62)*m*352]):0.f;
float t64=q<22?__half2float(X[pos+(blockIdx.y*96+63)*m*352]):0.f;
float t65=q<22?__half2float(X[pos+(blockIdx.y*96+64)*m*352]):0.f;
float t66=q<22?__half2float(X[pos+(blockIdx.y*96+65)*m*352]):0.f;
float t67=q<22?__half2float(X[pos+(blockIdx.y*96+66)*m*352]):0.f;
float t68=q<22?__half2float(X[pos+(blockIdx.y*96+67)*m*352]):0.f;
float t69=q<22?__half2float(X[pos+(blockIdx.y*96+68)*m*352]):0.f;
float t70=q<22?__half2float(X[pos+(blockIdx.y*96+69)*m*352]):0.f;
float t71=q<22?__half2float(X[pos+(blockIdx.y*96+70)*m*352]):0.f;
float t72=q<22?__half2float(X[pos+(blockIdx.y*96+71)*m*352]):0.f;
float t73=q<22?__half2float(X[pos+(blockIdx.y*96+72)*m*352]):0.f;
float t74=q<22?__half2float(X[pos+(blockIdx.y*96+73)*m*352]):0.f;
float t75=q<22?__half2float(X[pos+(blockIdx.y*96+74)*m*352]):0.f;
float t76=q<22?__half2float(X[pos+(blockIdx.y*96+75)*m*352]):0.f;
float t77=q<22?__half2float(X[pos+(blockIdx.y*96+76)*m*352]):0.f;
float t78=q<22?__half2float(X[pos+(blockIdx.y*96+77)*m*352]):0.f;
float t79=q<22?__half2float(X[pos+(blockIdx.y*96+78)*m*352]):0.f;
float t80=q<22?__half2float(X[pos+(blockIdx.y*96+79)*m*352]):0.f;
float t81=q<22?__half2float(X[pos+(blockIdx.y*96+80)*m*352]):0.f;
float t82=q<22?__half2float(X[pos+(blockIdx.y*96+81)*m*352]):0.f;
float t83=q<22?__half2float(X[pos+(blockIdx.y*96+82)*m*352]):0.f;
float t84=q<22?__half2float(X[pos+(blockIdx.y*96+83)*m*352]):0.f;
float t85=q<22?__half2float(X[pos+(blockIdx.y*96+84)*m*352]):0.f;
float t86=q<22?__half2float(X[pos+(blockIdx.y*96+85)*m*352]):0.f;
float t87=q<22?__half2float(X[pos+(blockIdx.y*96+86)*m*352]):0.f;
float t88=q<22?__half2float(X[pos+(blockIdx.y*96+87)*m*352]):0.f;
float t89=q<22?__half2float(X[pos+(blockIdx.y*96+88)*m*352]):0.f;
float t90=q<22?__half2float(X[pos+(blockIdx.y*96+89)*m*352]):0.f;
float t91=q<22?__half2float(X[pos+(blockIdx.y*96+90)*m*352]):0.f;
float t92=q<22?__half2float(X[pos+(blockIdx.y*96+91)*m*352]):0.f;
float t93=q<22?__half2float(X[pos+(blockIdx.y*96+92)*m*352]):0.f;
float t94=q<22?__half2float(X[pos+(blockIdx.y*96+93)*m*352]):0.f;
float t95=q<22?__half2float(X[pos+(blockIdx.y*96+94)*m*352]):0.f;
float t96=q<22?__half2float(X[pos+(blockIdx.y*96+95)*m*352]):0.f;
float t97=t12+t55;
float t98=t97+t10;
float t99=t80+-t98;
float t100=-t93+-t76;
float t101=t100+-t28;
float t102=t101+t27;
float t103=t102+t25;
float t104=t103+-t99;
float t105=t36+t28;
float t106=t64+t93;
float t107=t6+t99;
float t108=t107+t105;
float t109=t49+t108;
float t110=t88+t108;
float t111=t22+t39;
float t112=t111+-t10;
float t113=t112+t105;
float t114=t19+t25;
float t115=t35+t89;
float t116=t115+t40;
float t117=t116+t3;
float t118=t117+t98;
float t119=t118+t114;
float t120=t26+t85;
float t121=t120+t119;
float t122=t48+t27;
float t123=t122+t119;
float t124=t53+t5;
float t125=t124+t106;
float t126=t87+t125;
float t127=t82+t125;
float t128=t47+t76;
float t129=t69+t123;
float t130=t44+t123;
float t131=t56+t130;
float t132=t32+-t131;
float t133=t51+t131;
float t134=t37+-t114;
float t135=t61+-t3;
float t136=t16+t67;
float t137=t136+t42;
float t138=t137+-t5;
float t139=t14+-t54;
float t140=t139+-t106;
float t141=t140+t138;
float t142=t1+t60;
float t143=t142+t5;
float t144=t143+t133;
float t145=t62+t30;
float t146=t145+t104;
float t147=t146+t138;
float t148=t50+t134;
float t149=t71+t91;
float t150=t58+-t65;
float t151=t150+t104;
float t152=t75+t151;
float t153=t78+t81;
float t154=t153+t91;
float t155=t154+t65;
float t156=t155+t42;
float t157=t156+t30;
float t158=t157+t133;
float t159=t8+t92;
float t160=t159+-t40;
float t161=t160+t130;
float t162=t161+-t158;
float t163=t57+t158;
float t164=t43+t96;
float t165=t164+t7;
float t166=t165+t152;
float t167=t45+t83;
float t168=t167+t59;
float t169=t168+t29;
float t170=t169+-t4;
float t171=t170+t126;
float t172=t38+t86;
float t173=t172+t63;
float t174=t173+t41;
float t175=t174+t21;
float t176=t175+t127;
float t177=t20+t72;
float t178=t177+t84;
float t179=t178+-t66;
float t180=t179+t109;
float t181=t180+t171;
float t182=t31+t79;
float t183=t182+t74;
float t184=t183+t11;
float t185=t184+-t148;
float t186=t185+t181;
float t187=t73+t90;
float t188=t187+t52;
float t189=t188+t9;
float t190=t189+t110;
float t191=t190+t128;
float t192=t191+t147;
float t193=t192+t176;
float t194=t141+-t149;
float t195=t194+t176;
float t196=t23+t95;
float t197=t196+t83;
float t198=t197+t68;
float t199=t198+t11;
float t200=t199+t109;
float t201=t200+t166;
float t202=t17+-t41;
float t203=t202+t24;
float t204=t203+-t110;
float t205=t204+t132;
float t206=t205+t144;
float t207=t206+-t166;
float t208=t79+t163;
float t209=t34+-t29;
float t210=t209+-t113;
float t211=t210+-t149;
float t212=t211+-t162;
float t213=t13+t66;
float t214=t213+t4;
float t215=t214+t121;
float t216=t215+t148;
float t217=t15+t90;
float t218=t217+t21;
float t219=t218+-t7;
float t220=t219+t132;
float t221=t220+-t134;
float t222=t94+t181;
float t223=t113+-t135;
float t224=t223+t171;
float t225=t18+t68;
float t226=t225+-t121;
float t227=t226+-t126;
float t228=t227+t129;
float t229=t228+t186;
float t230=t2+t77;
float t231=t230+-t96;
float t232=t231+-t94;
float t233=t232+t52;
float t234=t233+t24;
float t235=t234+t127;
float t236=t235+-t186;
float t237=t147+-t163;
float t238=t33+-t128;
float t239=t238+t135;
float t240=t239+t141;
float t241=t240+t162;
float t242=-t70+-t84;
float t243=t242+-t74;
float t244=t243+-t59;
float t245=t244+-t129;
float t246=t245+t151;
float t247=-t46+t63;
float t248=t247+t9;
float t249=t248+t144;
float t250=t249+-t152;
f[0]=t193;
f[1]=t195;
f[2]=t201;
f[3]=t207;
f[4]=t208;
f[5]=t212;
f[6]=t216;
f[7]=t221;
f[8]=t222;
f[9]=t224;
f[10]=t229;
f[11]=t236;
f[12]=t237;
f[13]=t241;
f[14]=t246;
f[15]=t250;
}
    #pragma unroll
    for(int i=0;i<16;i++){
        float v=basis<1>(f[i],row,col);
        if(q<22)Y[blockIdx.y*m*5632+base+(i/4)*4*352+(i%4)*88]=v;
    }
}

__global__ void map10(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*16+row)*448+14*col+q;
    int pos=(row*m+r)*56+14*col+q;
    float f[32];

    #pragma unroll
    for(int i=0;i<32;i++)f[i]=basis<0>(q<14?X[blockIdx.y*m*7168+base+(i/8)*4*448+(i%8)*56]:0.f,row,col);
    if(q<14)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=f[24];
float t26=f[25];
float t27=f[26];
float t28=f[27];
float t29=f[28];
float t30=f[29];
float t31=f[30];
float t32=f[31];
float t33=-t28+-t12;
float t34=t4+t33;
float t35=-t16+t11;
float t36=t31+-t7;
float t37=-t20+t34;
float t38=t19+t17;
float t39=t28+t25;
float t40=t12+-t25;
float t41=t21+t13;
float t42=t18+t17;
float t43=-t37+t42;
float t44=t9+t10;
float t45=t25+t44;
float t46=-t31+t30;
float t47=t3+-t8;
float t48=t14+t35;
float t49=-t15+t48;
float t50=t46+-t35;
float t51=t49+t50;
float t52=t24+-t22;
float t53=t37+t38;
float t54=t4+t43;
float t55=t15+t36;
float t56=t29+t41;
float t57=-t29+t39;
float t58=t1+t40;
float t59=-t10+t17;
float t60=-t1+t45;
float t61=t59+t60;
float t62=t11+-t17;
float t63=-t13+t58;
float t64=-t17+t48;
float t65=t61+t62;
float t66=-t24+t19;
float t67=-t32+t35;
float t68=t30+-t35;
float t69=t66+t67;
float t70=t27+-t47;
float t71=t69+t70;
float t72=-t26+-t47;
float t73=t66+-t68;
float t74=-t71+t72;
float t75=t57+-t47;
float t76=-t23+t22;
float t77=-t7+-t51;
float t78=-t76+t77;
float t79=t6+t78;
float t80=t2+t47;
float t81=t79+t80;
float t82=t8+-t79;
float t83=t5+-t4;
float t84=t83+-t1;
float t85=-t76+t82;
float t86=t32+t16;
float t87=t86+-t85;
float t88=t87+t52;
float t89=-t26+t2;
float t90=t89+-t60;
float t91=t90+-t43;
float t92=-t5+t56;
float t93=-t52+t38;
float t94=t21+t12;
float t95=t81+t76;
float t96=t61+t63;
float t97=t61+t64;
float t98=-t21+t20;
float t99=-t23+-t55;
float t100=t91+t92;
float t101=t88+-t55;
float t102=t13+-t12;
float t103=t1+t65;
float t104=-t23+-t88;
float t105=t71+-t73;
float t106=-t5+t91;
float t107=-t4+t53;
float t108=-t2+t84;
float t109=-t28+t54;
float t110=-t13+t40;
float t111=-t76+-t51;
float t112=-t66+t50;
float t113=t71+-t75;
float t114=-t15+t14;
float t115=t114+-t85;
float t116=t18+t10;
float t117=t116+-t81;
float t118=t117+-t74;
float t119=t66+t74;
float t120=-t8+t65;
float t121=t120+t53;
float t122=t121+t70;
float t123=t7+t46;
float t124=-t21+t33;
float t125=-t84+-t47;
float t126=-t21+t34;
Y[pos+(blockIdx.y*96+0)*m*224]=t47;
Y[pos+(blockIdx.y*96+1)*m*224]=t93;
Y[pos+(blockIdx.y*96+2)*m*224]=t94;
Y[pos+(blockIdx.y*96+3)*m*224]=-t62;
Y[pos+(blockIdx.y*96+4)*m*224]=t33;
Y[pos+(blockIdx.y*96+5)*m*224]=t95;
Y[pos+(blockIdx.y*96+6)*m*224]=t63;
Y[pos+(blockIdx.y*96+7)*m*224]=t44;
Y[pos+(blockIdx.y*96+8)*m*224]=-t72;
Y[pos+(blockIdx.y*96+9)*m*224]=t11;
Y[pos+(blockIdx.y*96+10)*m*224]=-t78;
Y[pos+(blockIdx.y*96+11)*m*224]=-t21;
Y[pos+(blockIdx.y*96+12)*m*224]=t96;
Y[pos+(blockIdx.y*96+13)*m*224]=t46;
Y[pos+(blockIdx.y*96+14)*m*224]=t97;
Y[pos+(blockIdx.y*96+15)*m*224]=-t27;
Y[pos+(blockIdx.y*96+16)*m*224]=-t6;
Y[pos+(blockIdx.y*96+17)*m*224]=t98;
Y[pos+(blockIdx.y*96+18)*m*224]=t68;
Y[pos+(blockIdx.y*96+19)*m*224]=t23;
Y[pos+(blockIdx.y*96+20)*m*224]=t65;
Y[pos+(blockIdx.y*96+21)*m*224]=t12;
Y[pos+(blockIdx.y*96+22)*m*224]=-t79;
Y[pos+(blockIdx.y*96+23)*m*224]=t34;
Y[pos+(blockIdx.y*96+24)*m*224]=t77;
Y[pos+(blockIdx.y*96+25)*m*224]=-t17;
Y[pos+(blockIdx.y*96+26)*m*224]=t51;
Y[pos+(blockIdx.y*96+27)*m*224]=t67;
Y[pos+(blockIdx.y*96+28)*m*224]=t88;
Y[pos+(blockIdx.y*96+29)*m*224]=t45;
Y[pos+(blockIdx.y*96+30)*m*224]=t99;
Y[pos+(blockIdx.y*96+31)*m*224]=t58;
Y[pos+(blockIdx.y*96+32)*m*224]=t100;
Y[pos+(blockIdx.y*96+33)*m*224]=t101;
Y[pos+(blockIdx.y*96+34)*m*224]=-t35;
Y[pos+(blockIdx.y*96+35)*m*224]=t85;
Y[pos+(blockIdx.y*96+36)*m*224]=t48;
Y[pos+(blockIdx.y*96+37)*m*224]=t5;
Y[pos+(blockIdx.y*96+38)*m*224]=-t52;
Y[pos+(blockIdx.y*96+39)*m*224]=t102;
Y[pos+(blockIdx.y*96+40)*m*224]=-t8;
Y[pos+(blockIdx.y*96+41)*m*224]=t103;
Y[pos+(blockIdx.y*96+42)*m*224]=-t92;
Y[pos+(blockIdx.y*96+43)*m*224]=-t46;
Y[pos+(blockIdx.y*96+44)*m*224]=t104;
Y[pos+(blockIdx.y*96+45)*m*224]=t105;
Y[pos+(blockIdx.y*96+46)*m*224]=t106;
Y[pos+(blockIdx.y*96+47)*m*224]=-t50;
Y[pos+(blockIdx.y*96+48)*m*224]=-t81;
Y[pos+(blockIdx.y*96+49)*m*224]=-t64;
Y[pos+(blockIdx.y*96+50)*m*224]=t40;
Y[pos+(blockIdx.y*96+51)*m*224]=t43;
Y[pos+(blockIdx.y*96+52)*m*224]=t107;
Y[pos+(blockIdx.y*96+53)*m*224]=t108;
Y[pos+(blockIdx.y*96+54)*m*224]=t10;
Y[pos+(blockIdx.y*96+55)*m*224]=t12;
Y[pos+(blockIdx.y*96+56)*m*224]=-t30;
Y[pos+(blockIdx.y*96+57)*m*224]=-t57;
Y[pos+(blockIdx.y*96+58)*m*224]=-t69;
Y[pos+(blockIdx.y*96+59)*m*224]=t39;
Y[pos+(blockIdx.y*96+60)*m*224]=t109;
Y[pos+(blockIdx.y*96+61)*m*224]=t26;
Y[pos+(blockIdx.y*96+62)*m*224]=t70;
Y[pos+(blockIdx.y*96+63)*m*224]=t54;
Y[pos+(blockIdx.y*96+64)*m*224]=t110;
Y[pos+(blockIdx.y*96+65)*m*224]=-t59;
Y[pos+(blockIdx.y*96+66)*m*224]=t7;
Y[pos+(blockIdx.y*96+67)*m*224]=t111;
Y[pos+(blockIdx.y*96+68)*m*224]=t112;
Y[pos+(blockIdx.y*96+69)*m*224]=t113;
Y[pos+(blockIdx.y*96+70)*m*224]=t115;
Y[pos+(blockIdx.y*96+71)*m*224]=t118;
Y[pos+(blockIdx.y*96+72)*m*224]=t91;
Y[pos+(blockIdx.y*96+73)*m*224]=t73;
Y[pos+(blockIdx.y*96+74)*m*224]=t75;
Y[pos+(blockIdx.y*96+75)*m*224]=t56;
Y[pos+(blockIdx.y*96+76)*m*224]=t37;
Y[pos+(blockIdx.y*96+77)*m*224]=-t36;
Y[pos+(blockIdx.y*96+78)*m*224]=t55;
Y[pos+(blockIdx.y*96+79)*m*224]=t119;
Y[pos+(blockIdx.y*96+80)*m*224]=-t25;
Y[pos+(blockIdx.y*96+81)*m*224]=t53;
Y[pos+(blockIdx.y*96+82)*m*224]=-t82;
Y[pos+(blockIdx.y*96+83)*m*224]=-t74;
Y[pos+(blockIdx.y*96+84)*m*224]=-t49;
Y[pos+(blockIdx.y*96+85)*m*224]=t122;
Y[pos+(blockIdx.y*96+86)*m*224]=t38;
Y[pos+(blockIdx.y*96+87)*m*224]=-t80;
Y[pos+(blockIdx.y*96+88)*m*224]=-t41;
Y[pos+(blockIdx.y*96+89)*m*224]=-t60;
Y[pos+(blockIdx.y*96+90)*m*224]=t123;
Y[pos+(blockIdx.y*96+91)*m*224]=t32;
Y[pos+(blockIdx.y*96+92)*m*224]=t124;
Y[pos+(blockIdx.y*96+93)*m*224]=t42;
Y[pos+(blockIdx.y*96+94)*m*224]=t125;
Y[pos+(blockIdx.y*96+95)*m*224]=t126;
}}

__global__ void map11(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%3*8+tid%8,row=tid/96%4,r=tid/384;
    int base=(r*16+row)*352+22*col+q;
    int pos=(row*m+r)*88+22*col+q;
    float f[16];
{
float t1=q<22?__half2float(X[pos+(blockIdx.y*96+0)*m*352]):0.f;
float t2=q<22?__half2float(X[pos+(blockIdx.y*96+1)*m*352]):0.f;
float t3=q<22?__half2float(X[pos+(blockIdx.y*96+2)*m*352]):0.f;
float t4=q<22?__half2float(X[pos+(blockIdx.y*96+3)*m*352]):0.f;
float t5=q<22?__half2float(X[pos+(blockIdx.y*96+4)*m*352]):0.f;
float t6=q<22?__half2float(X[pos+(blockIdx.y*96+5)*m*352]):0.f;
float t7=q<22?__half2float(X[pos+(blockIdx.y*96+6)*m*352]):0.f;
float t8=q<22?__half2float(X[pos+(blockIdx.y*96+7)*m*352]):0.f;
float t9=q<22?__half2float(X[pos+(blockIdx.y*96+8)*m*352]):0.f;
float t10=q<22?__half2float(X[pos+(blockIdx.y*96+9)*m*352]):0.f;
float t11=q<22?__half2float(X[pos+(blockIdx.y*96+10)*m*352]):0.f;
float t12=q<22?__half2float(X[pos+(blockIdx.y*96+11)*m*352]):0.f;
float t13=q<22?__half2float(X[pos+(blockIdx.y*96+12)*m*352]):0.f;
float t14=q<22?__half2float(X[pos+(blockIdx.y*96+13)*m*352]):0.f;
float t15=q<22?__half2float(X[pos+(blockIdx.y*96+14)*m*352]):0.f;
float t16=q<22?__half2float(X[pos+(blockIdx.y*96+15)*m*352]):0.f;
float t17=q<22?__half2float(X[pos+(blockIdx.y*96+16)*m*352]):0.f;
float t18=q<22?__half2float(X[pos+(blockIdx.y*96+17)*m*352]):0.f;
float t19=q<22?__half2float(X[pos+(blockIdx.y*96+18)*m*352]):0.f;
float t20=q<22?__half2float(X[pos+(blockIdx.y*96+19)*m*352]):0.f;
float t21=q<22?__half2float(X[pos+(blockIdx.y*96+20)*m*352]):0.f;
float t22=q<22?__half2float(X[pos+(blockIdx.y*96+21)*m*352]):0.f;
float t23=q<22?__half2float(X[pos+(blockIdx.y*96+22)*m*352]):0.f;
float t24=q<22?__half2float(X[pos+(blockIdx.y*96+23)*m*352]):0.f;
float t25=q<22?__half2float(X[pos+(blockIdx.y*96+24)*m*352]):0.f;
float t26=q<22?__half2float(X[pos+(blockIdx.y*96+25)*m*352]):0.f;
float t27=q<22?__half2float(X[pos+(blockIdx.y*96+26)*m*352]):0.f;
float t28=q<22?__half2float(X[pos+(blockIdx.y*96+27)*m*352]):0.f;
float t29=q<22?__half2float(X[pos+(blockIdx.y*96+28)*m*352]):0.f;
float t30=q<22?__half2float(X[pos+(blockIdx.y*96+29)*m*352]):0.f;
float t31=q<22?__half2float(X[pos+(blockIdx.y*96+30)*m*352]):0.f;
float t32=q<22?__half2float(X[pos+(blockIdx.y*96+31)*m*352]):0.f;
float t33=q<22?__half2float(X[pos+(blockIdx.y*96+32)*m*352]):0.f;
float t34=q<22?__half2float(X[pos+(blockIdx.y*96+33)*m*352]):0.f;
float t35=q<22?__half2float(X[pos+(blockIdx.y*96+34)*m*352]):0.f;
float t36=q<22?__half2float(X[pos+(blockIdx.y*96+35)*m*352]):0.f;
float t37=q<22?__half2float(X[pos+(blockIdx.y*96+36)*m*352]):0.f;
float t38=q<22?__half2float(X[pos+(blockIdx.y*96+37)*m*352]):0.f;
float t39=q<22?__half2float(X[pos+(blockIdx.y*96+38)*m*352]):0.f;
float t40=q<22?__half2float(X[pos+(blockIdx.y*96+39)*m*352]):0.f;
float t41=q<22?__half2float(X[pos+(blockIdx.y*96+40)*m*352]):0.f;
float t42=q<22?__half2float(X[pos+(blockIdx.y*96+41)*m*352]):0.f;
float t43=q<22?__half2float(X[pos+(blockIdx.y*96+42)*m*352]):0.f;
float t44=q<22?__half2float(X[pos+(blockIdx.y*96+43)*m*352]):0.f;
float t45=q<22?__half2float(X[pos+(blockIdx.y*96+44)*m*352]):0.f;
float t46=q<22?__half2float(X[pos+(blockIdx.y*96+45)*m*352]):0.f;
float t47=q<22?__half2float(X[pos+(blockIdx.y*96+46)*m*352]):0.f;
float t48=q<22?__half2float(X[pos+(blockIdx.y*96+47)*m*352]):0.f;
float t49=q<22?__half2float(X[pos+(blockIdx.y*96+48)*m*352]):0.f;
float t50=q<22?__half2float(X[pos+(blockIdx.y*96+49)*m*352]):0.f;
float t51=q<22?__half2float(X[pos+(blockIdx.y*96+50)*m*352]):0.f;
float t52=q<22?__half2float(X[pos+(blockIdx.y*96+51)*m*352]):0.f;
float t53=q<22?__half2float(X[pos+(blockIdx.y*96+52)*m*352]):0.f;
float t54=q<22?__half2float(X[pos+(blockIdx.y*96+53)*m*352]):0.f;
float t55=q<22?__half2float(X[pos+(blockIdx.y*96+54)*m*352]):0.f;
float t56=q<22?__half2float(X[pos+(blockIdx.y*96+55)*m*352]):0.f;
float t57=q<22?__half2float(X[pos+(blockIdx.y*96+56)*m*352]):0.f;
float t58=q<22?__half2float(X[pos+(blockIdx.y*96+57)*m*352]):0.f;
float t59=q<22?__half2float(X[pos+(blockIdx.y*96+58)*m*352]):0.f;
float t60=q<22?__half2float(X[pos+(blockIdx.y*96+59)*m*352]):0.f;
float t61=q<22?__half2float(X[pos+(blockIdx.y*96+60)*m*352]):0.f;
float t62=q<22?__half2float(X[pos+(blockIdx.y*96+61)*m*352]):0.f;
float t63=q<22?__half2float(X[pos+(blockIdx.y*96+62)*m*352]):0.f;
float t64=q<22?__half2float(X[pos+(blockIdx.y*96+63)*m*352]):0.f;
float t65=q<22?__half2float(X[pos+(blockIdx.y*96+64)*m*352]):0.f;
float t66=q<22?__half2float(X[pos+(blockIdx.y*96+65)*m*352]):0.f;
float t67=q<22?__half2float(X[pos+(blockIdx.y*96+66)*m*352]):0.f;
float t68=q<22?__half2float(X[pos+(blockIdx.y*96+67)*m*352]):0.f;
float t69=q<22?__half2float(X[pos+(blockIdx.y*96+68)*m*352]):0.f;
float t70=q<22?__half2float(X[pos+(blockIdx.y*96+69)*m*352]):0.f;
float t71=q<22?__half2float(X[pos+(blockIdx.y*96+70)*m*352]):0.f;
float t72=q<22?__half2float(X[pos+(blockIdx.y*96+71)*m*352]):0.f;
float t73=q<22?__half2float(X[pos+(blockIdx.y*96+72)*m*352]):0.f;
float t74=q<22?__half2float(X[pos+(blockIdx.y*96+73)*m*352]):0.f;
float t75=q<22?__half2float(X[pos+(blockIdx.y*96+74)*m*352]):0.f;
float t76=q<22?__half2float(X[pos+(blockIdx.y*96+75)*m*352]):0.f;
float t77=q<22?__half2float(X[pos+(blockIdx.y*96+76)*m*352]):0.f;
float t78=q<22?__half2float(X[pos+(blockIdx.y*96+77)*m*352]):0.f;
float t79=q<22?__half2float(X[pos+(blockIdx.y*96+78)*m*352]):0.f;
float t80=q<22?__half2float(X[pos+(blockIdx.y*96+79)*m*352]):0.f;
float t81=q<22?__half2float(X[pos+(blockIdx.y*96+80)*m*352]):0.f;
float t82=q<22?__half2float(X[pos+(blockIdx.y*96+81)*m*352]):0.f;
float t83=q<22?__half2float(X[pos+(blockIdx.y*96+82)*m*352]):0.f;
float t84=q<22?__half2float(X[pos+(blockIdx.y*96+83)*m*352]):0.f;
float t85=q<22?__half2float(X[pos+(blockIdx.y*96+84)*m*352]):0.f;
float t86=q<22?__half2float(X[pos+(blockIdx.y*96+85)*m*352]):0.f;
float t87=q<22?__half2float(X[pos+(blockIdx.y*96+86)*m*352]):0.f;
float t88=q<22?__half2float(X[pos+(blockIdx.y*96+87)*m*352]):0.f;
float t89=q<22?__half2float(X[pos+(blockIdx.y*96+88)*m*352]):0.f;
float t90=q<22?__half2float(X[pos+(blockIdx.y*96+89)*m*352]):0.f;
float t91=q<22?__half2float(X[pos+(blockIdx.y*96+90)*m*352]):0.f;
float t92=q<22?__half2float(X[pos+(blockIdx.y*96+91)*m*352]):0.f;
float t93=q<22?__half2float(X[pos+(blockIdx.y*96+92)*m*352]):0.f;
float t94=q<22?__half2float(X[pos+(blockIdx.y*96+93)*m*352]):0.f;
float t95=q<22?__half2float(X[pos+(blockIdx.y*96+94)*m*352]):0.f;
float t96=q<22?__half2float(X[pos+(blockIdx.y*96+95)*m*352]):0.f;
float t97=t12+t55;
float t98=t97+t10;
float t99=t80+-t98;
float t100=-t93+-t76;
float t101=t100+-t28;
float t102=t101+t27;
float t103=t102+t25;
float t104=t103+-t99;
float t105=t36+t28;
float t106=t64+t93;
float t107=t6+t99;
float t108=t107+t105;
float t109=t49+t108;
float t110=t88+t108;
float t111=t22+t39;
float t112=t111+-t10;
float t113=t112+t105;
float t114=t19+t25;
float t115=t35+t89;
float t116=t115+t40;
float t117=t116+t3;
float t118=t117+t98;
float t119=t118+t114;
float t120=t26+t85;
float t121=t120+t119;
float t122=t48+t27;
float t123=t122+t119;
float t124=t53+t5;
float t125=t124+t106;
float t126=t87+t125;
float t127=t82+t125;
float t128=t47+t76;
float t129=t69+t123;
float t130=t44+t123;
float t131=t56+t130;
float t132=t32+-t131;
float t133=t51+t131;
float t134=t37+-t114;
float t135=t61+-t3;
float t136=t16+t67;
float t137=t136+t42;
float t138=t137+-t5;
float t139=t14+-t54;
float t140=t139+-t106;
float t141=t140+t138;
float t142=t1+t60;
float t143=t142+t5;
float t144=t143+t133;
float t145=t62+t30;
float t146=t145+t104;
float t147=t146+t138;
float t148=t50+t134;
float t149=t71+t91;
float t150=t58+-t65;
float t151=t150+t104;
float t152=t75+t151;
float t153=t78+t81;
float t154=t153+t91;
float t155=t154+t65;
float t156=t155+t42;
float t157=t156+t30;
float t158=t157+t133;
float t159=t8+t92;
float t160=t159+-t40;
float t161=t160+t130;
float t162=t161+-t158;
float t163=t57+t158;
float t164=t43+t96;
float t165=t164+t7;
float t166=t165+t152;
float t167=t45+t83;
float t168=t167+t59;
float t169=t168+t29;
float t170=t169+-t4;
float t171=t170+t126;
float t172=t38+t86;
float t173=t172+t63;
float t174=t173+t41;
float t175=t174+t21;
float t176=t175+t127;
float t177=t20+t72;
float t178=t177+t84;
float t179=t178+-t66;
float t180=t179+t109;
float t181=t180+t171;
float t182=t31+t79;
float t183=t182+t74;
float t184=t183+t11;
float t185=t184+-t148;
float t186=t185+t181;
float t187=t73+t90;
float t188=t187+t52;
float t189=t188+t9;
float t190=t189+t110;
float t191=t190+t128;
float t192=t191+t147;
float t193=t192+t176;
float t194=t141+-t149;
float t195=t194+t176;
float t196=t23+t95;
float t197=t196+t83;
float t198=t197+t68;
float t199=t198+t11;
float t200=t199+t109;
float t201=t200+t166;
float t202=t17+-t41;
float t203=t202+t24;
float t204=t203+-t110;
float t205=t204+t132;
float t206=t205+t144;
float t207=t206+-t166;
float t208=t79+t163;
float t209=t34+-t29;
float t210=t209+-t113;
float t211=t210+-t149;
float t212=t211+-t162;
float t213=t13+t66;
float t214=t213+t4;
float t215=t214+t121;
float t216=t215+t148;
float t217=t15+t90;
float t218=t217+t21;
float t219=t218+-t7;
float t220=t219+t132;
float t221=t220+-t134;
float t222=t94+t181;
float t223=t113+-t135;
float t224=t223+t171;
float t225=t18+t68;
float t226=t225+-t121;
float t227=t226+-t126;
float t228=t227+t129;
float t229=t228+t186;
float t230=t2+t77;
float t231=t230+-t96;
float t232=t231+-t94;
float t233=t232+t52;
float t234=t233+t24;
float t235=t234+t127;
float t236=t235+-t186;
float t237=t147+-t163;
float t238=t33+-t128;
float t239=t238+t135;
float t240=t239+t141;
float t241=t240+t162;
float t242=-t70+-t84;
float t243=t242+-t74;
float t244=t243+-t59;
float t245=t244+-t129;
float t246=t245+t151;
float t247=-t46+t63;
float t248=t247+t9;
float t249=t248+t144;
float t250=t249+-t152;
f[0]=t193;
f[1]=t195;
f[2]=t201;
f[3]=t207;
f[4]=t208;
f[5]=t212;
f[6]=t216;
f[7]=t221;
f[8]=t222;
f[9]=t224;
f[10]=t229;
f[11]=t236;
f[12]=t237;
f[13]=t241;
f[14]=t246;
f[15]=t250;
}
    #pragma unroll
    for(int i=0;i<16;i++){
        float v=basis<1>(f[i],row,col);
        if(q<22)Y[blockIdx.y*m*5632+base+(i/4)*4*352+(i%4)*88]=v;
    }
}

__global__ void map12(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%7*8+tid%8,row=tid/224%4,r=tid/896;
    int base=(r*16+row)*896+56*col+q;
    int pos=(row*m+r)*224+56*col+q;
    float f[16];

    #pragma unroll
    for(int i=0;i<16;i++)f[i]=basis<0>(q<56?X[blockIdx.y*m*14336+base+(i/4)*4*896+(i%4)*224]:0.f,row,col);
    if(q<56)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=t13+-t14;
float t18=t6+-t17;
float t19=t12+t16;
float t20=t19+-t13;
float t21=t2+t10;
float t22=t21+-t9;
float t23=t4+t8;
float t24=t23+-t5;
float t25=t3+t11;
float t26=t25+-t4;
float t27=t17+-t15;
float t28=t11+-t27;
float t29=t26+-t27;
float t30=t6+t7;
float t31=t30+-t8;
float t32=t6+t28;
float t33=t25+-t24;
float t34=t6+t14;
float t35=t21+-t20;
float t36=t1+-t24;
float t37=t29+t31;
float t38=t23+-t18;
float t39=t26+-t12;
float t40=t1+-t22;
float t41=t13+-t16;
float t42=t9+-t10;
float t43=t42+-t28;
Y[pos+(blockIdx.y*26+0)*m*896]=t32;
Y[pos+(blockIdx.y*26+1)*m*896]=t11;
Y[pos+(blockIdx.y*26+2)*m*896]=t26;
Y[pos+(blockIdx.y*26+3)*m*896]=t31;
Y[pos+(blockIdx.y*26+4)*m*896]=t33;
Y[pos+(blockIdx.y*26+5)*m*896]=t34;
Y[pos+(blockIdx.y*26+6)*m*896]=t17;
Y[pos+(blockIdx.y*26+7)*m*896]=t24;
Y[pos+(blockIdx.y*26+8)*m*896]=t4;
Y[pos+(blockIdx.y*26+9)*m*896]=t20;
Y[pos+(blockIdx.y*26+10)*m*896]=t35;
Y[pos+(blockIdx.y*26+11)*m*896]=t36;
Y[pos+(blockIdx.y*26+12)*m*896]=t37;
Y[pos+(blockIdx.y*26+13)*m*896]=t18;
Y[pos+(blockIdx.y*26+14)*m*896]=t29;
Y[pos+(blockIdx.y*26+15)*m*896]=t38;
Y[pos+(blockIdx.y*26+16)*m*896]=t9;
Y[pos+(blockIdx.y*26+17)*m*896]=t39;
Y[pos+(blockIdx.y*26+18)*m*896]=t5;
Y[pos+(blockIdx.y*26+19)*m*896]=t22;
Y[pos+(blockIdx.y*26+20)*m*896]=t40;
Y[pos+(blockIdx.y*26+21)*m*896]=t41;
Y[pos+(blockIdx.y*26+22)*m*896]=t28;
Y[pos+(blockIdx.y*26+23)*m*896]=t43;
Y[pos+(blockIdx.y*26+24)*m*896]=t2;
Y[pos+(blockIdx.y*26+25)*m*896]=t19;
}}

__global__ void map13(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%6*8+tid%8,row=tid/192%4,r=tid/768;
    int base=(r*16+row)*352+44*col+q;
    int pos=(row*m+r)*176+44*col+q;
    float f[8];
{
float t1=q<44?__half2float(X[pos+(blockIdx.y*26+0)*m*704]):0.f;
float t2=q<44?__half2float(X[pos+(blockIdx.y*26+1)*m*704]):0.f;
float t3=q<44?__half2float(X[pos+(blockIdx.y*26+2)*m*704]):0.f;
float t4=q<44?__half2float(X[pos+(blockIdx.y*26+3)*m*704]):0.f;
float t5=q<44?__half2float(X[pos+(blockIdx.y*26+4)*m*704]):0.f;
float t6=q<44?__half2float(X[pos+(blockIdx.y*26+5)*m*704]):0.f;
float t7=q<44?__half2float(X[pos+(blockIdx.y*26+6)*m*704]):0.f;
float t8=q<44?__half2float(X[pos+(blockIdx.y*26+7)*m*704]):0.f;
float t9=q<44?__half2float(X[pos+(blockIdx.y*26+8)*m*704]):0.f;
float t10=q<44?__half2float(X[pos+(blockIdx.y*26+9)*m*704]):0.f;
float t11=q<44?__half2float(X[pos+(blockIdx.y*26+10)*m*704]):0.f;
float t12=q<44?__half2float(X[pos+(blockIdx.y*26+11)*m*704]):0.f;
float t13=q<44?__half2float(X[pos+(blockIdx.y*26+12)*m*704]):0.f;
float t14=q<44?__half2float(X[pos+(blockIdx.y*26+13)*m*704]):0.f;
float t15=q<44?__half2float(X[pos+(blockIdx.y*26+14)*m*704]):0.f;
float t16=q<44?__half2float(X[pos+(blockIdx.y*26+15)*m*704]):0.f;
float t17=q<44?__half2float(X[pos+(blockIdx.y*26+16)*m*704]):0.f;
float t18=q<44?__half2float(X[pos+(blockIdx.y*26+17)*m*704]):0.f;
float t19=q<44?__half2float(X[pos+(blockIdx.y*26+18)*m*704]):0.f;
float t20=q<44?__half2float(X[pos+(blockIdx.y*26+19)*m*704]):0.f;
float t21=q<44?__half2float(X[pos+(blockIdx.y*26+20)*m*704]):0.f;
float t22=q<44?__half2float(X[pos+(blockIdx.y*26+21)*m*704]):0.f;
float t23=q<44?__half2float(X[pos+(blockIdx.y*26+22)*m*704]):0.f;
float t24=q<44?__half2float(X[pos+(blockIdx.y*26+23)*m*704]):0.f;
float t25=q<44?__half2float(X[pos+(blockIdx.y*26+24)*m*704]):0.f;
float t26=q<44?__half2float(X[pos+(blockIdx.y*26+25)*m*704]):0.f;
float t27=t22+t2;
float t28=t3+-t2;
float t29=t10+t27;
float t30=t14+t7;
float t31=t5+-t28;
float t32=t20+t25;
float t33=t8+-t9;
float t34=t1+-t23;
float t35=t18+t28;
float t36=t35+t29;
float t37=t16+t30;
float t38=t37+t33;
float t39=t24+t23;
float t40=t39+t15;
float t41=t40+t32;
float t42=t21+t9;
float t43=t42+t41;
float t44=t12+-t25;
float t45=t44+t31;
float t46=t45+t33;
float t47=t4+t19;
float t48=t47+t38;
float t49=t13+-t31;
float t50=t49+t34;
float t51=t50+-t38;
float t52=t11+t36;
float t53=t52+-t41;
float t54=t17+-t11;
float t55=t54+-t29;
float t56=t55+t32;
float t57=t26+t15;
float t58=t57+-t7;
float t59=t58+-t36;
float t60=t6+t27;
float t61=t60+t30;
float t62=t61+-t34;
f[0]=t43;
f[1]=t46;
f[2]=t48;
f[3]=t51;
f[4]=t53;
f[5]=t56;
f[6]=t59;
f[7]=t62;
}
    #pragma unroll
    for(int i=0;i<8;i++){
        float v=basis<1>(f[i],row,col);
        if(q<44)Y[blockIdx.y*m*5632+base+(i/2)*4*352+(i%2)*176]=v;
    }
}

__global__ void map14(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%7*8+tid%8,row=tid/224%4,r=tid/896;
    int base=(r*16+row)*448+56*col+q;
    int pos=(row*m+r)*224+56*col+q;
    float f[8];

    #pragma unroll
    for(int i=0;i<8;i++)f[i]=basis<0>(q<56?X[blockIdx.y*m*7168+base+(i/2)*4*448+(i%2)*224]:0.f,row,col);
    if(q<56)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=t1+-t5;
float t10=t3+-t4;
float t11=t5+-t7;
float t12=t4+-t8;
float t13=t2+t10;
float t14=t6+t9;
float t15=t2+-t4;
float t16=t8+t10;
float t17=t11+-t6;
float t18=t11+-t15;
float t19=t8+t17;
float t20=t19+-t18;
float t21=t16+-t7;
float t22=t1+-t13;
float t23=t5+-t6;
float t24=t7+t9;
float t25=t9+-t12;
float t26=t14+-t2;
Y[pos+(blockIdx.y*26+0)*m*896]=t12;
Y[pos+(blockIdx.y*26+1)*m*896]=t20;
Y[pos+(blockIdx.y*26+2)*m*896]=t18;
Y[pos+(blockIdx.y*26+3)*m*896]=t3;
Y[pos+(blockIdx.y*26+4)*m*896]=t15;
Y[pos+(blockIdx.y*26+5)*m*896]=t8;
Y[pos+(blockIdx.y*26+6)*m*896]=t21;
Y[pos+(blockIdx.y*26+7)*m*896]=t13;
Y[pos+(blockIdx.y*26+8)*m*896]=t22;
Y[pos+(blockIdx.y*26+9)*m*896]=t17;
Y[pos+(blockIdx.y*26+10)*m*896]=t23;
Y[pos+(blockIdx.y*26+11)*m*896]=t2;
Y[pos+(blockIdx.y*26+12)*m*896]=t4;
Y[pos+(blockIdx.y*26+13)*m*896]=t16;
Y[pos+(blockIdx.y*26+14)*m*896]=t24;
Y[pos+(blockIdx.y*26+15)*m*896]=t10;
Y[pos+(blockIdx.y*26+16)*m*896]=t6;
Y[pos+(blockIdx.y*26+17)*m*896]=t11;
Y[pos+(blockIdx.y*26+18)*m*896]=t3;
Y[pos+(blockIdx.y*26+19)*m*896]=t14;
Y[pos+(blockIdx.y*26+20)*m*896]=t1;
Y[pos+(blockIdx.y*26+21)*m*896]=t19;
Y[pos+(blockIdx.y*26+22)*m*896]=t25;
Y[pos+(blockIdx.y*26+23)*m*896]=t9;
Y[pos+(blockIdx.y*26+24)*m*896]=t26;
Y[pos+(blockIdx.y*26+25)*m*896]=t7;
}}

__global__ void map15(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%3*8+tid%8,row=tid/96%4,r=tid/384;
    int base=(r*16+row)*352+22*col+q;
    int pos=(row*m+r)*88+22*col+q;
    float f[16];
{
float t1=q<22?__half2float(X[pos+(blockIdx.y*26+0)*m*352]):0.f;
float t2=q<22?__half2float(X[pos+(blockIdx.y*26+1)*m*352]):0.f;
float t3=q<22?__half2float(X[pos+(blockIdx.y*26+2)*m*352]):0.f;
float t4=q<22?__half2float(X[pos+(blockIdx.y*26+3)*m*352]):0.f;
float t5=q<22?__half2float(X[pos+(blockIdx.y*26+4)*m*352]):0.f;
float t6=q<22?__half2float(X[pos+(blockIdx.y*26+5)*m*352]):0.f;
float t7=q<22?__half2float(X[pos+(blockIdx.y*26+6)*m*352]):0.f;
float t8=q<22?__half2float(X[pos+(blockIdx.y*26+7)*m*352]):0.f;
float t9=q<22?__half2float(X[pos+(blockIdx.y*26+8)*m*352]):0.f;
float t10=q<22?__half2float(X[pos+(blockIdx.y*26+9)*m*352]):0.f;
float t11=q<22?__half2float(X[pos+(blockIdx.y*26+10)*m*352]):0.f;
float t12=q<22?__half2float(X[pos+(blockIdx.y*26+11)*m*352]):0.f;
float t13=q<22?__half2float(X[pos+(blockIdx.y*26+12)*m*352]):0.f;
float t14=q<22?__half2float(X[pos+(blockIdx.y*26+13)*m*352]):0.f;
float t15=q<22?__half2float(X[pos+(blockIdx.y*26+14)*m*352]):0.f;
float t16=q<22?__half2float(X[pos+(blockIdx.y*26+15)*m*352]):0.f;
float t17=q<22?__half2float(X[pos+(blockIdx.y*26+16)*m*352]):0.f;
float t18=q<22?__half2float(X[pos+(blockIdx.y*26+17)*m*352]):0.f;
float t19=q<22?__half2float(X[pos+(blockIdx.y*26+18)*m*352]):0.f;
float t20=q<22?__half2float(X[pos+(blockIdx.y*26+19)*m*352]):0.f;
float t21=q<22?__half2float(X[pos+(blockIdx.y*26+20)*m*352]):0.f;
float t22=q<22?__half2float(X[pos+(blockIdx.y*26+21)*m*352]):0.f;
float t23=q<22?__half2float(X[pos+(blockIdx.y*26+22)*m*352]):0.f;
float t24=q<22?__half2float(X[pos+(blockIdx.y*26+23)*m*352]):0.f;
float t25=q<22?__half2float(X[pos+(blockIdx.y*26+24)*m*352]):0.f;
float t26=q<22?__half2float(X[pos+(blockIdx.y*26+25)*m*352]):0.f;
float t27=t4+t13;
float t28=t15+t13;
float t29=t23+-t24;
float t30=t29+t1;
float t31=-t28+-t30;
float t32=t3+t18;
float t33=t32+t28;
float t34=t5+t33;
float t35=t8+-t12;
float t36=t35+-t5;
float t37=t16+t36;
float t38=t20+-t21;
float t39=t11+t38;
float t40=t10+-t11;
float t41=t26+t40;
float t42=t14+-t16;
float t43=t7+t31;
float t44=t43+-t42;
float t45=t21+t12;
float t46=t25+t39;
float t47=t9+-t33;
float t48=t47+t37;
float t49=t19+-t36;
float t50=t6+t1;
float t51=t50+t27;
float t52=t51+t42;
float t53=-t27+t37;
float t54=t17+t24;
float t55=t54+-t38;
float t56=-t24+t39;
float t57=t2+t30;
float t58=t57+t34;
float t59=-t18+t41;
float t60=t22+-t40;
float t61=t60+t44;
float t62=t6+-t44;
float t63=-t22+t41;
f[0]=t45;
f[1]=t46;
f[2]=t34;
f[3]=t48;
f[4]=t49;
f[5]=t52;
f[6]=t27;
f[7]=t53;
f[8]=t55;
f[9]=t56;
f[10]=t58;
f[11]=t59;
f[12]=t61;
f[13]=t62;
f[14]=-t31;
f[15]=t63;
}
    #pragma unroll
    for(int i=0;i<16;i++){
        float v=basis<1>(f[i],row,col);
        if(q<22)Y[blockIdx.y*m*5632+base+(i/4)*4*352+(i%4)*88]=v;
    }
}

__global__ void map16(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%7*8+tid%8,row=tid/224%4,r=tid/896;
    int base=(r*16+row)*896+56*col+q;
    int pos=(row*m+r)*224+56*col+q;
    float f[16];

    #pragma unroll
    for(int i=0;i<16;i++)f[i]=basis<0>(q<56?X[blockIdx.y*m*14336+base+(i/4)*4*896+(i%4)*224]:0.f,row,col);
    if(q<56)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=t13+-t14;
float t18=t6+-t17;
float t19=t12+t16;
float t20=t19+-t13;
float t21=t2+t10;
float t22=t21+-t9;
float t23=t4+t8;
float t24=t23+-t5;
float t25=t3+t11;
float t26=t25+-t4;
float t27=t17+-t15;
float t28=t11+-t27;
float t29=t26+-t27;
float t30=t6+t7;
float t31=t30+-t8;
float t32=t6+t28;
float t33=t25+-t24;
float t34=t6+t14;
float t35=t21+-t20;
float t36=t1+-t24;
float t37=t29+t31;
float t38=t23+-t18;
float t39=t26+-t12;
float t40=t1+-t22;
float t41=t13+-t16;
float t42=t9+-t10;
float t43=t42+-t28;
Y[pos+(blockIdx.y*26+0)*m*896]=t32;
Y[pos+(blockIdx.y*26+1)*m*896]=t11;
Y[pos+(blockIdx.y*26+2)*m*896]=t26;
Y[pos+(blockIdx.y*26+3)*m*896]=t31;
Y[pos+(blockIdx.y*26+4)*m*896]=t33;
Y[pos+(blockIdx.y*26+5)*m*896]=t34;
Y[pos+(blockIdx.y*26+6)*m*896]=t17;
Y[pos+(blockIdx.y*26+7)*m*896]=t24;
Y[pos+(blockIdx.y*26+8)*m*896]=t4;
Y[pos+(blockIdx.y*26+9)*m*896]=t20;
Y[pos+(blockIdx.y*26+10)*m*896]=t35;
Y[pos+(blockIdx.y*26+11)*m*896]=t36;
Y[pos+(blockIdx.y*26+12)*m*896]=t37;
Y[pos+(blockIdx.y*26+13)*m*896]=t18;
Y[pos+(blockIdx.y*26+14)*m*896]=t29;
Y[pos+(blockIdx.y*26+15)*m*896]=t38;
Y[pos+(blockIdx.y*26+16)*m*896]=t9;
Y[pos+(blockIdx.y*26+17)*m*896]=t39;
Y[pos+(blockIdx.y*26+18)*m*896]=t5;
Y[pos+(blockIdx.y*26+19)*m*896]=t22;
Y[pos+(blockIdx.y*26+20)*m*896]=t40;
Y[pos+(blockIdx.y*26+21)*m*896]=t41;
Y[pos+(blockIdx.y*26+22)*m*896]=t28;
Y[pos+(blockIdx.y*26+23)*m*896]=t43;
Y[pos+(blockIdx.y*26+24)*m*896]=t2;
Y[pos+(blockIdx.y*26+25)*m*896]=t19;
}}

__global__ void map17(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%3*8+tid%8,row=tid/96%4,r=tid/384;
    int base=(r*16+row)*160+20*col+q;
    int pos=(row*m+r)*80+20*col+q;
    float f[8];
{
float t1=q<20?__half2float(X[pos+(blockIdx.y*26+0)*m*320]):0.f;
float t2=q<20?__half2float(X[pos+(blockIdx.y*26+1)*m*320]):0.f;
float t3=q<20?__half2float(X[pos+(blockIdx.y*26+2)*m*320]):0.f;
float t4=q<20?__half2float(X[pos+(blockIdx.y*26+3)*m*320]):0.f;
float t5=q<20?__half2float(X[pos+(blockIdx.y*26+4)*m*320]):0.f;
float t6=q<20?__half2float(X[pos+(blockIdx.y*26+5)*m*320]):0.f;
float t7=q<20?__half2float(X[pos+(blockIdx.y*26+6)*m*320]):0.f;
float t8=q<20?__half2float(X[pos+(blockIdx.y*26+7)*m*320]):0.f;
float t9=q<20?__half2float(X[pos+(blockIdx.y*26+8)*m*320]):0.f;
float t10=q<20?__half2float(X[pos+(blockIdx.y*26+9)*m*320]):0.f;
float t11=q<20?__half2float(X[pos+(blockIdx.y*26+10)*m*320]):0.f;
float t12=q<20?__half2float(X[pos+(blockIdx.y*26+11)*m*320]):0.f;
float t13=q<20?__half2float(X[pos+(blockIdx.y*26+12)*m*320]):0.f;
float t14=q<20?__half2float(X[pos+(blockIdx.y*26+13)*m*320]):0.f;
float t15=q<20?__half2float(X[pos+(blockIdx.y*26+14)*m*320]):0.f;
float t16=q<20?__half2float(X[pos+(blockIdx.y*26+15)*m*320]):0.f;
float t17=q<20?__half2float(X[pos+(blockIdx.y*26+16)*m*320]):0.f;
float t18=q<20?__half2float(X[pos+(blockIdx.y*26+17)*m*320]):0.f;
float t19=q<20?__half2float(X[pos+(blockIdx.y*26+18)*m*320]):0.f;
float t20=q<20?__half2float(X[pos+(blockIdx.y*26+19)*m*320]):0.f;
float t21=q<20?__half2float(X[pos+(blockIdx.y*26+20)*m*320]):0.f;
float t22=q<20?__half2float(X[pos+(blockIdx.y*26+21)*m*320]):0.f;
float t23=q<20?__half2float(X[pos+(blockIdx.y*26+22)*m*320]):0.f;
float t24=q<20?__half2float(X[pos+(blockIdx.y*26+23)*m*320]):0.f;
float t25=q<20?__half2float(X[pos+(blockIdx.y*26+24)*m*320]):0.f;
float t26=q<20?__half2float(X[pos+(blockIdx.y*26+25)*m*320]):0.f;
float t27=t22+t2;
float t28=t3+-t2;
float t29=t10+t27;
float t30=t14+t7;
float t31=t5+-t28;
float t32=t20+t25;
float t33=t8+-t9;
float t34=t1+-t23;
float t35=t18+t28;
float t36=t35+t29;
float t37=t16+t30;
float t38=t37+t33;
float t39=t24+t23;
float t40=t39+t15;
float t41=t40+t32;
float t42=t21+t9;
float t43=t42+t41;
float t44=t12+-t25;
float t45=t44+t31;
float t46=t45+t33;
float t47=t4+t19;
float t48=t47+t38;
float t49=t13+-t31;
float t50=t49+t34;
float t51=t50+-t38;
float t52=t11+t36;
float t53=t52+-t41;
float t54=t17+-t11;
float t55=t54+-t29;
float t56=t55+t32;
float t57=t26+t15;
float t58=t57+-t7;
float t59=t58+-t36;
float t60=t6+t27;
float t61=t60+t30;
float t62=t61+-t34;
f[0]=t43;
f[1]=t46;
f[2]=t48;
f[3]=t51;
f[4]=t53;
f[5]=t56;
f[6]=t59;
f[7]=t62;
}
    #pragma unroll
    for(int i=0;i<8;i++){
        float v=basis<1>(f[i],row,col);
        if(q<20)Y[blockIdx.y*m*2560+base+(i/2)*4*160+(i%2)*80]=v;
    }
}

__global__ void map18(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%4*8+tid%8,row=tid/128%4,r=tid/512;
    int base=(r*16+row)*448+28*col+q;
    int pos=(row*m+r)*112+28*col+q;
    float f[16];

    #pragma unroll
    for(int i=0;i<16;i++)f[i]=basis<0>(q<28?X[blockIdx.y*m*7168+base+(i/4)*4*448+(i%4)*112]:0.f,row,col);
    if(q<28)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=t13+-t14;
float t18=t6+-t17;
float t19=t12+t16;
float t20=t19+-t13;
float t21=t2+t10;
float t22=t21+-t9;
float t23=t4+t8;
float t24=t23+-t5;
float t25=t3+t11;
float t26=t25+-t4;
float t27=t17+-t15;
float t28=t11+-t27;
float t29=t26+-t27;
float t30=t6+t7;
float t31=t30+-t8;
float t32=t6+t28;
float t33=t25+-t24;
float t34=t6+t14;
float t35=t21+-t20;
float t36=t1+-t24;
float t37=t29+t31;
float t38=t23+-t18;
float t39=t26+-t12;
float t40=t1+-t22;
float t41=t13+-t16;
float t42=t9+-t10;
float t43=t42+-t28;
Y[pos+(blockIdx.y*26+0)*m*448]=t32;
Y[pos+(blockIdx.y*26+1)*m*448]=t11;
Y[pos+(blockIdx.y*26+2)*m*448]=t26;
Y[pos+(blockIdx.y*26+3)*m*448]=t31;
Y[pos+(blockIdx.y*26+4)*m*448]=t33;
Y[pos+(blockIdx.y*26+5)*m*448]=t34;
Y[pos+(blockIdx.y*26+6)*m*448]=t17;
Y[pos+(blockIdx.y*26+7)*m*448]=t24;
Y[pos+(blockIdx.y*26+8)*m*448]=t4;
Y[pos+(blockIdx.y*26+9)*m*448]=t20;
Y[pos+(blockIdx.y*26+10)*m*448]=t35;
Y[pos+(blockIdx.y*26+11)*m*448]=t36;
Y[pos+(blockIdx.y*26+12)*m*448]=t37;
Y[pos+(blockIdx.y*26+13)*m*448]=t18;
Y[pos+(blockIdx.y*26+14)*m*448]=t29;
Y[pos+(blockIdx.y*26+15)*m*448]=t38;
Y[pos+(blockIdx.y*26+16)*m*448]=t9;
Y[pos+(blockIdx.y*26+17)*m*448]=t39;
Y[pos+(blockIdx.y*26+18)*m*448]=t5;
Y[pos+(blockIdx.y*26+19)*m*448]=t22;
Y[pos+(blockIdx.y*26+20)*m*448]=t40;
Y[pos+(blockIdx.y*26+21)*m*448]=t41;
Y[pos+(blockIdx.y*26+22)*m*448]=t28;
Y[pos+(blockIdx.y*26+23)*m*448]=t43;
Y[pos+(blockIdx.y*26+24)*m*448]=t2;
Y[pos+(blockIdx.y*26+25)*m*448]=t19;
}}

__global__ void map19(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%3*8+tid%8,row=tid/96%4,r=tid/384;
    int base=(r*16+row)*160+20*col+q;
    int pos=(row*m+r)*80+20*col+q;
    float f[8];
{
float t1=q<20?__half2float(X[pos+(blockIdx.y*26+0)*m*320]):0.f;
float t2=q<20?__half2float(X[pos+(blockIdx.y*26+1)*m*320]):0.f;
float t3=q<20?__half2float(X[pos+(blockIdx.y*26+2)*m*320]):0.f;
float t4=q<20?__half2float(X[pos+(blockIdx.y*26+3)*m*320]):0.f;
float t5=q<20?__half2float(X[pos+(blockIdx.y*26+4)*m*320]):0.f;
float t6=q<20?__half2float(X[pos+(blockIdx.y*26+5)*m*320]):0.f;
float t7=q<20?__half2float(X[pos+(blockIdx.y*26+6)*m*320]):0.f;
float t8=q<20?__half2float(X[pos+(blockIdx.y*26+7)*m*320]):0.f;
float t9=q<20?__half2float(X[pos+(blockIdx.y*26+8)*m*320]):0.f;
float t10=q<20?__half2float(X[pos+(blockIdx.y*26+9)*m*320]):0.f;
float t11=q<20?__half2float(X[pos+(blockIdx.y*26+10)*m*320]):0.f;
float t12=q<20?__half2float(X[pos+(blockIdx.y*26+11)*m*320]):0.f;
float t13=q<20?__half2float(X[pos+(blockIdx.y*26+12)*m*320]):0.f;
float t14=q<20?__half2float(X[pos+(blockIdx.y*26+13)*m*320]):0.f;
float t15=q<20?__half2float(X[pos+(blockIdx.y*26+14)*m*320]):0.f;
float t16=q<20?__half2float(X[pos+(blockIdx.y*26+15)*m*320]):0.f;
float t17=q<20?__half2float(X[pos+(blockIdx.y*26+16)*m*320]):0.f;
float t18=q<20?__half2float(X[pos+(blockIdx.y*26+17)*m*320]):0.f;
float t19=q<20?__half2float(X[pos+(blockIdx.y*26+18)*m*320]):0.f;
float t20=q<20?__half2float(X[pos+(blockIdx.y*26+19)*m*320]):0.f;
float t21=q<20?__half2float(X[pos+(blockIdx.y*26+20)*m*320]):0.f;
float t22=q<20?__half2float(X[pos+(blockIdx.y*26+21)*m*320]):0.f;
float t23=q<20?__half2float(X[pos+(blockIdx.y*26+22)*m*320]):0.f;
float t24=q<20?__half2float(X[pos+(blockIdx.y*26+23)*m*320]):0.f;
float t25=q<20?__half2float(X[pos+(blockIdx.y*26+24)*m*320]):0.f;
float t26=q<20?__half2float(X[pos+(blockIdx.y*26+25)*m*320]):0.f;
float t27=t22+t2;
float t28=t3+-t2;
float t29=t10+t27;
float t30=t14+t7;
float t31=t5+-t28;
float t32=t20+t25;
float t33=t8+-t9;
float t34=t1+-t23;
float t35=t18+t28;
float t36=t35+t29;
float t37=t16+t30;
float t38=t37+t33;
float t39=t24+t23;
float t40=t39+t15;
float t41=t40+t32;
float t42=t21+t9;
float t43=t42+t41;
float t44=t12+-t25;
float t45=t44+t31;
float t46=t45+t33;
float t47=t4+t19;
float t48=t47+t38;
float t49=t13+-t31;
float t50=t49+t34;
float t51=t50+-t38;
float t52=t11+t36;
float t53=t52+-t41;
float t54=t17+-t11;
float t55=t54+-t29;
float t56=t55+t32;
float t57=t26+t15;
float t58=t57+-t7;
float t59=t58+-t36;
float t60=t6+t27;
float t61=t60+t30;
float t62=t61+-t34;
f[0]=t43;
f[1]=t46;
f[2]=t48;
f[3]=t51;
f[4]=t53;
f[5]=t56;
f[6]=t59;
f[7]=t62;
}
    #pragma unroll
    for(int i=0;i<8;i++){
        float v=basis<1>(f[i],row,col);
        if(q<20)Y[blockIdx.y*m*2560+base+(i/2)*4*160+(i%2)*80]=v;
    }
}

__global__ void map20(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%3*8+tid%8,row=tid/96%4,r=tid/384;
    int base=(r*16+row)*768+24*col+q;
    int pos=(row*m+r)*96+24*col+q;
    float f[32];

    #pragma unroll
    for(int i=0;i<32;i++)f[i]=basis<0>(q<24?X[blockIdx.y*m*12288+base+(i/8)*4*768+(i%8)*96]:0.f,row,col);
    if(q<24)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=f[24];
float t26=f[25];
float t27=f[26];
float t28=f[27];
float t29=f[28];
float t30=f[29];
float t31=f[30];
float t32=f[31];
float t33=t8+-t16;
float t34=t7+-t8;
float t35=t10+-t14;
float t36=t3+-t5;
float t37=t11+-t13;
float t38=t23+t31;
float t39=t23+-t24;
float t40=t2+-t10;
float t41=t2+-t3;
float t42=t21+t29;
float t43=t21+-t22;
float t44=t17+t25;
float t45=t17+t20;
float t46=t19+t27;
float t47=t18+-t19;
float t48=t10+-t12;
float t49=t1+t3;
float t50=t9+t11;
float t51=t14+-t16;
float t52=t5+-t7;
float t53=t13+-t15;
float t54=-t30+t35;
float t55=t36+-t42;
float t56=-t29+t37;
float t57=t10+-t54;
float t58=t3+-t55;
float t59=t11+-t56;
float t60=t12+t28;
float t61=t1+t44;
float t62=t9+t25;
float t63=t2+-t35;
float t64=t2+-t4;
float t65=-t30+t48;
float t66=t6+t64;
float t67=t7+-t33;
float t68=-t15+t67;
float t69=-t6+t63;
float t70=t28+t51;
float t71=-t44+t52;
float t72=-t25+t53;
float t73=-t24+t38;
float t74=-t32+t73;
float t75=-t3+t40;
float t76=t11+t75;
float t77=-t22+t42;
float t78=-t30+t77;
float t79=-t16+t57;
float t80=-t7+t58;
float t81=-t15+t59;
float t82=t20+t44;
float t83=t28+t82;
float t84=t10+-t60;
float t85=t3+t61;
float t86=t11+t62;
float t87=t26+t54;
float t88=t46+t55;
float t89=t27+t56;
float t90=t18+-t46;
float t91=t26+t90;
float t92=-t48+t64;
float t93=t49+-t64;
float t94=t12+-t51;
float t95=t1+t52;
float t96=t9+t53;
float t97=-t22+t69;
float t98=t40+-t97;
float t99=-t78+t93;
float t100=-t22+t92;
float t101=t98+t100;
float t102=t26+t84;
float t103=t46+t85;
float t104=t27+t86;
float t105=-t32+t79;
float t106=-t38+t80;
float t107=-t31+t81;
float t108=-t36+t69;
float t109=t35+t108;
float t110=t37+t108;
float t111=-t33+t98;
float t112=-t20+t92;
float t113=t83+t93;
float t114=t18+t97;
float t115=t48+t93;
float t116=-t50+t115;
float t117=-t22+t111;
float t118=-t55+t97;
float t119=t54+t118;
float t120=t43+t110;
float t121=-t32+t102;
float t122=-t38+t103;
float t123=-t31+t104;
float t124=t58+-t98;
float t125=-t41+t119;
float t126=-t59+t124;
float t127=t70+-t105;
float t128=-t71+t106;
float t129=-t72+t107;
float t130=-t16+t121;
float t131=-t7+t122;
float t132=-t15+t123;
float t133=t40+-t112;
float t134=t41+t113;
float t135=-t48+t121;
float t136=-t49+t122;
float t137=-t50+t123;
float t138=-t43+t116;
float t139=t99+t125;
float t140=t126+t138;
float t141=-t65+t102;
float t142=t18+t112;
float t143=-t91+t113;
float t144=t35+t135;
float t145=t36+t136;
float t146=t37+t137;
float t147=-t24+t111;
float t148=t20+t117;
float t149=-t67+t124;
float t150=-t34+t125;
float t151=-t68+t126;
float t152=t82+t115;
float t153=t45+t116;
float t154=-t88+t114;
float t155=t87+t154;
float t156=t47+t120;
float t157=t133+-t148;
float t158=t52+-t117;
float t159=-t51+t158;
float t160=-t43+t151;
float t161=-t24+t142;
float t162=-t74+t143;
float t163=-t147+t148;
float t164=-t33+t161;
float t165=-t34+t162;
float t166=-t60+t134;
float t167=-t62+t166;
float t168=-t92+t161;
float t169=-t93+t162;
float t170=-t99+t143;
float t171=-t100+t142;
float t172=-t90+t152;
float t173=-t47+t153;
float t174=t69+t168;
float t175=t109+-t169;
float t176=-t73+t149;
float t177=-t74+t150;
float t178=-t39+t151;
float t179=t71+-t148;
float t180=-t70+t179;
float t181=-t45+t160;
float t182=t95+t157;
float t183=t94+t182;
float t184=-t96+t182;
float t185=-t73+t172;
float t186=-t39+t173;
float t187=t128+t163;
float t188=t127+t187;
float t189=-t129+t187;
float t190=-t67+t185;
float t191=-t68+t186;
float t192=-t115+t185;
float t193=-t116+t186;
float t194=-t138+t173;
float t195=t108+-t192;
float t196=t110+-t193;
Y[pos+(blockIdx.y*180+0)*m*384]=t99;
Y[pos+(blockIdx.y*180+1)*m*384]=-t138;
Y[pos+(blockIdx.y*180+2)*m*384]=t100;
Y[pos+(blockIdx.y*180+3)*m*384]=t65;
Y[pos+(blockIdx.y*180+4)*m*384]=t139;
Y[pos+(blockIdx.y*180+5)*m*384]=t140;
Y[pos+(blockIdx.y*180+6)*m*384]=-t66;
Y[pos+(blockIdx.y*180+7)*m*384]=-t101;
Y[pos+(blockIdx.y*180+8)*m*384]=t141;
Y[pos+(blockIdx.y*180+9)*m*384]=-t170;
Y[pos+(blockIdx.y*180+10)*m*384]=-t171;
Y[pos+(blockIdx.y*180+11)*m*384]=-t194;
Y[pos+(blockIdx.y*180+12)*m*384]=t172;
Y[pos+(blockIdx.y*180+13)*m*384]=t102;
Y[pos+(blockIdx.y*180+14)*m*384]=t103;
Y[pos+(blockIdx.y*180+15)*m*384]=-t142;
Y[pos+(blockIdx.y*180+16)*m*384]=t104;
Y[pos+(blockIdx.y*180+17)*m*384]=-t143;
Y[pos+(blockIdx.y*180+18)*m*384]=-t173;
Y[pos+(blockIdx.y*180+19)*m*384]=-t195;
Y[pos+(blockIdx.y*180+20)*m*384]=t144;
Y[pos+(blockIdx.y*180+21)*m*384]=t145;
Y[pos+(blockIdx.y*180+22)*m*384]=-t174;
Y[pos+(blockIdx.y*180+23)*m*384]=t146;
Y[pos+(blockIdx.y*180+24)*m*384]=t175;
Y[pos+(blockIdx.y*180+25)*m*384]=t196;
Y[pos+(blockIdx.y*180+26)*m*384]=t67;
Y[pos+(blockIdx.y*180+27)*m*384]=t16;
Y[pos+(blockIdx.y*180+28)*m*384]=t7;
Y[pos+(blockIdx.y*180+29)*m*384]=-t33;
Y[pos+(blockIdx.y*180+30)*m*384]=t15;
Y[pos+(blockIdx.y*180+31)*m*384]=-t34;
Y[pos+(blockIdx.y*180+32)*m*384]=-t68;
Y[pos+(blockIdx.y*180+33)*m*384]=-t176;
Y[pos+(blockIdx.y*180+34)*m*384]=-t105;
Y[pos+(blockIdx.y*180+35)*m*384]=-t106;
Y[pos+(blockIdx.y*180+36)*m*384]=t147;
Y[pos+(blockIdx.y*180+37)*m*384]=-t107;
Y[pos+(blockIdx.y*180+38)*m*384]=t177;
Y[pos+(blockIdx.y*180+39)*m*384]=t178;
Y[pos+(blockIdx.y*180+40)*m*384]=t108;
Y[pos+(blockIdx.y*180+41)*m*384]=-t35;
Y[pos+(blockIdx.y*180+42)*m*384]=-t36;
Y[pos+(blockIdx.y*180+43)*m*384]=t69;
Y[pos+(blockIdx.y*180+44)*m*384]=-t37;
Y[pos+(blockIdx.y*180+45)*m*384]=-t109;
Y[pos+(blockIdx.y*180+46)*m*384]=-t110;
Y[pos+(blockIdx.y*180+47)*m*384]=-t179;
Y[pos+(blockIdx.y*180+48)*m*384]=-t70;
Y[pos+(blockIdx.y*180+49)*m*384]=-t71;
Y[pos+(blockIdx.y*180+50)*m*384]=t148;
Y[pos+(blockIdx.y*180+51)*m*384]=-t72;
Y[pos+(blockIdx.y*180+52)*m*384]=t180;
Y[pos+(blockIdx.y*180+53)*m*384]=t181;
Y[pos+(blockIdx.y*180+54)*m*384]=t73;
Y[pos+(blockIdx.y*180+55)*m*384]=t32;
Y[pos+(blockIdx.y*180+56)*m*384]=t38;
Y[pos+(blockIdx.y*180+57)*m*384]=-t24;
Y[pos+(blockIdx.y*180+58)*m*384]=t31;
Y[pos+(blockIdx.y*180+59)*m*384]=-t74;
Y[pos+(blockIdx.y*180+60)*m*384]=-t39;
Y[pos+(blockIdx.y*180+61)*m*384]=t75;
Y[pos+(blockIdx.y*180+62)*m*384]=-t10;
Y[pos+(blockIdx.y*180+63)*m*384]=-t3;
Y[pos+(blockIdx.y*180+64)*m*384]=t40;
Y[pos+(blockIdx.y*180+65)*m*384]=-t11;
Y[pos+(blockIdx.y*180+66)*m*384]=-t41;
Y[pos+(blockIdx.y*180+67)*m*384]=-t76;
Y[pos+(blockIdx.y*180+68)*m*384]=-t77;
Y[pos+(blockIdx.y*180+69)*m*384]=-t30;
Y[pos+(blockIdx.y*180+70)*m*384]=-t42;
Y[pos+(blockIdx.y*180+71)*m*384]=t22;
Y[pos+(blockIdx.y*180+72)*m*384]=-t29;
Y[pos+(blockIdx.y*180+73)*m*384]=t78;
Y[pos+(blockIdx.y*180+74)*m*384]=t43;
Y[pos+(blockIdx.y*180+75)*m*384]=-t149;
Y[pos+(blockIdx.y*180+76)*m*384]=-t79;
Y[pos+(blockIdx.y*180+77)*m*384]=-t80;
Y[pos+(blockIdx.y*180+78)*m*384]=t111;
Y[pos+(blockIdx.y*180+79)*m*384]=-t81;
Y[pos+(blockIdx.y*180+80)*m*384]=t150;
Y[pos+(blockIdx.y*180+81)*m*384]=t151;
Y[pos+(blockIdx.y*180+82)*m*384]=-t82;
Y[pos+(blockIdx.y*180+83)*m*384]=t28;
Y[pos+(blockIdx.y*180+84)*m*384]=-t44;
Y[pos+(blockIdx.y*180+85)*m*384]=-t20;
Y[pos+(blockIdx.y*180+86)*m*384]=-t25;
Y[pos+(blockIdx.y*180+87)*m*384]=t83;
Y[pos+(blockIdx.y*180+88)*m*384]=t45;
Y[pos+(blockIdx.y*180+89)*m*384]=t152;
Y[pos+(blockIdx.y*180+90)*m*384]=t84;
Y[pos+(blockIdx.y*180+91)*m*384]=t85;
Y[pos+(blockIdx.y*180+92)*m*384]=-t112;
Y[pos+(blockIdx.y*180+93)*m*384]=t86;
Y[pos+(blockIdx.y*180+94)*m*384]=-t113;
Y[pos+(blockIdx.y*180+95)*m*384]=-t153;
Y[pos+(blockIdx.y*180+96)*m*384]=t154;
Y[pos+(blockIdx.y*180+97)*m*384]=-t87;
Y[pos+(blockIdx.y*180+98)*m*384]=-t88;
Y[pos+(blockIdx.y*180+99)*m*384]=t114;
Y[pos+(blockIdx.y*180+100)*m*384]=-t89;
Y[pos+(blockIdx.y*180+101)*m*384]=-t155;
Y[pos+(blockIdx.y*180+102)*m*384]=-t156;
Y[pos+(blockIdx.y*180+103)*m*384]=-t90;
Y[pos+(blockIdx.y*180+104)*m*384]=t26;
Y[pos+(blockIdx.y*180+105)*m*384]=t46;
Y[pos+(blockIdx.y*180+106)*m*384]=-t18;
Y[pos+(blockIdx.y*180+107)*m*384]=t27;
Y[pos+(blockIdx.y*180+108)*m*384]=t91;
Y[pos+(blockIdx.y*180+109)*m*384]=t47;
Y[pos+(blockIdx.y*180+110)*m*384]=t115;
Y[pos+(blockIdx.y*180+111)*m*384]=t48;
Y[pos+(blockIdx.y*180+112)*m*384]=t49;
Y[pos+(blockIdx.y*180+113)*m*384]=-t92;
Y[pos+(blockIdx.y*180+114)*m*384]=t50;
Y[pos+(blockIdx.y*180+115)*m*384]=-t93;
Y[pos+(blockIdx.y*180+116)*m*384]=-t116;
Y[pos+(blockIdx.y*180+117)*m*384]=-t182;
Y[pos+(blockIdx.y*180+118)*m*384]=t94;
Y[pos+(blockIdx.y*180+119)*m*384]=-t95;
Y[pos+(blockIdx.y*180+120)*m*384]=-t157;
Y[pos+(blockIdx.y*180+121)*m*384]=-t96;
Y[pos+(blockIdx.y*180+122)*m*384]=t183;
Y[pos+(blockIdx.y*180+123)*m*384]=t184;
Y[pos+(blockIdx.y*180+124)*m*384]=t158;
Y[pos+(blockIdx.y*180+125)*m*384]=t51;
Y[pos+(blockIdx.y*180+126)*m*384]=t52;
Y[pos+(blockIdx.y*180+127)*m*384]=-t117;
Y[pos+(blockIdx.y*180+128)*m*384]=t53;
Y[pos+(blockIdx.y*180+129)*m*384]=-t159;
Y[pos+(blockIdx.y*180+130)*m*384]=-t160;
Y[pos+(blockIdx.y*180+131)*m*384]=-t118;
Y[pos+(blockIdx.y*180+132)*m*384]=t54;
Y[pos+(blockIdx.y*180+133)*m*384]=t55;
Y[pos+(blockIdx.y*180+134)*m*384]=-t97;
Y[pos+(blockIdx.y*180+135)*m*384]=t56;
Y[pos+(blockIdx.y*180+136)*m*384]=t119;
Y[pos+(blockIdx.y*180+137)*m*384]=t120;
Y[pos+(blockIdx.y*180+138)*m*384]=t185;
Y[pos+(blockIdx.y*180+139)*m*384]=t121;
Y[pos+(blockIdx.y*180+140)*m*384]=t122;
Y[pos+(blockIdx.y*180+141)*m*384]=-t161;
Y[pos+(blockIdx.y*180+142)*m*384]=t123;
Y[pos+(blockIdx.y*180+143)*m*384]=-t162;
Y[pos+(blockIdx.y*180+144)*m*384]=-t186;
Y[pos+(blockIdx.y*180+145)*m*384]=t124;
Y[pos+(blockIdx.y*180+146)*m*384]=t57;
Y[pos+(blockIdx.y*180+147)*m*384]=t58;
Y[pos+(blockIdx.y*180+148)*m*384]=-t98;
Y[pos+(blockIdx.y*180+149)*m*384]=t59;
Y[pos+(blockIdx.y*180+150)*m*384]=-t125;
Y[pos+(blockIdx.y*180+151)*m*384]=-t126;
Y[pos+(blockIdx.y*180+152)*m*384]=t187;
Y[pos+(blockIdx.y*180+153)*m*384]=-t127;
Y[pos+(blockIdx.y*180+154)*m*384]=t128;
Y[pos+(blockIdx.y*180+155)*m*384]=t163;
Y[pos+(blockIdx.y*180+156)*m*384]=t129;
Y[pos+(blockIdx.y*180+157)*m*384]=-t188;
Y[pos+(blockIdx.y*180+158)*m*384]=-t189;
Y[pos+(blockIdx.y*180+159)*m*384]=-t190;
Y[pos+(blockIdx.y*180+160)*m*384]=-t130;
Y[pos+(blockIdx.y*180+161)*m*384]=-t131;
Y[pos+(blockIdx.y*180+162)*m*384]=t164;
Y[pos+(blockIdx.y*180+163)*m*384]=-t132;
Y[pos+(blockIdx.y*180+164)*m*384]=t165;
Y[pos+(blockIdx.y*180+165)*m*384]=t191;
Y[pos+(blockIdx.y*180+166)*m*384]=t166;
Y[pos+(blockIdx.y*180+167)*m*384]=-t60;
Y[pos+(blockIdx.y*180+168)*m*384]=t61;
Y[pos+(blockIdx.y*180+169)*m*384]=t133;
Y[pos+(blockIdx.y*180+170)*m*384]=t62;
Y[pos+(blockIdx.y*180+171)*m*384]=-t134;
Y[pos+(blockIdx.y*180+172)*m*384]=-t167;
Y[pos+(blockIdx.y*180+173)*m*384]=-t192;
Y[pos+(blockIdx.y*180+174)*m*384]=-t135;
Y[pos+(blockIdx.y*180+175)*m*384]=-t136;
Y[pos+(blockIdx.y*180+176)*m*384]=t168;
Y[pos+(blockIdx.y*180+177)*m*384]=-t137;
Y[pos+(blockIdx.y*180+178)*m*384]=t169;
Y[pos+(blockIdx.y*180+179)*m*384]=t193;
}}

__global__ void map21(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%1*8+tid%8,row=tid/32%4,r=tid/128;
    int base=(r*16+row)*256+8*col+q;
    int pos=(row*m+r)*32+8*col+q;
    float f[32];
{
float t1=q<8?__half2float(X[pos+(blockIdx.y*180+0)*m*128]):0.f;
float t2=q<8?__half2float(X[pos+(blockIdx.y*180+1)*m*128]):0.f;
float t3=q<8?__half2float(X[pos+(blockIdx.y*180+2)*m*128]):0.f;
float t4=q<8?__half2float(X[pos+(blockIdx.y*180+3)*m*128]):0.f;
float t5=q<8?__half2float(X[pos+(blockIdx.y*180+4)*m*128]):0.f;
float t6=q<8?__half2float(X[pos+(blockIdx.y*180+5)*m*128]):0.f;
float t7=q<8?__half2float(X[pos+(blockIdx.y*180+6)*m*128]):0.f;
float t8=q<8?__half2float(X[pos+(blockIdx.y*180+7)*m*128]):0.f;
float t9=q<8?__half2float(X[pos+(blockIdx.y*180+8)*m*128]):0.f;
float t10=q<8?__half2float(X[pos+(blockIdx.y*180+9)*m*128]):0.f;
float t11=q<8?__half2float(X[pos+(blockIdx.y*180+10)*m*128]):0.f;
float t12=q<8?__half2float(X[pos+(blockIdx.y*180+11)*m*128]):0.f;
float t13=q<8?__half2float(X[pos+(blockIdx.y*180+12)*m*128]):0.f;
float t14=q<8?__half2float(X[pos+(blockIdx.y*180+13)*m*128]):0.f;
float t15=q<8?__half2float(X[pos+(blockIdx.y*180+14)*m*128]):0.f;
float t16=q<8?__half2float(X[pos+(blockIdx.y*180+15)*m*128]):0.f;
float t17=q<8?__half2float(X[pos+(blockIdx.y*180+16)*m*128]):0.f;
float t18=q<8?__half2float(X[pos+(blockIdx.y*180+17)*m*128]):0.f;
float t19=q<8?__half2float(X[pos+(blockIdx.y*180+18)*m*128]):0.f;
float t20=q<8?__half2float(X[pos+(blockIdx.y*180+19)*m*128]):0.f;
float t21=q<8?__half2float(X[pos+(blockIdx.y*180+20)*m*128]):0.f;
float t22=q<8?__half2float(X[pos+(blockIdx.y*180+21)*m*128]):0.f;
float t23=q<8?__half2float(X[pos+(blockIdx.y*180+22)*m*128]):0.f;
float t24=q<8?__half2float(X[pos+(blockIdx.y*180+23)*m*128]):0.f;
float t25=q<8?__half2float(X[pos+(blockIdx.y*180+24)*m*128]):0.f;
float t26=q<8?__half2float(X[pos+(blockIdx.y*180+25)*m*128]):0.f;
float t27=q<8?__half2float(X[pos+(blockIdx.y*180+26)*m*128]):0.f;
float t28=q<8?__half2float(X[pos+(blockIdx.y*180+27)*m*128]):0.f;
float t29=q<8?__half2float(X[pos+(blockIdx.y*180+28)*m*128]):0.f;
float t30=q<8?__half2float(X[pos+(blockIdx.y*180+29)*m*128]):0.f;
float t31=q<8?__half2float(X[pos+(blockIdx.y*180+30)*m*128]):0.f;
float t32=q<8?__half2float(X[pos+(blockIdx.y*180+31)*m*128]):0.f;
float t33=q<8?__half2float(X[pos+(blockIdx.y*180+32)*m*128]):0.f;
float t34=q<8?__half2float(X[pos+(blockIdx.y*180+33)*m*128]):0.f;
float t35=q<8?__half2float(X[pos+(blockIdx.y*180+34)*m*128]):0.f;
float t36=q<8?__half2float(X[pos+(blockIdx.y*180+35)*m*128]):0.f;
float t37=q<8?__half2float(X[pos+(blockIdx.y*180+36)*m*128]):0.f;
float t38=q<8?__half2float(X[pos+(blockIdx.y*180+37)*m*128]):0.f;
float t39=q<8?__half2float(X[pos+(blockIdx.y*180+38)*m*128]):0.f;
float t40=q<8?__half2float(X[pos+(blockIdx.y*180+39)*m*128]):0.f;
float t41=q<8?__half2float(X[pos+(blockIdx.y*180+40)*m*128]):0.f;
float t42=q<8?__half2float(X[pos+(blockIdx.y*180+41)*m*128]):0.f;
float t43=q<8?__half2float(X[pos+(blockIdx.y*180+42)*m*128]):0.f;
float t44=q<8?__half2float(X[pos+(blockIdx.y*180+43)*m*128]):0.f;
float t45=q<8?__half2float(X[pos+(blockIdx.y*180+44)*m*128]):0.f;
float t46=q<8?__half2float(X[pos+(blockIdx.y*180+45)*m*128]):0.f;
float t47=q<8?__half2float(X[pos+(blockIdx.y*180+46)*m*128]):0.f;
float t48=q<8?__half2float(X[pos+(blockIdx.y*180+47)*m*128]):0.f;
float t49=q<8?__half2float(X[pos+(blockIdx.y*180+48)*m*128]):0.f;
float t50=q<8?__half2float(X[pos+(blockIdx.y*180+49)*m*128]):0.f;
float t51=q<8?__half2float(X[pos+(blockIdx.y*180+50)*m*128]):0.f;
float t52=q<8?__half2float(X[pos+(blockIdx.y*180+51)*m*128]):0.f;
float t53=q<8?__half2float(X[pos+(blockIdx.y*180+52)*m*128]):0.f;
float t54=q<8?__half2float(X[pos+(blockIdx.y*180+53)*m*128]):0.f;
float t55=q<8?__half2float(X[pos+(blockIdx.y*180+54)*m*128]):0.f;
float t56=q<8?__half2float(X[pos+(blockIdx.y*180+55)*m*128]):0.f;
float t57=q<8?__half2float(X[pos+(blockIdx.y*180+56)*m*128]):0.f;
float t58=q<8?__half2float(X[pos+(blockIdx.y*180+57)*m*128]):0.f;
float t59=q<8?__half2float(X[pos+(blockIdx.y*180+58)*m*128]):0.f;
float t60=q<8?__half2float(X[pos+(blockIdx.y*180+59)*m*128]):0.f;
float t61=q<8?__half2float(X[pos+(blockIdx.y*180+60)*m*128]):0.f;
float t62=q<8?__half2float(X[pos+(blockIdx.y*180+61)*m*128]):0.f;
float t63=q<8?__half2float(X[pos+(blockIdx.y*180+62)*m*128]):0.f;
float t64=q<8?__half2float(X[pos+(blockIdx.y*180+63)*m*128]):0.f;
float t65=q<8?__half2float(X[pos+(blockIdx.y*180+64)*m*128]):0.f;
float t66=q<8?__half2float(X[pos+(blockIdx.y*180+65)*m*128]):0.f;
float t67=q<8?__half2float(X[pos+(blockIdx.y*180+66)*m*128]):0.f;
float t68=q<8?__half2float(X[pos+(blockIdx.y*180+67)*m*128]):0.f;
float t69=q<8?__half2float(X[pos+(blockIdx.y*180+68)*m*128]):0.f;
float t70=q<8?__half2float(X[pos+(blockIdx.y*180+69)*m*128]):0.f;
float t71=q<8?__half2float(X[pos+(blockIdx.y*180+70)*m*128]):0.f;
float t72=q<8?__half2float(X[pos+(blockIdx.y*180+71)*m*128]):0.f;
float t73=q<8?__half2float(X[pos+(blockIdx.y*180+72)*m*128]):0.f;
float t74=q<8?__half2float(X[pos+(blockIdx.y*180+73)*m*128]):0.f;
float t75=q<8?__half2float(X[pos+(blockIdx.y*180+74)*m*128]):0.f;
float t76=q<8?__half2float(X[pos+(blockIdx.y*180+75)*m*128]):0.f;
float t77=q<8?__half2float(X[pos+(blockIdx.y*180+76)*m*128]):0.f;
float t78=q<8?__half2float(X[pos+(blockIdx.y*180+77)*m*128]):0.f;
float t79=q<8?__half2float(X[pos+(blockIdx.y*180+78)*m*128]):0.f;
float t80=q<8?__half2float(X[pos+(blockIdx.y*180+79)*m*128]):0.f;
float t81=q<8?__half2float(X[pos+(blockIdx.y*180+80)*m*128]):0.f;
float t82=q<8?__half2float(X[pos+(blockIdx.y*180+81)*m*128]):0.f;
float t83=q<8?__half2float(X[pos+(blockIdx.y*180+82)*m*128]):0.f;
float t84=q<8?__half2float(X[pos+(blockIdx.y*180+83)*m*128]):0.f;
float t85=q<8?__half2float(X[pos+(blockIdx.y*180+84)*m*128]):0.f;
float t86=q<8?__half2float(X[pos+(blockIdx.y*180+85)*m*128]):0.f;
float t87=q<8?__half2float(X[pos+(blockIdx.y*180+86)*m*128]):0.f;
float t88=q<8?__half2float(X[pos+(blockIdx.y*180+87)*m*128]):0.f;
float t89=q<8?__half2float(X[pos+(blockIdx.y*180+88)*m*128]):0.f;
float t90=q<8?__half2float(X[pos+(blockIdx.y*180+89)*m*128]):0.f;
float t91=q<8?__half2float(X[pos+(blockIdx.y*180+90)*m*128]):0.f;
float t92=q<8?__half2float(X[pos+(blockIdx.y*180+91)*m*128]):0.f;
float t93=q<8?__half2float(X[pos+(blockIdx.y*180+92)*m*128]):0.f;
float t94=q<8?__half2float(X[pos+(blockIdx.y*180+93)*m*128]):0.f;
float t95=q<8?__half2float(X[pos+(blockIdx.y*180+94)*m*128]):0.f;
float t96=q<8?__half2float(X[pos+(blockIdx.y*180+95)*m*128]):0.f;
float t97=q<8?__half2float(X[pos+(blockIdx.y*180+96)*m*128]):0.f;
float t98=q<8?__half2float(X[pos+(blockIdx.y*180+97)*m*128]):0.f;
float t99=q<8?__half2float(X[pos+(blockIdx.y*180+98)*m*128]):0.f;
float t100=q<8?__half2float(X[pos+(blockIdx.y*180+99)*m*128]):0.f;
float t101=q<8?__half2float(X[pos+(blockIdx.y*180+100)*m*128]):0.f;
float t102=q<8?__half2float(X[pos+(blockIdx.y*180+101)*m*128]):0.f;
float t103=q<8?__half2float(X[pos+(blockIdx.y*180+102)*m*128]):0.f;
float t104=q<8?__half2float(X[pos+(blockIdx.y*180+103)*m*128]):0.f;
float t105=q<8?__half2float(X[pos+(blockIdx.y*180+104)*m*128]):0.f;
float t106=q<8?__half2float(X[pos+(blockIdx.y*180+105)*m*128]):0.f;
float t107=q<8?__half2float(X[pos+(blockIdx.y*180+106)*m*128]):0.f;
float t108=q<8?__half2float(X[pos+(blockIdx.y*180+107)*m*128]):0.f;
float t109=q<8?__half2float(X[pos+(blockIdx.y*180+108)*m*128]):0.f;
float t110=q<8?__half2float(X[pos+(blockIdx.y*180+109)*m*128]):0.f;
float t111=q<8?__half2float(X[pos+(blockIdx.y*180+110)*m*128]):0.f;
float t112=q<8?__half2float(X[pos+(blockIdx.y*180+111)*m*128]):0.f;
float t113=q<8?__half2float(X[pos+(blockIdx.y*180+112)*m*128]):0.f;
float t114=q<8?__half2float(X[pos+(blockIdx.y*180+113)*m*128]):0.f;
float t115=q<8?__half2float(X[pos+(blockIdx.y*180+114)*m*128]):0.f;
float t116=q<8?__half2float(X[pos+(blockIdx.y*180+115)*m*128]):0.f;
float t117=q<8?__half2float(X[pos+(blockIdx.y*180+116)*m*128]):0.f;
float t118=q<8?__half2float(X[pos+(blockIdx.y*180+117)*m*128]):0.f;
float t119=q<8?__half2float(X[pos+(blockIdx.y*180+118)*m*128]):0.f;
float t120=q<8?__half2float(X[pos+(blockIdx.y*180+119)*m*128]):0.f;
float t121=q<8?__half2float(X[pos+(blockIdx.y*180+120)*m*128]):0.f;
float t122=q<8?__half2float(X[pos+(blockIdx.y*180+121)*m*128]):0.f;
float t123=q<8?__half2float(X[pos+(blockIdx.y*180+122)*m*128]):0.f;
float t124=q<8?__half2float(X[pos+(blockIdx.y*180+123)*m*128]):0.f;
float t125=q<8?__half2float(X[pos+(blockIdx.y*180+124)*m*128]):0.f;
float t126=q<8?__half2float(X[pos+(blockIdx.y*180+125)*m*128]):0.f;
float t127=q<8?__half2float(X[pos+(blockIdx.y*180+126)*m*128]):0.f;
float t128=q<8?__half2float(X[pos+(blockIdx.y*180+127)*m*128]):0.f;
float t129=q<8?__half2float(X[pos+(blockIdx.y*180+128)*m*128]):0.f;
float t130=q<8?__half2float(X[pos+(blockIdx.y*180+129)*m*128]):0.f;
float t131=q<8?__half2float(X[pos+(blockIdx.y*180+130)*m*128]):0.f;
float t132=q<8?__half2float(X[pos+(blockIdx.y*180+131)*m*128]):0.f;
float t133=q<8?__half2float(X[pos+(blockIdx.y*180+132)*m*128]):0.f;
float t134=q<8?__half2float(X[pos+(blockIdx.y*180+133)*m*128]):0.f;
float t135=q<8?__half2float(X[pos+(blockIdx.y*180+134)*m*128]):0.f;
float t136=q<8?__half2float(X[pos+(blockIdx.y*180+135)*m*128]):0.f;
float t137=q<8?__half2float(X[pos+(blockIdx.y*180+136)*m*128]):0.f;
float t138=q<8?__half2float(X[pos+(blockIdx.y*180+137)*m*128]):0.f;
float t139=q<8?__half2float(X[pos+(blockIdx.y*180+138)*m*128]):0.f;
float t140=q<8?__half2float(X[pos+(blockIdx.y*180+139)*m*128]):0.f;
float t141=q<8?__half2float(X[pos+(blockIdx.y*180+140)*m*128]):0.f;
float t142=q<8?__half2float(X[pos+(blockIdx.y*180+141)*m*128]):0.f;
float t143=q<8?__half2float(X[pos+(blockIdx.y*180+142)*m*128]):0.f;
float t144=q<8?__half2float(X[pos+(blockIdx.y*180+143)*m*128]):0.f;
float t145=q<8?__half2float(X[pos+(blockIdx.y*180+144)*m*128]):0.f;
float t146=q<8?__half2float(X[pos+(blockIdx.y*180+145)*m*128]):0.f;
float t147=q<8?__half2float(X[pos+(blockIdx.y*180+146)*m*128]):0.f;
float t148=q<8?__half2float(X[pos+(blockIdx.y*180+147)*m*128]):0.f;
float t149=q<8?__half2float(X[pos+(blockIdx.y*180+148)*m*128]):0.f;
float t150=q<8?__half2float(X[pos+(blockIdx.y*180+149)*m*128]):0.f;
float t151=q<8?__half2float(X[pos+(blockIdx.y*180+150)*m*128]):0.f;
float t152=q<8?__half2float(X[pos+(blockIdx.y*180+151)*m*128]):0.f;
float t153=q<8?__half2float(X[pos+(blockIdx.y*180+152)*m*128]):0.f;
float t154=q<8?__half2float(X[pos+(blockIdx.y*180+153)*m*128]):0.f;
float t155=q<8?__half2float(X[pos+(blockIdx.y*180+154)*m*128]):0.f;
float t156=q<8?__half2float(X[pos+(blockIdx.y*180+155)*m*128]):0.f;
float t157=q<8?__half2float(X[pos+(blockIdx.y*180+156)*m*128]):0.f;
float t158=q<8?__half2float(X[pos+(blockIdx.y*180+157)*m*128]):0.f;
float t159=q<8?__half2float(X[pos+(blockIdx.y*180+158)*m*128]):0.f;
float t160=q<8?__half2float(X[pos+(blockIdx.y*180+159)*m*128]):0.f;
float t161=q<8?__half2float(X[pos+(blockIdx.y*180+160)*m*128]):0.f;
float t162=q<8?__half2float(X[pos+(blockIdx.y*180+161)*m*128]):0.f;
float t163=q<8?__half2float(X[pos+(blockIdx.y*180+162)*m*128]):0.f;
float t164=q<8?__half2float(X[pos+(blockIdx.y*180+163)*m*128]):0.f;
float t165=q<8?__half2float(X[pos+(blockIdx.y*180+164)*m*128]):0.f;
float t166=q<8?__half2float(X[pos+(blockIdx.y*180+165)*m*128]):0.f;
float t167=q<8?__half2float(X[pos+(blockIdx.y*180+166)*m*128]):0.f;
float t168=q<8?__half2float(X[pos+(blockIdx.y*180+167)*m*128]):0.f;
float t169=q<8?__half2float(X[pos+(blockIdx.y*180+168)*m*128]):0.f;
float t170=q<8?__half2float(X[pos+(blockIdx.y*180+169)*m*128]):0.f;
float t171=q<8?__half2float(X[pos+(blockIdx.y*180+170)*m*128]):0.f;
float t172=q<8?__half2float(X[pos+(blockIdx.y*180+171)*m*128]):0.f;
float t173=q<8?__half2float(X[pos+(blockIdx.y*180+172)*m*128]):0.f;
float t174=q<8?__half2float(X[pos+(blockIdx.y*180+173)*m*128]):0.f;
float t175=q<8?__half2float(X[pos+(blockIdx.y*180+174)*m*128]):0.f;
float t176=q<8?__half2float(X[pos+(blockIdx.y*180+175)*m*128]):0.f;
float t177=q<8?__half2float(X[pos+(blockIdx.y*180+176)*m*128]):0.f;
float t178=q<8?__half2float(X[pos+(blockIdx.y*180+177)*m*128]):0.f;
float t179=q<8?__half2float(X[pos+(blockIdx.y*180+178)*m*128]):0.f;
float t180=q<8?__half2float(X[pos+(blockIdx.y*180+179)*m*128]):0.f;
float t181=-t48+-t52;
float t182=t181+t51;
float t183=t153+t154;
float t184=-t50+-t182;
float t185=-t156+-t155;
float t186=t185+t183;
float t187=t186+t184;
float t188=-t176+-t187;
float t189=-t174+-t178;
float t190=t189+-t188;
float t191=-t180+t190;
float t192=-t61+t191;
float t193=t55+-t192;
float t194=t77+-t80;
float t195=t60+t56;
float t196=t195+t193;
float t197=t196+t194;
float t198=-t144+-t141;
float t199=t198+t197;
float t200=-t179+t188;
float t201=t200+-t197;
float t202=-t165+-t162;
float t203=t202+t199;
float t204=t21+t201;
float t205=t204+t203;
float t206=t124+t121;
float t207=-t24+t205;
float t208=-t22+t187;
float t209=t20+t205;
float t210=t209+t208;
float t211=t206+t207;
float t212=t26+t210;
float t213=t212+-t211;
float t214=t157+-t154;
float t215=-t103+-t100;
float t216=t215+t213;
float t217=t216+t214;
float t218=t47+t44;
float t219=t218+t206;
float t220=t136+t217;
float t221=t220+t219;
float t222=t132+-t134;
float t223=t222+t221;
float t224=-t58+t192;
float t225=t27+t28;
float t226=t138+t223;
float t227=t137+t134;
float t228=-t78+t224;
float t229=t76+t80;
float t230=t229+t228;
float t231=-t73+t226;
float t232=-t71+-t224;
float t233=t69+-t231;
float t234=t233+t232;
float t235=t41+-t44;
float t236=t235+t42;
float t237=-t30+t225;
float t238=-t29+t237;
float t239=t151+t227;
float t240=t146+t152;
float t241=t240+t239;
float t242=t118+t123;
float t243=t242+-t121;
float t244=-t79+t230;
float t245=t244+t238;
float t246=-t72+t234;
float t247=t70+t194;
float t248=t247+t231;
float t249=t46+t236;
float t250=-t149+-t152;
float t251=t250+t245;
float t252=t147+t241;
float t253=-t135+t223;
float t254=t253+t246;
float t255=t254+t251;
float t256=t133+-t221;
float t257=t256+t248;
float t258=t257+t252;
float t259=t119+t243;
float t260=t259+t249;
float t261=t49+-t52;
float t262=t261+t260;
float t263=t255+t258;
float t264=-t172+-t169;
float t265=t264+t262;
float t266=t167+-t169;
float t267=-t85+t184;
float t268=t84+-t87;
float t269=-t83+-t87;
float t270=t269+-t267;
float t271=t67+t64;
float t272=t271+t263;
float t273=t5+-t7;
float t274=t91+t265;
float t275=t274+t268;
float t276=-t173+-t171;
float t277=t276+-t266;
float t278=-t125+-t129;
float t279=t278+t127;
float t280=-t112+t272;
float t281=t280+t273;
float t282=-t111+-t116;
float t283=t282+t281;
float t284=-t94+t275;
float t285=t284+t277;
float t286=-t90+t93;
float t287=-t86+-t270;
float t288=-t38+t35;
float t289=t128+-t238;
float t290=t289+t279;
float t291=-t126+t129;
float t292=-t117+t283;
float t293=t115+t281;
float t294=t293+t285;
float t295=-t92+t275;
float t296=t295+-t286;
float t297=t296+t287;
float t298=-t54+-t51;
float t299=t298+t288;
float t300=t299+-t290;
float t301=t290+t291;
float t302=-t292+t294;
float t303=-t143+t302;
float t304=-t139+t141;
float t305=t304+t303;
float t306=t130+t127;
float t307=t306+t260;
float t308=t113+t116;
float t309=t308+t297;
float t310=t110+-t226;
float t311=t104+t310;
float t312=-t89+t270;
float t313=t312+t300;
float t314=-t81+t228;
float t315=t314+t307;
float t316=-t74+t232;
float t317=t316+t315;
float t318=-t53+t182;
float t319=t318+t301;
float t320=t40+t37;
float t321=-t1+-t4;
float t322=t321+t273;
float t323=t322+-t317;
float t324=-t160+t162;
float t325=-t145+t191;
float t326=t325+-t294;
float t327=t326+t305;
float t328=t142+t305;
float t329=t328+-t309;
float t330=-t140+-t303;
float t331=t131+-t279;
float t332=t108+t311;
float t333=t332+t313;
float t334=t98+-t227;
float t335=t97+-t100;
float t336=-t95+-t91;
float t337=t336+t272;
float t338=t337+t286;
float t339=-t88+t267;
float t340=t339+t319;
float t341=-t82+-t230;
float t342=t341+t320;
float t343=t342+t331;
float t344=-t75+-t234;
float t345=t344+t343;
float t346=t62+-t64;
float t347=-t45+t42;
float t348=t347+t207;
float t349=t348+t258;
float t350=-t34+t37;
float t351=t350+-t35;
float t352=-t31+t28;
float t353=t352+t292;
float t354=-t25+t208;
float t355=t354+-t249;
float t356=-t23+t210;
float t357=-t19+-t16;
float t358=t357+-t277;
float t359=t13+-t16;
float t360=t2+-t323;
float t361=t360+t345;
float t362=-t109+-t248;
float t363=t362+-t333;
float t364=t214+t358;
float t365=-t177+-t190;
float t366=t365+-t329;
float t367=t175+-t178;
float t368=t367+-t330;
float t369=t168+t338;
float t370=t369+t340;
float t371=-t166+-t164;
float t372=t371+t324;
float t373=t372+t327;
float t374=t373+t353;
float t375=t161+t355;
float t376=t375+t368;
float t377=-t159+-t183;
float t378=t377+-t300;
float t379=t114+t283;
float t380=-t106+-t246;
float t381=t380+t333;
float t382=t102+t334;
float t383=t382+t335;
float t384=t383+t355;
float t385=t101+t349;
float t386=-t96+-t93;
float t387=t386+t313;
float t388=t68+t66;
float t389=t388+-t255;
float t390=t389+t346;
float t391=t59+-t343;
float t392=t391+t358;
float t393=-t43+t236;
float t394=t393+t263;
float t395=t394+t356;
float t396=-t39+t262;
float t397=t396+t351;
float t398=t36+-t245;
float t399=t398+t351;
float t400=t32+-t307;
float t401=t18+t14;
float t402=t401+t265;
float t403=t402+t359;
float t404=t17+-t327;
float t405=t404+t361;
float t406=t405+-t387;
float t407=-t12+-t345;
float t408=-t11+t407;
float t409=-t9+t10;
float t410=t409+t317;
float t411=t410+-t407;
float t412=t6+-t8;
float t413=-t3+t323;
float t414=-t170+t266;
float t415=t414+t370;
float t416=t120+t123;
float t417=t416+-t301;
float t418=t417+t356;
float t419=t148+t239;
float t420=t419+-t413;
float t421=-t65+t63;
float t422=t421+t297;
float t423=t422+t346;
float t424=t237+t309;
float t425=t424+t400;
float t426=-t163+-t324;
float t427=t426+t366;
float t428=t427+t376;
float t429=-t171+-t288;
float t430=t429+t370;
float t431=t430+t387;
float t432=t431+t390;
float t433=t122+t211;
float t434=t433+t243;
float t435=t434+-t291;
float t436=t435+t374;
float t437=t349+t374;
float t438=t353+t390;
float t439=t438+t412;
float t440=t150+-t217;
float t441=t440+t241;
float t442=t441+-t320;
float t443=t442+t361;
float t444=t443+-t412;
float t445=-t66+t63;
float t446=t445+t219;
float t447=t446+t285;
float t448=t33+t225;
float t449=t448+t302;
float t450=t449+-t331;
float t451=t450+t400;
float t452=-t164+-t213;
float t453=t452+t376;
float t454=t381+t399;
float t455=t155+t378;
float t456=t455+-t399;
float t457=-t99+t251;
float t458=t457+t335;
float t459=t458+t385;
float t460=t459+-t395;
float t461=-t15+t359;
float t462=t461+-t379;
float t463=t462+t381;
float t464=t463+t406;
float t465=t464+t408;
float t466=t465+t413;
float t467=-t107+-t287;
float t468=t467+-t310;
float t469=-t57+t193;
float t470=t469+t329;
float t471=t470+t392;
float t472=t364+-t366;
float t473=-t340+t363;
float t474=t158+-t201;
float t475=t474+t319;
float t476=t475+-t378;
float t477=t203+t252;
float t478=t477+t334;
float t479=t478+-t385;
float t480=t14+t199;
float t481=t480+t338;
float t482=t481+t363;
float t483=t482+-t406;
float t484=t483+t411;
float t485=t384+t397;
float t486=t485+-t411;
float t487=t105+t109;
float t488=t487+-t268;
float t489=t488+t311;
float t490=t489+t384;
float t491=t56+t315;
float t492=t491+t330;
float t493=t492+-t392;
float t494=t493+-t397;
float t495=t494+t403;
float t496=-t364+-t368;
float t497=t496+t403;
f[0]=t415;
f[1]=t418;
f[2]=t395;
f[3]=t379;
f[4]=t420;
f[5]=t423;
f[6]=t425;
f[7]=t428;
f[8]=t432;
f[9]=t436;
f[10]=t437;
f[11]=t439;
f[12]=t444;
f[13]=t447;
f[14]=t451;
f[15]=t453;
f[16]=t454;
f[17]=t456;
f[18]=t460;
f[19]=t466;
f[20]=-t408;
f[21]=t468;
f[22]=t471;
f[23]=t472;
f[24]=t473;
f[25]=t476;
f[26]=t479;
f[27]=t484;
f[28]=t486;
f[29]=t490;
f[30]=t495;
f[31]=t497;
}
    #pragma unroll
    for(int i=0;i<32;i++){
        float v=basis<1>(f[i],row,col);
        if(q<8)Y[blockIdx.y*m*4096+base+(i/8)*4*256+(i%8)*32]=v;
    }
}

__global__ void map22(const float* __restrict__ X, __half* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%2*8+tid%8,row=tid/64%4,r=tid/256;
    int base=(r*16+row)*384+16*col+q;
    int pos=(row*m+r)*64+16*col+q;
    float f[24];

    #pragma unroll
    for(int i=0;i<24;i++)f[i]=basis<0>(q<16?X[blockIdx.y*m*6144+base+(i/6)*4*384+(i%6)*64]:0.f,row,col);
    if(q<16)
{
float t1=f[0];
float t2=f[1];
float t3=f[2];
float t4=f[3];
float t5=f[4];
float t6=f[5];
float t7=f[6];
float t8=f[7];
float t9=f[8];
float t10=f[9];
float t11=f[10];
float t12=f[11];
float t13=f[12];
float t14=f[13];
float t15=f[14];
float t16=f[15];
float t17=f[16];
float t18=f[17];
float t19=f[18];
float t20=f[19];
float t21=f[20];
float t22=f[21];
float t23=f[22];
float t24=f[23];
float t25=t4+-t16;
float t26=t3+-t15;
float t27=t9+-t21;
float t28=t11+-t12;
float t29=t6+t28;
float t30=t5+-t29;
float t31=t6+-t12;
float t32=t14+-t16;
float t33=t13+-t15;
float t34=t19+-t21;
float t35=t6+-t18;
float t36=t5+-t17;
float t37=t11+-t23;
float t38=t7+-t8;
float t39=t2+t38;
float t40=t1+-t39;
float t41=t2+-t8;
float t42=t14+t18;
float t43=t13+t17;
float t44=t19+t23;
float t45=-t16+t42;
float t46=-t15+t43;
float t47=-t21+t44;
float t48=t4+t32;
float t49=t3+t33;
float t50=t9+t34;
float t51=t6+-t42;
float t52=t5+-t43;
float t53=t11+-t44;
float t54=t9+-t10;
float t55=t4+t54;
float t56=t3+-t55;
float t57=t4+-t10;
float t58=t2+t51;
float t59=t1+t52;
float t60=t7+t53;
float t61=t19+-t20;
float t62=t14+t61;
float t63=t13+-t62;
float t64=t14+-t20;
float t65=t22+t32;
float t66=-t12+t35;
float t67=t6+t32;
float t68=t5+t33;
float t69=t11+t34;
float t70=-t20+t65;
float t71=t2+-t48;
float t72=t1+-t49;
float t73=t7+-t50;
float t74=t4+-t42;
float t75=t3+-t43;
float t76=t9+-t44;
float t77=t24+t66;
float t78=t58+-t74;
float t79=t59+-t75;
float t80=t60+-t76;
float t81=t57+t70;
float t82=-t64+t77;
float t83=t41+t82;
float t84=-t64+t81;
float t85=t31+t70;
float t86=t34+t70;
float t87=t33+-t86;
float t88=t41+-t81;
float t89=t37+t77;
float t90=t36+-t89;
float t91=t85+t88;
float t92=t31+-t82;
float t93=-t77+t85;
float t94=t50+t81;
float t95=t49+-t94;
float t96=t53+t82;
float t97=t52+-t96;
float t98=t39+t96;
float t99=t40+t97;
float t100=t27+t84;
float t101=t26+-t100;
float t102=t29+t86;
float t103=t30+t87;
float t104=-t32+t86;
float t105=t39+-t94;
float t106=t40+-t95;
float t107=t57+-t92;
float t108=-t35+t89;
float t109=t80+t91;
float t110=t79+-t109;
float t111=t29+-t96;
float t112=t30+-t97;
float t113=t47+t93;
float t114=t46+-t113;
float t115=-t48+t94;
float t116=-t51+t96;
float t117=t38+t116;
float t118=-t25+t100;
float t119=t28+t104;
float t120=t38+-t115;
float t121=t55+-t111;
float t122=t56+-t112;
float t123=-t78+t109;
float t124=t28+-t116;
float t125=-t45+t113;
float t126=t54+-t124;
Y[pos+(blockIdx.y*140+0)*m*256]=t25;
Y[pos+(blockIdx.y*140+1)*m*256]=t118;
Y[pos+(blockIdx.y*140+2)*m*256]=t100;
Y[pos+(blockIdx.y*140+3)*m*256]=t101;
Y[pos+(blockIdx.y*140+4)*m*256]=t84;
Y[pos+(blockIdx.y*140+5)*m*256]=t26;
Y[pos+(blockIdx.y*140+6)*m*256]=t27;
Y[pos+(blockIdx.y*140+7)*m*256]=-t67;
Y[pos+(blockIdx.y*140+8)*m*256]=-t119;
Y[pos+(blockIdx.y*140+9)*m*256]=-t102;
Y[pos+(blockIdx.y*140+10)*m*256]=-t103;
Y[pos+(blockIdx.y*140+11)*m*256]=-t85;
Y[pos+(blockIdx.y*140+12)*m*256]=-t68;
Y[pos+(blockIdx.y*140+13)*m*256]=-t69;
Y[pos+(blockIdx.y*140+14)*m*256]=-t6;
Y[pos+(blockIdx.y*140+15)*m*256]=-t28;
Y[pos+(blockIdx.y*140+16)*m*256]=-t29;
Y[pos+(blockIdx.y*140+17)*m*256]=-t30;
Y[pos+(blockIdx.y*140+18)*m*256]=-t31;
Y[pos+(blockIdx.y*140+19)*m*256]=-t5;
Y[pos+(blockIdx.y*140+20)*m*256]=-t11;
Y[pos+(blockIdx.y*140+21)*m*256]=t32;
Y[pos+(blockIdx.y*140+22)*m*256]=t104;
Y[pos+(blockIdx.y*140+23)*m*256]=t86;
Y[pos+(blockIdx.y*140+24)*m*256]=t87;
Y[pos+(blockIdx.y*140+25)*m*256]=t70;
Y[pos+(blockIdx.y*140+26)*m*256]=t33;
Y[pos+(blockIdx.y*140+27)*m*256]=t34;
Y[pos+(blockIdx.y*140+28)*m*256]=t71;
Y[pos+(blockIdx.y*140+29)*m*256]=t120;
Y[pos+(blockIdx.y*140+30)*m*256]=t105;
Y[pos+(blockIdx.y*140+31)*m*256]=t106;
Y[pos+(blockIdx.y*140+32)*m*256]=t88;
Y[pos+(blockIdx.y*140+33)*m*256]=t72;
Y[pos+(blockIdx.y*140+34)*m*256]=t73;
Y[pos+(blockIdx.y*140+35)*m*256]=t74;
Y[pos+(blockIdx.y*140+36)*m*256]=t126;
Y[pos+(blockIdx.y*140+37)*m*256]=t121;
Y[pos+(blockIdx.y*140+38)*m*256]=t122;
Y[pos+(blockIdx.y*140+39)*m*256]=t107;
Y[pos+(blockIdx.y*140+40)*m*256]=t75;
Y[pos+(blockIdx.y*140+41)*m*256]=t76;
Y[pos+(blockIdx.y*140+42)*m*256]=-t35;
Y[pos+(blockIdx.y*140+43)*m*256]=-t108;
Y[pos+(blockIdx.y*140+44)*m*256]=-t89;
Y[pos+(blockIdx.y*140+45)*m*256]=-t90;
Y[pos+(blockIdx.y*140+46)*m*256]=-t77;
Y[pos+(blockIdx.y*140+47)*m*256]=-t36;
Y[pos+(blockIdx.y*140+48)*m*256]=-t37;
Y[pos+(blockIdx.y*140+49)*m*256]=t2;
Y[pos+(blockIdx.y*140+50)*m*256]=t38;
Y[pos+(blockIdx.y*140+51)*m*256]=t39;
Y[pos+(blockIdx.y*140+52)*m*256]=t40;
Y[pos+(blockIdx.y*140+53)*m*256]=t41;
Y[pos+(blockIdx.y*140+54)*m*256]=t1;
Y[pos+(blockIdx.y*140+55)*m*256]=t7;
Y[pos+(blockIdx.y*140+56)*m*256]=-t78;
Y[pos+(blockIdx.y*140+57)*m*256]=-t123;
Y[pos+(blockIdx.y*140+58)*m*256]=-t109;
Y[pos+(blockIdx.y*140+59)*m*256]=-t110;
Y[pos+(blockIdx.y*140+60)*m*256]=-t91;
Y[pos+(blockIdx.y*140+61)*m*256]=-t79;
Y[pos+(blockIdx.y*140+62)*m*256]=-t80;
Y[pos+(blockIdx.y*140+63)*m*256]=t42;
Y[pos+(blockIdx.y*140+64)*m*256]=t124;
Y[pos+(blockIdx.y*140+65)*m*256]=t111;
Y[pos+(blockIdx.y*140+66)*m*256]=t112;
Y[pos+(blockIdx.y*140+67)*m*256]=t92;
Y[pos+(blockIdx.y*140+68)*m*256]=t43;
Y[pos+(blockIdx.y*140+69)*m*256]=t44;
Y[pos+(blockIdx.y*140+70)*m*256]=-t45;
Y[pos+(blockIdx.y*140+71)*m*256]=-t125;
Y[pos+(blockIdx.y*140+72)*m*256]=-t113;
Y[pos+(blockIdx.y*140+73)*m*256]=-t114;
Y[pos+(blockIdx.y*140+74)*m*256]=-t93;
Y[pos+(blockIdx.y*140+75)*m*256]=-t46;
Y[pos+(blockIdx.y*140+76)*m*256]=-t47;
Y[pos+(blockIdx.y*140+77)*m*256]=-t35;
Y[pos+(blockIdx.y*140+78)*m*256]=-t108;
Y[pos+(blockIdx.y*140+79)*m*256]=-t89;
Y[pos+(blockIdx.y*140+80)*m*256]=-t90;
Y[pos+(blockIdx.y*140+81)*m*256]=-t77;
Y[pos+(blockIdx.y*140+82)*m*256]=-t36;
Y[pos+(blockIdx.y*140+83)*m*256]=-t37;
Y[pos+(blockIdx.y*140+84)*m*256]=t48;
Y[pos+(blockIdx.y*140+85)*m*256]=t115;
Y[pos+(blockIdx.y*140+86)*m*256]=t94;
Y[pos+(blockIdx.y*140+87)*m*256]=t95;
Y[pos+(blockIdx.y*140+88)*m*256]=t81;
Y[pos+(blockIdx.y*140+89)*m*256]=t49;
Y[pos+(blockIdx.y*140+90)*m*256]=t50;
Y[pos+(blockIdx.y*140+91)*m*256]=-t51;
Y[pos+(blockIdx.y*140+92)*m*256]=-t116;
Y[pos+(blockIdx.y*140+93)*m*256]=-t96;
Y[pos+(blockIdx.y*140+94)*m*256]=-t97;
Y[pos+(blockIdx.y*140+95)*m*256]=-t82;
Y[pos+(blockIdx.y*140+96)*m*256]=-t52;
Y[pos+(blockIdx.y*140+97)*m*256]=-t53;
Y[pos+(blockIdx.y*140+98)*m*256]=-t6;
Y[pos+(blockIdx.y*140+99)*m*256]=-t28;
Y[pos+(blockIdx.y*140+100)*m*256]=-t29;
Y[pos+(blockIdx.y*140+101)*m*256]=-t30;
Y[pos+(blockIdx.y*140+102)*m*256]=-t31;
Y[pos+(blockIdx.y*140+103)*m*256]=-t5;
Y[pos+(blockIdx.y*140+104)*m*256]=-t11;
Y[pos+(blockIdx.y*140+105)*m*256]=t4;
Y[pos+(blockIdx.y*140+106)*m*256]=t54;
Y[pos+(blockIdx.y*140+107)*m*256]=t55;
Y[pos+(blockIdx.y*140+108)*m*256]=t56;
Y[pos+(blockIdx.y*140+109)*m*256]=t57;
Y[pos+(blockIdx.y*140+110)*m*256]=t3;
Y[pos+(blockIdx.y*140+111)*m*256]=t9;
Y[pos+(blockIdx.y*140+112)*m*256]=t25;
Y[pos+(blockIdx.y*140+113)*m*256]=t118;
Y[pos+(blockIdx.y*140+114)*m*256]=t100;
Y[pos+(blockIdx.y*140+115)*m*256]=t101;
Y[pos+(blockIdx.y*140+116)*m*256]=t84;
Y[pos+(blockIdx.y*140+117)*m*256]=t26;
Y[pos+(blockIdx.y*140+118)*m*256]=t27;
Y[pos+(blockIdx.y*140+119)*m*256]=t58;
Y[pos+(blockIdx.y*140+120)*m*256]=t117;
Y[pos+(blockIdx.y*140+121)*m*256]=t98;
Y[pos+(blockIdx.y*140+122)*m*256]=t99;
Y[pos+(blockIdx.y*140+123)*m*256]=t83;
Y[pos+(blockIdx.y*140+124)*m*256]=t59;
Y[pos+(blockIdx.y*140+125)*m*256]=t60;
Y[pos+(blockIdx.y*140+126)*m*256]=t14;
Y[pos+(blockIdx.y*140+127)*m*256]=t61;
Y[pos+(blockIdx.y*140+128)*m*256]=t62;
Y[pos+(blockIdx.y*140+129)*m*256]=t63;
Y[pos+(blockIdx.y*140+130)*m*256]=t64;
Y[pos+(blockIdx.y*140+131)*m*256]=t13;
Y[pos+(blockIdx.y*140+132)*m*256]=t19;
Y[pos+(blockIdx.y*140+133)*m*256]=t4;
Y[pos+(blockIdx.y*140+134)*m*256]=t54;
Y[pos+(blockIdx.y*140+135)*m*256]=t55;
Y[pos+(blockIdx.y*140+136)*m*256]=t56;
Y[pos+(blockIdx.y*140+137)*m*256]=t57;
Y[pos+(blockIdx.y*140+138)*m*256]=t3;
Y[pos+(blockIdx.y*140+139)*m*256]=t9;
}}

__global__ void map23(const __half* __restrict__ X, float* __restrict__ Y,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int col=(tid/8)%4,q=tid/32%1*8+tid%8,row=tid/32%4,r=tid/128;
    int base=(r*16+row)*256+8*col+q;
    int pos=(row*m+r)*32+8*col+q;
    float f[32];
{
float t1=q<8?__half2float(X[pos+(blockIdx.y*140+0)*m*128]):0.f;
float t2=q<8?__half2float(X[pos+(blockIdx.y*140+1)*m*128]):0.f;
float t3=q<8?__half2float(X[pos+(blockIdx.y*140+2)*m*128]):0.f;
float t4=q<8?__half2float(X[pos+(blockIdx.y*140+3)*m*128]):0.f;
float t5=q<8?__half2float(X[pos+(blockIdx.y*140+4)*m*128]):0.f;
float t6=q<8?__half2float(X[pos+(blockIdx.y*140+5)*m*128]):0.f;
float t7=q<8?__half2float(X[pos+(blockIdx.y*140+6)*m*128]):0.f;
float t8=q<8?__half2float(X[pos+(blockIdx.y*140+7)*m*128]):0.f;
float t9=q<8?__half2float(X[pos+(blockIdx.y*140+8)*m*128]):0.f;
float t10=q<8?__half2float(X[pos+(blockIdx.y*140+9)*m*128]):0.f;
float t11=q<8?__half2float(X[pos+(blockIdx.y*140+10)*m*128]):0.f;
float t12=q<8?__half2float(X[pos+(blockIdx.y*140+11)*m*128]):0.f;
float t13=q<8?__half2float(X[pos+(blockIdx.y*140+12)*m*128]):0.f;
float t14=q<8?__half2float(X[pos+(blockIdx.y*140+13)*m*128]):0.f;
float t15=q<8?__half2float(X[pos+(blockIdx.y*140+14)*m*128]):0.f;
float t16=q<8?__half2float(X[pos+(blockIdx.y*140+15)*m*128]):0.f;
float t17=q<8?__half2float(X[pos+(blockIdx.y*140+16)*m*128]):0.f;
float t18=q<8?__half2float(X[pos+(blockIdx.y*140+17)*m*128]):0.f;
float t19=q<8?__half2float(X[pos+(blockIdx.y*140+18)*m*128]):0.f;
float t20=q<8?__half2float(X[pos+(blockIdx.y*140+19)*m*128]):0.f;
float t21=q<8?__half2float(X[pos+(blockIdx.y*140+20)*m*128]):0.f;
float t22=q<8?__half2float(X[pos+(blockIdx.y*140+21)*m*128]):0.f;
float t23=q<8?__half2float(X[pos+(blockIdx.y*140+22)*m*128]):0.f;
float t24=q<8?__half2float(X[pos+(blockIdx.y*140+23)*m*128]):0.f;
float t25=q<8?__half2float(X[pos+(blockIdx.y*140+24)*m*128]):0.f;
float t26=q<8?__half2float(X[pos+(blockIdx.y*140+25)*m*128]):0.f;
float t27=q<8?__half2float(X[pos+(blockIdx.y*140+26)*m*128]):0.f;
float t28=q<8?__half2float(X[pos+(blockIdx.y*140+27)*m*128]):0.f;
float t29=q<8?__half2float(X[pos+(blockIdx.y*140+28)*m*128]):0.f;
float t30=q<8?__half2float(X[pos+(blockIdx.y*140+29)*m*128]):0.f;
float t31=q<8?__half2float(X[pos+(blockIdx.y*140+30)*m*128]):0.f;
float t32=q<8?__half2float(X[pos+(blockIdx.y*140+31)*m*128]):0.f;
float t33=q<8?__half2float(X[pos+(blockIdx.y*140+32)*m*128]):0.f;
float t34=q<8?__half2float(X[pos+(blockIdx.y*140+33)*m*128]):0.f;
float t35=q<8?__half2float(X[pos+(blockIdx.y*140+34)*m*128]):0.f;
float t36=q<8?__half2float(X[pos+(blockIdx.y*140+35)*m*128]):0.f;
float t37=q<8?__half2float(X[pos+(blockIdx.y*140+36)*m*128]):0.f;
float t38=q<8?__half2float(X[pos+(blockIdx.y*140+37)*m*128]):0.f;
float t39=q<8?__half2float(X[pos+(blockIdx.y*140+38)*m*128]):0.f;
float t40=q<8?__half2float(X[pos+(blockIdx.y*140+39)*m*128]):0.f;
float t41=q<8?__half2float(X[pos+(blockIdx.y*140+40)*m*128]):0.f;
float t42=q<8?__half2float(X[pos+(blockIdx.y*140+41)*m*128]):0.f;
float t43=q<8?__half2float(X[pos+(blockIdx.y*140+42)*m*128]):0.f;
float t44=q<8?__half2float(X[pos+(blockIdx.y*140+43)*m*128]):0.f;
float t45=q<8?__half2float(X[pos+(blockIdx.y*140+44)*m*128]):0.f;
float t46=q<8?__half2float(X[pos+(blockIdx.y*140+45)*m*128]):0.f;
float t47=q<8?__half2float(X[pos+(blockIdx.y*140+46)*m*128]):0.f;
float t48=q<8?__half2float(X[pos+(blockIdx.y*140+47)*m*128]):0.f;
float t49=q<8?__half2float(X[pos+(blockIdx.y*140+48)*m*128]):0.f;
float t50=q<8?__half2float(X[pos+(blockIdx.y*140+49)*m*128]):0.f;
float t51=q<8?__half2float(X[pos+(blockIdx.y*140+50)*m*128]):0.f;
float t52=q<8?__half2float(X[pos+(blockIdx.y*140+51)*m*128]):0.f;
float t53=q<8?__half2float(X[pos+(blockIdx.y*140+52)*m*128]):0.f;
float t54=q<8?__half2float(X[pos+(blockIdx.y*140+53)*m*128]):0.f;
float t55=q<8?__half2float(X[pos+(blockIdx.y*140+54)*m*128]):0.f;
float t56=q<8?__half2float(X[pos+(blockIdx.y*140+55)*m*128]):0.f;
float t57=q<8?__half2float(X[pos+(blockIdx.y*140+56)*m*128]):0.f;
float t58=q<8?__half2float(X[pos+(blockIdx.y*140+57)*m*128]):0.f;
float t59=q<8?__half2float(X[pos+(blockIdx.y*140+58)*m*128]):0.f;
float t60=q<8?__half2float(X[pos+(blockIdx.y*140+59)*m*128]):0.f;
float t61=q<8?__half2float(X[pos+(blockIdx.y*140+60)*m*128]):0.f;
float t62=q<8?__half2float(X[pos+(blockIdx.y*140+61)*m*128]):0.f;
float t63=q<8?__half2float(X[pos+(blockIdx.y*140+62)*m*128]):0.f;
float t64=q<8?__half2float(X[pos+(blockIdx.y*140+63)*m*128]):0.f;
float t65=q<8?__half2float(X[pos+(blockIdx.y*140+64)*m*128]):0.f;
float t66=q<8?__half2float(X[pos+(blockIdx.y*140+65)*m*128]):0.f;
float t67=q<8?__half2float(X[pos+(blockIdx.y*140+66)*m*128]):0.f;
float t68=q<8?__half2float(X[pos+(blockIdx.y*140+67)*m*128]):0.f;
float t69=q<8?__half2float(X[pos+(blockIdx.y*140+68)*m*128]):0.f;
float t70=q<8?__half2float(X[pos+(blockIdx.y*140+69)*m*128]):0.f;
float t71=q<8?__half2float(X[pos+(blockIdx.y*140+70)*m*128]):0.f;
float t72=q<8?__half2float(X[pos+(blockIdx.y*140+71)*m*128]):0.f;
float t73=q<8?__half2float(X[pos+(blockIdx.y*140+72)*m*128]):0.f;
float t74=q<8?__half2float(X[pos+(blockIdx.y*140+73)*m*128]):0.f;
float t75=q<8?__half2float(X[pos+(blockIdx.y*140+74)*m*128]):0.f;
float t76=q<8?__half2float(X[pos+(blockIdx.y*140+75)*m*128]):0.f;
float t77=q<8?__half2float(X[pos+(blockIdx.y*140+76)*m*128]):0.f;
float t78=q<8?__half2float(X[pos+(blockIdx.y*140+77)*m*128]):0.f;
float t79=q<8?__half2float(X[pos+(blockIdx.y*140+78)*m*128]):0.f;
float t80=q<8?__half2float(X[pos+(blockIdx.y*140+79)*m*128]):0.f;
float t81=q<8?__half2float(X[pos+(blockIdx.y*140+80)*m*128]):0.f;
float t82=q<8?__half2float(X[pos+(blockIdx.y*140+81)*m*128]):0.f;
float t83=q<8?__half2float(X[pos+(blockIdx.y*140+82)*m*128]):0.f;
float t84=q<8?__half2float(X[pos+(blockIdx.y*140+83)*m*128]):0.f;
float t85=q<8?__half2float(X[pos+(blockIdx.y*140+84)*m*128]):0.f;
float t86=q<8?__half2float(X[pos+(blockIdx.y*140+85)*m*128]):0.f;
float t87=q<8?__half2float(X[pos+(blockIdx.y*140+86)*m*128]):0.f;
float t88=q<8?__half2float(X[pos+(blockIdx.y*140+87)*m*128]):0.f;
float t89=q<8?__half2float(X[pos+(blockIdx.y*140+88)*m*128]):0.f;
float t90=q<8?__half2float(X[pos+(blockIdx.y*140+89)*m*128]):0.f;
float t91=q<8?__half2float(X[pos+(blockIdx.y*140+90)*m*128]):0.f;
float t92=q<8?__half2float(X[pos+(blockIdx.y*140+91)*m*128]):0.f;
float t93=q<8?__half2float(X[pos+(blockIdx.y*140+92)*m*128]):0.f;
float t94=q<8?__half2float(X[pos+(blockIdx.y*140+93)*m*128]):0.f;
float t95=q<8?__half2float(X[pos+(blockIdx.y*140+94)*m*128]):0.f;
float t96=q<8?__half2float(X[pos+(blockIdx.y*140+95)*m*128]):0.f;
float t97=q<8?__half2float(X[pos+(blockIdx.y*140+96)*m*128]):0.f;
float t98=q<8?__half2float(X[pos+(blockIdx.y*140+97)*m*128]):0.f;
float t99=q<8?__half2float(X[pos+(blockIdx.y*140+98)*m*128]):0.f;
float t100=q<8?__half2float(X[pos+(blockIdx.y*140+99)*m*128]):0.f;
float t101=q<8?__half2float(X[pos+(blockIdx.y*140+100)*m*128]):0.f;
float t102=q<8?__half2float(X[pos+(blockIdx.y*140+101)*m*128]):0.f;
float t103=q<8?__half2float(X[pos+(blockIdx.y*140+102)*m*128]):0.f;
float t104=q<8?__half2float(X[pos+(blockIdx.y*140+103)*m*128]):0.f;
float t105=q<8?__half2float(X[pos+(blockIdx.y*140+104)*m*128]):0.f;
float t106=q<8?__half2float(X[pos+(blockIdx.y*140+105)*m*128]):0.f;
float t107=q<8?__half2float(X[pos+(blockIdx.y*140+106)*m*128]):0.f;
float t108=q<8?__half2float(X[pos+(blockIdx.y*140+107)*m*128]):0.f;
float t109=q<8?__half2float(X[pos+(blockIdx.y*140+108)*m*128]):0.f;
float t110=q<8?__half2float(X[pos+(blockIdx.y*140+109)*m*128]):0.f;
float t111=q<8?__half2float(X[pos+(blockIdx.y*140+110)*m*128]):0.f;
float t112=q<8?__half2float(X[pos+(blockIdx.y*140+111)*m*128]):0.f;
float t113=q<8?__half2float(X[pos+(blockIdx.y*140+112)*m*128]):0.f;
float t114=q<8?__half2float(X[pos+(blockIdx.y*140+113)*m*128]):0.f;
float t115=q<8?__half2float(X[pos+(blockIdx.y*140+114)*m*128]):0.f;
float t116=q<8?__half2float(X[pos+(blockIdx.y*140+115)*m*128]):0.f;
float t117=q<8?__half2float(X[pos+(blockIdx.y*140+116)*m*128]):0.f;
float t118=q<8?__half2float(X[pos+(blockIdx.y*140+117)*m*128]):0.f;
float t119=q<8?__half2float(X[pos+(blockIdx.y*140+118)*m*128]):0.f;
float t120=q<8?__half2float(X[pos+(blockIdx.y*140+119)*m*128]):0.f;
float t121=q<8?__half2float(X[pos+(blockIdx.y*140+120)*m*128]):0.f;
float t122=q<8?__half2float(X[pos+(blockIdx.y*140+121)*m*128]):0.f;
float t123=q<8?__half2float(X[pos+(blockIdx.y*140+122)*m*128]):0.f;
float t124=q<8?__half2float(X[pos+(blockIdx.y*140+123)*m*128]):0.f;
float t125=q<8?__half2float(X[pos+(blockIdx.y*140+124)*m*128]):0.f;
float t126=q<8?__half2float(X[pos+(blockIdx.y*140+125)*m*128]):0.f;
float t127=q<8?__half2float(X[pos+(blockIdx.y*140+126)*m*128]):0.f;
float t128=q<8?__half2float(X[pos+(blockIdx.y*140+127)*m*128]):0.f;
float t129=q<8?__half2float(X[pos+(blockIdx.y*140+128)*m*128]):0.f;
float t130=q<8?__half2float(X[pos+(blockIdx.y*140+129)*m*128]):0.f;
float t131=q<8?__half2float(X[pos+(blockIdx.y*140+130)*m*128]):0.f;
float t132=q<8?__half2float(X[pos+(blockIdx.y*140+131)*m*128]):0.f;
float t133=q<8?__half2float(X[pos+(blockIdx.y*140+132)*m*128]):0.f;
float t134=q<8?__half2float(X[pos+(blockIdx.y*140+133)*m*128]):0.f;
float t135=q<8?__half2float(X[pos+(blockIdx.y*140+134)*m*128]):0.f;
float t136=q<8?__half2float(X[pos+(blockIdx.y*140+135)*m*128]):0.f;
float t137=q<8?__half2float(X[pos+(blockIdx.y*140+136)*m*128]):0.f;
float t138=q<8?__half2float(X[pos+(blockIdx.y*140+137)*m*128]):0.f;
float t139=q<8?__half2float(X[pos+(blockIdx.y*140+138)*m*128]):0.f;
float t140=q<8?__half2float(X[pos+(blockIdx.y*140+139)*m*128]):0.f;
float t141=-t93+t100;
float t142=t37+t2;
float t143=-t8+t15;
float t144=-t135+t142;
float t145=t108+t106;
float t146=t145+t144;
float t147=-t105+-t140;
float t148=-t101+-t99;
float t149=t94+t92;
float t150=t149+t141;
float t151=t150+t148;
float t152=-t80+t79;
float t153=t152+-t78;
float t154=-t66+t65;
float t155=t154+-t64;
float t156=-t47+t153;
float t157=t45+t43;
float t158=-t38+-t36;
float t159=t158+t146;
float t160=t12+-t82;
float t161=t160+-t19;
float t162=-t10+t17;
float t163=t162+t143;
float t164=t163+t157;
float t165=t9+-t44;
float t166=t165+-t16;
float t167=-t3+-t1;
float t168=t136+t134;
float t169=t168+t147;
float t170=-t115+-t113;
float t171=-t112+-t144;
float t172=t171+t147;
float t173=t107+-t147;
float t174=-t96+t103;
float t175=t174+t151;
float t176=t175+t156;
float t177=-t89+-t138;
float t178=t177+t117;
float t179=t87+t85;
float t180=t179+t169;
float t181=t180+t170;
float t182=t181+t178;
float t183=-t86+t114;
float t184=t183+t173;
float t185=t184+t182;
float t186=t68+t155;
float t187=t186+t176;
float t188=-t57+t15;
float t189=t42+t172;
float t190=t40+-t110;
float t191=t190+t159;
float t192=t191+t187;
float t193=t26+t161;
float t194=-t24+-t22;
float t195=t194+t164;
float t196=t195+t193;
float t197=t23+t166;
float t198=t197+t185;
float t199=t198+t196;
float t200=-t20+-t99;
float t201=t14+t21;
float t202=-t13+-t104;
float t203=t202+t143;
float t204=-t11+t102;
float t205=t5+t167;
float t206=t205+t192;
float t207=t139+t134;
float t208=t131+t176;
float t209=-t129+-t127;
float t210=t209+t208;
float t211=t128+t185;
float t212=t211+t210;
float t213=-t124+-t156;
float t214=t213+t192;
float t215=t122+t120;
float t216=t215+t214;
float t217=-t121+-t2;
float t218=t217+t216;
float t219=-t118+-t113;
float t220=t111+t106;
float t221=-t98+-t141;
float t222=t97+t92;
float t223=t222+t200;
float t224=t95+t18;
float t225=t224+t151;
float t226=-t91+t182;
float t227=t90+t85;
float t228=t227+t207;
float t229=t88+t137;
float t230=t229+-t178;
float t231=t84+-t79;
float t232=t231+t7;
float t233=t232+t221;
float t234=-t83+-t78;
float t235=t234+t223;
float t236=-t81+t153;
float t237=t236+t225;
float t238=-t75+t161;
float t239=t238+-t187;
float t240=t239+t206;
float t241=t73+t71;
float t242=t241+t164;
float t243=t242+t240;
float t244=-t72+t166;
float t245=t244+t243;
float t246=t70+-t65;
float t247=t246+t189;
float t248=-t69+-t64;
float t249=-t67+t155;
float t250=t61+-t110;
float t251=t250+-t19;
float t252=-t59+t17;
float t253=t252+t146;
float t254=t253+t188;
float t255=t254+t251;
float t256=t58+-t16;
float t257=t256+-t142;
float t258=t257+t255;
float t259=-t54+-t138;
float t260=t259+t103;
float t261=t52+t50;
float t262=t261+t148;
float t263=t262+t169;
float t264=t263+t260;
float t265=-t51+t100;
float t266=t265+t173;
float t267=t266+t264;
float t268=-t49+t7;
float t269=t48+t43;
float t270=-t41+-t36;
float t271=t270+t220;
float t272=-t39+t109;
float t273=t272+t159;
float t274=-t33+-t117;
float t275=t274+t82;
float t276=t31+t29;
float t277=t276+-t157;
float t278=t277+-t170;
float t279=t278+t275;
float t280=-t30+-t114;
float t281=t280+t44;
float t282=t281+t279;
float t283=t28+t196;
float t284=t283+t201;
float t285=t284+t226;
float t286=-t27+-t22;
float t287=t286+t203;
float t288=t287+t228;
float t289=-t25+-t193;
float t290=t289+t199;
float t291=t290+t204;
float t292=t291+t230;
float t293=-t6+-t1;
float t294=t293+t271;
float t295=-t4+t167;
float t296=t295+t273;
float t297=t123+-t214;
float t298=t297+t218;
float t299=t298+t225;
float t300=t299+t249;
float t301=t300+t273;
float t302=t125+t120;
float t303=t302+t223;
float t304=t303+t248;
float t305=t304+t271;
float t306=t53+t137;
float t307=t306+t18;
float t308=t307+-t260;
float t309=t308+t267;
float t310=t55+t50;
float t311=t310+t200;
float t312=t311+t207;
float t313=-t60+t109;
float t314=t313+t102;
float t315=t314+-t251;
float t316=t315+t258;
float t317=-t62+-t104;
float t318=t317+t188;
float t319=t318+t220;
float t320=t32+-t275;
float t321=t320+t282;
float t322=t321+t292;
float t323=t34+t29;
float t324=t323+t288;
float t325=-t126+t216;
float t326=t325+t221;
float t327=t326+t247;
float t328=-t56+t264;
float t329=t63+t21;
float t330=t329+t172;
float t331=t330+t255;
float t332=t199+t282;
float t333=-t35+t279;
float t334=t333+t285;
float t335=t237+t249;
float t336=t335+t296;
float t337=t235+t248;
float t338=t337+t294;
float t339=-t130+-t116;
float t340=t339+-t208;
float t341=t340+t212;
float t342=t341+t230;
float t343=t342+t237;
float t344=-t132+-t127;
float t345=t344+t219;
float t346=t345+t228;
float t347=t346+t235;
float t348=t74+t46;
float t349=t348+t204;
float t350=t349+-t240;
float t351=t350+t245;
float t352=t351+t296;
float t353=t76+t71;
float t354=t353+t203;
float t355=t354+t269;
float t356=t355+t294;
float t357=-t116+t46;
float t358=t357+t292;
float t359=t219+t269;
float t360=t359+t288;
float t361=t206+t233;
float t362=t361+t247;
float t363=t133+t119;
float t364=t363+t210;
float t365=t364+t226;
float t366=t365+t233;
float t367=-t77+t189;
float t368=t367+t201;
float t369=t368+t243;
float t370=t369+t268;
float t371=t119+t268;
float t372=t371+t285;
f[0]=t301;
f[1]=t305;
f[2]=t309;
f[3]=t312;
f[4]=t316;
f[5]=t319;
f[6]=t322;
f[7]=t324;
f[8]=t218;
f[9]=t327;
f[10]=t267;
f[11]=t328;
f[12]=t258;
f[13]=t331;
f[14]=t332;
f[15]=t334;
f[16]=t336;
f[17]=t338;
f[18]=t343;
f[19]=t347;
f[20]=t352;
f[21]=t356;
f[22]=t358;
f[23]=t360;
f[24]=t206;
f[25]=t362;
f[26]=t212;
f[27]=t366;
f[28]=t245;
f[29]=t370;
f[30]=t199;
f[31]=t372;
}
    #pragma unroll
    for(int i=0;i<32;i++){
        float v=basis<1>(f[i],row,col);
        if(q<8)Y[blockIdx.y*m*4096+base+(i/8)*4*256+(i%8)*32]=v;
    }
}
extern "C" int map504(void*x,void*y,int m,int ng,int i,cudaStream_t st){
if(i==0)map0<<<dim3(m*2,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==1)map1<<<dim3(m*2,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==2)map2<<<dim3(m*2,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==3)map3<<<dim3(m*2,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==4)map4<<<dim3(m*4,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==5)map5<<<dim3(m*2,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==6)map6<<<dim3(m*2,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==7)map7<<<dim3(m*2,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==8)map8<<<dim3(m*4,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==9)map9<<<dim3(m*3,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==10)map10<<<dim3(m*2,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==11)map11<<<dim3(m*3,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==12)map12<<<dim3(m*7,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==13)map13<<<dim3(m*6,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==14)map14<<<dim3(m*7,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==15)map15<<<dim3(m*3,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==16)map16<<<dim3(m*7,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==17)map17<<<dim3(m*3,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==18)map18<<<dim3(m*4,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==19)map19<<<dim3(m*3,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==20)map20<<<dim3(m*3,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==21)map21<<<dim3(m*1,ng),128,0,st>>>((__half*)x,(float*)y,m);
if(i==22)map22<<<dim3(m*2,ng),128,0,st>>>((float*)x,(__half*)y,m);
if(i==23)map23<<<dim3(m*1,ng),128,0,st>>>((__half*)x,(float*)y,m);
return cudaGetLastError();}
__device__ __forceinline__ void mm409(float* z,unsigned a,unsigned b,unsigned c,unsigned d,unsigned w0,unsigned w1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(a),"r"(b),"r"(c),"r"(d),"r"(w0),"r"(w1));
}
template<int K,int N,int T,int SW,int P>
__global__ void mm(const __half2* __restrict__ X,const unsigned* __restrict__ W,const float* __restrict__ Bias,__half2* __restrict__ Y,int m){
    int tid=threadIdx.x,g=blockIdx.y,base=blockIdx.x*T;
    constexpr int lanes=14*T,LD=T+P,S=4*LD*K/2,D=4*T*N/2;
    extern __shared__ __align__(16) __half2 a[];
    X+=g*m*8*K;
    Y+=g*m*8*N;
    W+=g*49*K*N/2;
    Bias+=g*14*N;
    #pragma unroll
    for(int l=tid;l<4*T*K/2;l+=lanes){
        int k=l%(K/2),r=l/(K/2)%T,j=l/(T*K/2);
        auto v=X+((j/2*m+base+r)*4+j%2)*K/2+k;
        __half2 u=v[0],b=v[K],c=v[4*m*K],d=v[4*m*K+K],h=__hsub2(c,u);
        auto t=a+((j*(K/2)+k)/4*LD+r)*4+k%4;
        t[0]=u;t[S]=b;t[2*S]=__hsub2(b,h);t[3*S]=d;t[4*S]=c;t[5*S]=h;t[6*S]=__hsub2(d,h);
    }
    __syncthreads();
    int outer=tid/(2*T),lane=tid%4,col=tid/4%8,row=tid/32%(T/16)*16+col;
    constexpr int BN=N/8;
    unsigned vals[7][K/8][2];
    #pragma unroll
    for(int k=0;k<K/8;k++)for(int i=0;i<2;i++){
        auto t=a+outer*S+(k*LD+row+i*8)*4+lane;
        constexpr int step=LD*K/2;
        __half2 u=t[0],b=t[step],c=t[2*step],d=t[3*step],h=__hsub2(c,u);
        __half2 v[7]={u,b,__hsub2(b,h),d,c,h,__hsub2(d,h)};
        #pragma unroll
        for(int l=0;l<7;l++)vals[l][k][i]=*reinterpret_cast<unsigned*>(&v[l]);
    }
    float z[BN][4][4];
    auto weight=W+outer*7*K*N/2;
    #pragma unroll
    for(int n=0;n<BN;n++){
        float *p=z[n][0],*h=z[n][1],*q=z[n][2],*f=z[n][3];
        auto dot=[&](int l,float *dst){
            auto w=weight+(l*BN+n)*K*4+col*4+lane;
            #pragma unroll
            for(int k=0;k<K/8;k+=2)
                mm409(dst,vals[l][k][0],vals[l][k][1],vals[l][k+1][0],vals[l][k+1][1],w[k*32],w[(k+1)*32]);
        };
        auto b=Bias+outer*2*N+n*8+lane*2;
        #pragma unroll
        for(int i=0;i<4;i++){p[i]=b[i%2];q[i]=b[N+i%2];}
        dot(0,p);dot(4,q);
        #pragma unroll
        for(int i=0;i<4;i++)h[i]=p[i]+q[i];
        dot(1,p);dot(3,q);dot(5,h);
        #pragma unroll
        for(int i=0;i<4;i++)f[i]=h[i];
        dot(2,h);dot(6,f);
    }
    __syncthreads();
    #pragma unroll
    for(int n=0;n<BN;n++)for(int i=0;i<4;i++)for(int l=0;l<2;l++){
        int u=SW?(n*T+row+l*8)*4+lane:(row+l*8)*N/2+n*4+lane;
        a[outer*D+i*T*N/2+u]=__floats2half2_rn(z[n][i][2*l],z[n][i][2*l+1]);
    }
    __syncthreads();
    #pragma unroll
    for(int l=tid;l<D;l+=lanes){
        int n=l%(N/2),r=l/(N/2)%T,i=l/(T*N/2);
        auto t=a+(SW?(i*BN+n/4)*T*4+r*4+n%4:l);
        auto dst=Y+((base+r+i/2*m)*4+i%2)*N/2+n;
        __half2 p=t[0],q=t[D],h=t[2*D],f=t[3*D],u=t[4*D],v=t[5*D],w=t[6*D];
        __half2 g0=__hadd2(__hadd2(p,u),v);
        dst[0]=__hadd2(p,q);dst[N]=__hadd2(g0,h);
        dst[4*m*N]=__hadd2(f,u);dst[4*m*N+N]=__hadd2(g0,w);
    }
}
template<int K,int N,int T,int SW,int P>
int launch409(__half2*x,unsigned*w,float*b,__half2*y,int m,int G,cudaStream_t st){
    constexpr int A=(T+P)*K*28*2,B=T*N*28*2,s=(A>B?A:B);
    if(m%T)return -1;
    static int rc=cudaFuncSetAttribute(mm<K,N,T,SW,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,s);
    if(rc)return rc;
    mm<K,N,T,SW,P><<<dim3(m/T,G),14*T,s,st>>>(x,w,b,y,m);
    return cudaGetLastError();
}
using h2=__half2;
__device__ __forceinline__ void expand(h2 a,h2 b,h2 c,h2 d,h2* dst,int s){
    h2 t=__hsub2(c,a);
    dst[0]=a;dst[s]=b;dst[2*s]=__hsub2(b,t);dst[3*s]=d;dst[4*s]=c;dst[5*s]=t;dst[6*s]=__hsub2(d,t);
}
__device__ __forceinline__ unsigned bits(h2 x){return *reinterpret_cast<unsigned*>(&x);}
__device__ __forceinline__ void mma8(float* z,h2 a,h2 b,h2 w){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(bits(a)),"r"(bits(b)),"r"(bits(w)));
}
template<int K,int N,int F,int SW>
__global__ void prod(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m){
    int g=blockIdx.y,tid=threadIdx.x,outer=tid/32,base=blockIdx.x*16;
    constexpr int T=16,H=224,C=K/2,D=N/2,S=T*C,U=T*D,I=K/8,J=N/8,A=K%8,E=N%8;
    extern __shared__ __align__(16) h2 sh[];
    X+=g*m*16*C;
    Y+=g*m*16*D;
    W+=(g*7+outer)*7*K*D;
    B+=(g*7+outer)*2*N;
    #pragma unroll
    for(int j=tid;j<4*S;j+=H){
        int q=j/S,r=(j%S)/C,k=j%C;
        auto a=X+((q/2*m+base+r)*4+q%2)*C+k;
        expand(a[0],a[2*C],a[8*m*C],a[8*m*C+2*C],sh+j,4*S);
    }
    __syncthreads();
    auto cells=sh+28*S;
    #pragma unroll
    for(int j=tid;j<7*S;j+=H){
        int p=j/S,l=j%S;
        auto t=sh+p*4*S+l;
        int pos=SW?((l%C)/4*T+l/C)*4+(l%C)%4:l;
        expand(t[0],t[S],t[2*S],t[3*S],cells+p*7*S+pos,S);
    }
    __syncthreads();
    int lane=tid%32,r=lane/4,h=lane%4;
    auto get=[&](int l,int row,int k){
        return cells[(outer*7+l)*S+(SW?(k/4*T+row)*4+k%4:row*C+k)];
    };
    float z[4][J][4];
    float tail[4][4];
    auto dot=[&](int l,int dest){
        auto w=W+l*K*D;
        #pragma unroll
        for(int n=0;n<J;n++){
            auto q=z[dest][n];
            #pragma unroll
            for(int k=0;k<I;k++)mma8(q,get(l,r,4*k+h),get(l,r+8,4*k+h),w[((n*I+k)*8+r)*4+h]);
            if constexpr(A){
                #pragma unroll
                for(int i=0;i<A/2;i++){
                    h2 a=get(l,r,4*I+i),b=get(l,r+8,4*I+i);
                    auto w0=__half22float2(w[I*J*32+(2*i*J+n)*4+h]);
                    auto w1=__half22float2(w[I*J*32+((2*i+1)*J+n)*4+h]);
                    q[0]=__fmaf_rn(__half2float(a.x),w0.x,q[0]);q[1]=__fmaf_rn(__half2float(a.x),w0.y,q[1]);
                    q[2]=__fmaf_rn(__half2float(b.x),w0.x,q[2]);q[3]=__fmaf_rn(__half2float(b.x),w0.y,q[3]);
                    q[0]=__fmaf_rn(__half2float(a.y),w1.x,q[0]);q[1]=__fmaf_rn(__half2float(a.y),w1.y,q[1]);
                    q[2]=__fmaf_rn(__half2float(b.y),w1.x,q[2]);q[3]=__fmaf_rn(__half2float(b.y),w1.y,q[3]);
                }
            }
        }
        if constexpr(E){
            constexpr int NT=(E==2?1:2),L=T/NT;
            if(lane<L*(E/2)){
                int t=lane%L,n=lane/L;
                auto q=tail[dest];
                h2 y[NT];
                #pragma unroll
                for(int u=0;u<NT;u++)if constexpr(!F)y[u]=__floats2half2_rn(q[2*u],q[2*u+1]);
                #pragma unroll
                for(int k=0;k<C;k++){
                    auto u0=w[K*J*4+2*k*(E/2)+n],u1=w[K*J*4+(2*k+1)*(E/2)+n];
                    #pragma unroll
                    for(int u=0;u<NT;u++){
                        auto a=get(l,t+u*L,k);
                        if constexpr(F){
                            float2 v=__half22float2(u0),d=__half22float2(u1);
                            q[2*u]=__fmaf_rn(__half2float(a.x),v.x,q[2*u]);q[2*u+1]=__fmaf_rn(__half2float(a.x),v.y,q[2*u+1]);
                            q[2*u]=__fmaf_rn(__half2float(a.y),d.x,q[2*u]);q[2*u+1]=__fmaf_rn(__half2float(a.y),d.y,q[2*u+1]);
                        }else y[u]=__hfma2(__half2half2(a.y),u1,__hfma2(__half2half2(a.x),u0,y[u]));
                    }
                }
                #pragma unroll
                for(int u=0;u<NT;u++)if constexpr(!F){auto v=__half22float2(y[u]);q[2*u]=v.x;q[2*u+1]=v.y;}
            }
        }
    };
    #pragma unroll
    for(int u=0;u<2;u++){
        #pragma unroll
        for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[2*u][n][j]=B[u*N+8*n+2*h+j%2];
        if constexpr(E){
            constexpr int L=(E==2?16:8);
            #pragma unroll
            for(int j=0;j<(E==2?2:4);j++)tail[2*u][j]=lane<L*(E/2)?B[u*N+J*8+(lane/L)*2+j%2]:0.f;
        }
    }
    dot(0,0);dot(4,2);
    #pragma unroll
    for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[1][n][j]=z[0][n][j]+z[2][n][j];
    if constexpr(E)if(lane<(E==2?16:8)*(E/2))for(int j=0;j<(E==2?2:4);j++)tail[1][j]=tail[0][j]+tail[2][j];
    dot(1,0);dot(3,2);dot(5,1);
    #pragma unroll
    for(int n=0;n<J;n++)for(int j=0;j<4;j++)z[3][n][j]=z[1][n][j];
    if constexpr(E)if(lane<(E==2?16:8)*(E/2))for(int j=0;j<(E==2?2:4);j++)tail[3][j]=tail[1][j];
    dot(2,1);dot(6,3);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++){
        auto a=sh+(outer*4+i)*U;
        #pragma unroll
        for(int n=0;n<J;n++)for(int u=0;u<2;u++)a[(r+8*u)*D+n*4+h]=__floats2half2_rn(z[i][n][2*u],z[i][n][2*u+1]);
        if constexpr(E){
            constexpr int L=(E==2?16:8);
            if(lane<L*(E/2))for(int u=0;u<16/L;u++)a[(lane%L+L*u)*D+J*4+lane/L]=__floats2half2_rn(tail[i][2*u],tail[i][2*u+1]);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=tid;j<4*U;j+=H){
        int q=j/U,p=j%U/D,c=j%D;
        auto dst=Y+((q/2*m+base+p)*4+q%2)*D+c;
        auto v=sh+j;
        h2 sum=__hadd2(__hadd2(v[0],v[16*U]),v[20*U]);
        dst[0]=__hadd2(v[0],v[4*U]);dst[2*D]=__hadd2(v[8*U],sum);
        dst[8*m*D]=__hadd2(v[12*U],v[16*U]);dst[8*m*D+2*D]=__hadd2(sum,v[24*U]);
    }
}
template<int K,int N,int F,int SW>
int launch(h2*x,h2*w,float*b,h2*y,int m,int G,cudaStream_t st){
    constexpr int sz=4*16*(77*K>28*N?77*K:28*N)/2;
    if(m%16)return -1;
    static int rc=cudaFuncSetAttribute(prod<K,N,F,SW>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return rc;
    prod<K,N,F,SW><<<dim3(m/16,G),224,sz,st>>>(x,w,b,y,m);
    return cudaGetLastError();
}
extern "C" int prod504(h2*x,h2*w,float*b,h2*y,int m,int ng,int j,int i,cudaStream_t st){
if(j==0&&i==0)return launch<16,14,1,0>(x,w,b,y,m,ng*180,st);
if(j==0&&i==1)return launch<16,14,1,1>(x,w,b,y,m,ng*180,st);
if(j==1&&i==0)return launch<16,14,1,0>(x,w,b,y,m,ng*96,st);
if(j==1&&i==1)return launch<16,14,1,1>(x,w,b,y,m,ng*96,st);
if(j==2&&i==0)return launch<28,10,1,0>(x,w,b,y,m,ng*96,st);
if(j==3&&i==0)return launch<14,10,1,0>(x,w,b,y,m,ng*96,st);
if(j==4&&i==0)return launch<28,22,1,0>(x,w,b,y,m,ng*96,st);
if(j==5&&i==0)return launch<14,22,1,0>(x,w,b,y,m,ng*96,st);
if(j==6&&i==0)return launch<56,44,1,0>(x,w,b,y,m,ng*26,st);
if(j==6&&i==1)return launch<56,44,1,1>(x,w,b,y,m,ng*26,st);
if(j==7&&i==0)return launch<56,22,1,0>(x,w,b,y,m,ng*26,st);
if(j==7&&i==1)return launch<56,22,1,1>(x,w,b,y,m,ng*26,st);
if(j==8&&i==0)return launch<56,20,1,0>(x,w,b,y,m,ng*26,st);
if(j==8&&i==1)return launch<56,20,1,1>(x,w,b,y,m,ng*26,st);
if(j==9&&i==0)return launch<28,20,1,0>(x,w,b,y,m,ng*26,st);
if(j==10&&i==0)return launch<24,8,1,0>(x,w,b,y,m,ng*180,st);
if(j==10&&i==1)return launch<24,8,1,1>(x,w,b,y,m,ng*180,st);
if(j==11&&i==0)return launch409<16,8,16,0,0>(x,(unsigned*)w,b,y,m,ng*140,st);
if(j==11&&i==1)return launch409<16,8,16,0,1>(x,(unsigned*)w,b,y,m,ng*140,st);
if(j==11&&i==2)return launch409<16,8,16,1,0>(x,(unsigned*)w,b,y,m,ng*140,st);
if(j==11&&i==3)return launch409<16,8,16,1,1>(x,(unsigned*)w,b,y,m,ng*140,st);
if(j==11&&i==4)return launch409<16,8,32,0,0>(x,(unsigned*)w,b,y,m,ng*140,st);
if(j==11&&i==5)return launch409<16,8,32,0,1>(x,(unsigned*)w,b,y,m,ng*140,st);
if(j==11&&i==6)return launch409<16,8,32,1,0>(x,(unsigned*)w,b,y,m,ng*140,st);
if(j==11&&i==7)return launch409<16,8,32,1,1>(x,(unsigned*)w,b,y,m,ng*140,st);
return -1;}
""",
    'libgf506.so': r"""#include <cuda_fp16.h>
using bf=__half;using bf2=__half2;
#include <type_traits>
// Mixed FP16 rank-7 attention, head dim=16. Packed factors are FP32.
#include <cuda_runtime.h>
__device__ __forceinline__ void mul(double &a,double &b,double x,double y){
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};"
        : "+d"(a),"+d"(b):"d"(x),"d"(y));
}
__device__ __forceinline__ void dot8(double *z,const float* a, const float* b){
    mul(z[0],z[1],(double)a[0],(double)b[0]);
    mul(z[0],z[1],(double)a[4],(double)b[4]);
}

// Only recurse into the two products that would otherwise start from zero.
__device__ __forceinline__ void tile(double z[4][2],const double *q,const float *k,int step){
    double p[2]={},t[2]={};
    mul(p[0],p[1],double(q[0]),double(k[0]));
    mul(t[0],t[1],double(q[4*step]),double(k[4*step]));
    double u[2]={p[0],p[1]};
    mul(u[0],u[1],double(q[5*step]),double(k[5*step]));
    double r[2]={u[0],u[1]};
    mul(r[0],r[1],double(q[6*step]),double(k[6*step]));
    double h[2]={u[0]+t[0],u[1]+t[1]};
    double f[2]={r[0]+t[0],r[1]+t[1]};
    mul(p[0],p[1],double(q[step]),double(k[step]));
    mul(h[0],h[1],double(q[2*step]),double(k[2*step]));
    mul(r[0],r[1],double(q[3*step]),double(k[3*step]));
    #pragma unroll
    for(int j=0;j<2;j++){
        z[0][j]=p[j];z[1][j]=h[j];z[2][j]=r[j];z[3][j]=f[j];
    }
}

// One CTA per 32 queries. The 4-by-4 block layout is fixed, independent of resolution.


__device__ __forceinline__ unsigned pairbits(float a,float b){
    auto h=__floats2half2_rn(a,b);
    return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ void wide(float (&d)[4],uint2 x,const unsigned*y,int r){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(x.x),"r"(x.y),"r"(y[0]));
}
__device__ __forceinline__ void pair267(float (&d)[4],float (&x)[8],const unsigned*y){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(pairbits(x[0],x[2])),"r"(pairbits(x[1],x[3])),"r"(pairbits(x[4],x[6])),"r"(pairbits(x[5],x[7])),
        "r"(y[0]),"r"(y[128]));
}
template<int P,int W,int J,int U,int T,int D,int Z,int Lanes,int Width,int F,int Tail,int HalfMax>
__global__ void __launch_bounds__(W*32, Tail) join506(const uint2* Q,const uint2* K0,const float* A,const float* B0,float* O,int runtime_n,int valid,const unsigned* V,const float* G,int H,int first){
    const int N=Width?Width:runtime_n; if constexpr(Width>0)valid=Width;
    extern __shared__ __align__(16) bf scores[];
    int L=N/2,M=N/4,step=L*4;
    int warp=threadIdx.x/32,lane=threadIdx.x%32,b=blockIdx.y;
    int y=blockIdx.x*8+lane/4;

    const uint2* QQ=Q+b*5*N+y*4+lane%4;
    const float2* AA=(const float2*)A+b*7*N+y*4+lane%4;

    double a[14];uint2 qv[5];
    #pragma unroll
    for(int r=0;r<7;r++){
        float2 v=AA[N*r];
        a[r]=v.x;a[r+7]=v.y;
    }
    #pragma unroll
    for(int r=0;r<5;r++){
        qv[r]=QQ[N*r];
    }
    #pragma unroll U
    for(int x=warp*8;x<M;x+=W*8){
        const uint2* KK=K0+b*5*N+(x+lane/4)*4+lane%4;
        const float2* BB=(const float2*)B0+b*7*N+(x+lane/4)*4+lane%4;
        float2 bk[7];
        #pragma unroll
        for(int r=0;r<7;r++){
            bk[r]=BB[N*r];
        }
        float e[14];
        #pragma unroll
        for(int r=0;r<7;r++){
            
            e[r]=bk[r].x;e[r+7]=bk[r].y;
        }
        double z[4][2],t[4][2];
        tile(z,a,e,1);
        tile(t,a+7,e+7,1);
        uint2 kv[5];
        #pragma unroll
        for(int r=0;r<5;r++){
            kv[r]=KK[r*N];
        }
        #pragma unroll J
        for(int j=0;j<2;j++){
        float p[4]={float(z[j][0]),float(z[j][1]),float(z[j+2][0]),float(z[j+2][1])},u[4]={p[0],p[1],p[2],p[3]};
        wide(u,qv[3],((const unsigned*)&kv[3])+j,1);
        float r[4]={u[0],u[1],u[2],u[3]},h[4],f[4];
        wide(r,qv[4],((const unsigned*)&kv[4])+j,1);
        #pragma unroll
        for(int i=0;i<4;i++){
            h[i]=u[i]+float(t[j+2*(i/2)][i%2]);
            f[i]=r[i]+float(t[j+2*(i/2)][i%2]);
        }
        wide(p,qv[0],((const unsigned*)&kv[0])+j,1);
        wide(h,qv[1],((const unsigned*)&kv[1])+j,1);
        wide(r,qv[2],((const unsigned*)&kv[2])+j,1);

        #pragma unroll
        for(int i=0;i<4;i+=2){
            int off=(lane/4+8*(i/2))*(N+D)+x+j*M+2*(lane%4);
            auto put=[&](int u,float* v){
                *reinterpret_cast<bf2*>(scores+off+u)=__floats2half2_rn(v[i],v[i+1]);
            };
            put(0,p);put(L,h);put((N+D)*16,r);put((N+D)*16+L,f);
        }
    }}
    __syncthreads();

    constexpr int SW=32/Lanes;
    for(int r=warp*SW+lane/Lanes;r<32;r+=W*SW){
        bf *ptr=scores+(N+D)*r;
        constexpr int R=((Width?Width:1536)+4*Lanes-1)/(4*Lanes);

        if constexpr(HalfMax){
            uint2 bits[R];
            bf2 mx=__float2half2_rn(-INFINITY);
            #pragma unroll
            for(int j=0;j<R;j++){
                int off=(j*32+lane)*4;
                bits[j]=*(const uint2*)(ptr+off);
                bf2 a=*reinterpret_cast<bf2*>(&bits[j].x),b=*reinterpret_cast<bf2*>(&bits[j].y);
                mx=__hmax2(mx,__hmax2(a,b));
            }
            float2 f=__half22float2(mx);
            float m=fmaxf(f.x,f.y);
            #pragma unroll
            for(int i=16;i;i/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,i));
            #pragma unroll
            for(int j=0;j<R;j++){
                int off=(j*32+lane)*4;
                float2 a=__half22float2(*reinterpret_cast<bf2*>(&bits[j].x)),b=__half22float2(*reinterpret_cast<bf2*>(&bits[j].y));
                *(uint2*)(ptr+off)=make_uint2(pairbits(exp2f(a.x-m),exp2f(a.y-m)),pairbits(exp2f(b.x-m),exp2f(b.y-m)));
            }
        }else{
        float4 x[R];
        float4 hi=make_float4(-INFINITY,-INFINITY,-INFINITY,-INFINITY);
        #pragma unroll
        for(int j=0;j<R;j++){
            int off=(j*Lanes+lane%Lanes)*4;
            if(off<N){
                auto tmp=*(const uint2*)(ptr+off);
                float2 a=__half22float2(*reinterpret_cast<bf2*>(&tmp.x));
                float2 b=__half22float2(*reinterpret_cast<bf2*>(&tmp.y));
                x[j]=make_float4(a.x,a.y,b.x,b.y);

                if(off+3>=valid){
                    if(off>=valid)x[j].x=-INFINITY;
                    if(off+1>=valid)x[j].y=-INFINITY;
                    if(off+2>=valid)x[j].z=-INFINITY;
                    x[j].w=-INFINITY;
                }
                hi.x=fmaxf(hi.x,x[j].x);hi.y=fmaxf(hi.y,x[j].y);
                hi.z=fmaxf(hi.z,x[j].z);hi.w=fmaxf(hi.w,x[j].w);
            }
        }
        float m=fmaxf(fmaxf(hi.x,hi.y),fmaxf(hi.z,hi.w));
        #pragma unroll
        for(int i=Lanes/2;i;i/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,i,Lanes));
        #pragma unroll
        for(int j=0;j<R;j++){
            int off=(j*Lanes+lane%Lanes)*4;
            if(off<N){
                auto t=x[j];
                *(uint2*)(ptr+off)=make_uint2(pairbits(exp2f(t.x-m),exp2f(t.y-m)),pairbits(exp2f(t.z-m),exp2f(t.w-m)));
            }
        }
        }
    }
    __shared__ float den[8][8][2];
    __syncthreads();

    float* tmp=reinterpret_cast<float*>(scores+32*(N+D));

    if(warp<(Z==3?4:3)*P){
        int part=warp%P,id=warp/P;
        bf* A=scores+(lane/4)*(N+D)+lane%4;
        V+=b*7*step+lane;
        using Acc=typename std::conditional<F==0,double,float>::type; Acc total[2]={};
        float z[7][4]={};
        if(id==0){
            #pragma unroll T
            for(int jj=part;jj<L/16;jj+=P){int i=(jj%4)*4+(jj/4)*64;
                float a[8],b1[8],c[8],d[8],sub[8];
                #pragma unroll
                for(int j=0;j<8;j++){
                    int col=i+(j/2)*16+(j%2)*8*(N+D);
                    a[j]=A[col];b1[j]=A[col+L];
                    total[j%2]+=a[j]+b1[j];
                    if constexpr(Z==0 || Z==2)d[j]=A[col+16*(N+D)+L];
                    if constexpr(Z==0)sub[j]=a[j]-float(A[col+16*(N+D)]);
                }
                pair267(z[0],a,V+4*i+4*(i%16));
                pair267(z[1],b1,V+4*i+4*(i%16)+step);
                if constexpr(Z==0||Z==2)pair267(z[3],d,V+4*i+4*(i%16)+3*step);
                if constexpr(Z==0)pair267(z[6],sub,V+4*i+4*(i%16)+6*step);
            }

        }else if(id==1 || (Z==3 && id==3)){
            {
                static_assert(Z==1);
            #pragma unroll T
            for(int jj=part;jj<L/16;jj+=P){int i=(jj%4)*4+(jj/4)*64;
                float u[8],v[8],bb[8];
                #pragma unroll
                for(int j=0;j<8;j++){
                    int col=i+(j/2)*16+(j%2)*8*(N+D);
                    u[j]=float(A[col+16*(N+D)])+float(A[col+16*(N+D)+L]);
                    v[j]=u[j]-float(A[col]);bb[j]=float(A[col+L])-v[j];
                    total[j%2]+=u[j];
                }
                pair267(z[2],bb,V+4*i+4*(i%16)+2*step);
                pair267(z[4],u,V+4*i+4*(i%16)+4*step);
                pair267(z[5],v,V+4*i+4*(i%16)+5*step);
            }
            }
        }else{
            #pragma unroll T
            for(int jj=part;jj<L/16;jj+=P){int i=(jj%4)*4+(jj/4)*64;
                float d[8],sub[8];
                #pragma unroll
                for(int j=0;j<8;j++){
                    int col=i+(j/2)*16+(j%2)*8*(N+D);
                    if constexpr(Z==1 || Z==3)d[j]=A[col+16*(N+D)+L];
                    sub[j]=float(A[col])-float(A[col+16*(N+D)]);
                }
                if constexpr(Z==1 || Z==3)pair267(z[3],d,V+4*i+4*(i%16)+3*step);
                pair267(z[6],sub,V+4*i+4*(i%16)+6*step);
            }
        }
        #pragma unroll
        for(int j=0;j<2;j++){
            int w=part*2+j;
            #pragma unroll
            for(int k=0;k<7;k++){
                int owner=k==3||k==6?2:(k==0||k==1?0:(Z==3?2*j+1:1));
                if(owner==id){
                    int off=w*448+k*64+lane;
                    int q=(Z==3 && (k==2||k==4||k==5))?0:j*2; tmp[off]=z[k][q];tmp[off+32]=z[k][q+1];
                }
            }
            if(id==0 || id==(Z==3?2*j+1:1)){
                #pragma unroll
                for(int u=2;u;u>>=1){int g=(Z==3 && id!=0)?0:j; total[g]+=__shfl_down_sync(0xffffffff,total[g],u,4);}
                if(lane%4==0)den[w][lane/4][id!=0]=total[(Z==3 && id!=0)?0:j];
            }
        }
    }
    __syncthreads();
    if(warp<4){
        int j=warp&1, r0=(warp/2)*4+lane/8, off=r0*4+((lane%8)/2)+(lane%2)*32;
        float z[7];
        #pragma unroll
        for(int k=0;k<7;k++){
            z[k]=tmp[j*448+k*64+off];
            #pragma unroll
            for(int t=1;t<P;t++)z[k]+=tmp[(2*t+j)*448+k*64+off];
        }

        int id=false?lane:(true?(lane%8)*4+lane/8:threadIdx.x%8);
        int rid=(warp/2)*4+id%4, side=(id/4)%2;
        float denom=0;
        if(id<8){
            #pragma unroll
            for(int t=0;t<P;t++)denom+=den[j+2*t][rid][side];
            denom=1.f/denom;
        }
        float scale[2]={
          __shfl_sync(0xffffffff,denom,true?lane/8*8:lane/8),
          __shfl_sync(0xffffffff,denom,true?lane/8*8+1:lane/8+4)
        };
        float u=z[0]+z[5], v=u+z[6], w=u+z[4];
        float val[4]={z[0]+z[1], w+z[2], v-z[3], v+z[4]};
        int bh=b+first;
        #pragma unroll
        for(int r=0;r<4;r++){
            int row=blockIdx.x*8+r0+j*M+(r/2)*L;
            if(row>=valid)continue;
            size_t pos=(size_t(bh/H)*valid+row)*H;
            int ch=(bh%H)*16+lane%8+8*(r%2);
            float gate=G[pos*64+ch];
            O[pos*16+ch]=float(val[r]*scale[r/2])*(1.f/(1.f+expf(-gate)));
        }
    }

}

template<int P,int W,int J,int U,int T,int D,int Z,int Lanes,int Width,int F,int Tail,int HalfMax>
int go506(uint2*q,uint2*k,float*a,float*b,unsigned*v,float*g,float*o,int N,int valid,int H,int first,int B,cudaStream_t st){
    constexpr int coord=P*2*448*4;
    static int cfg=cudaFuncSetAttribute(join506<P,W,J,U,T,D,Z,Lanes,Width,F,Tail,HalfMax>,cudaFuncAttributeMaxDynamicSharedMemorySize,32*2*((Width?Width:1536)+D)+coord);
    if(cfg)return cfg;
    join506<P,W,J,U,T,D,Z,Lanes,Width,F,Tail,HalfMax><<<dim3(N/32,B),32*W,32*2*(N+D)+coord,st>>>(q,k,a,b,o,N,valid,v,g,H,first);
    return cudaGetLastError();
}
extern "C" int one506(uint2*q,uint2*k,float*a,float*b,unsigned*v,float*g,float*o,int N,int valid,int H,int first,int B,int w,cudaStream_t st){
if(valid>N||N>1536||N%128)return -1;
if(N%64)return -1;
if(w==0&&N==128&&valid==N)return go506<2,8,2,1,2,8,1,32,128,1,3,1>(q,k,a,b,v,g,o,N,valid,H,first,B,st);
if(w==0&&N==256&&valid==N)return go506<2,8,2,1,2,8,1,32,256,1,3,1>(q,k,a,b,v,g,o,N,valid,H,first,B,st);
if(w==0&&N==384&&valid==N)return go506<2,8,2,1,2,8,1,32,384,1,3,1>(q,k,a,b,v,g,o,N,valid,H,first,B,st);
if(w==0&&N==512&&valid==N)return go506<2,8,2,1,2,8,1,32,512,1,3,1>(q,k,a,b,v,g,o,N,valid,H,first,B,st);
if(w==0&&N==640&&valid==N)return go506<2,8,2,1,2,8,1,32,640,1,3,1>(q,k,a,b,v,g,o,N,valid,H,first,B,st);
if(w==0&&N==768&&valid==N)return go506<2,8,2,1,2,8,1,32,768,1,3,1>(q,k,a,b,v,g,o,N,valid,H,first,B,st);
if(w==0&&N==896&&valid==N)return go506<2,8,2,1,2,8,1,32,896,1,3,1>(q,k,a,b,v,g,o,N,valid,H,first,B,st);
if(w==0&&N==1024&&valid==N)return go506<2,8,2,1,2,8,1,32,1024,1,3,1>(q,k,a,b,v,g,o,N,valid,H,first,B,st);
return -1;}
""",
    'libgf613.so': r"""#include <cuda_fp16.h>
#include <cuda_runtime.h>
template<int V,int T>
__global__ void pass613_0_0(const float* __restrict__ X, __half* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/56)%m,row=pos/(56*m),col=pos%56;
    for(int t=threadIdx.x/V;t<16;t+=T/V){
{
float t1=X[(((0*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t2=X[(((0*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t3=X[(((1*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t4=X[(((1*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t5=X[(((2*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t6=X[(((2*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t7=X[(((3*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t8=X[(((3*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t9=X[(((4*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t10=X[(((4*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t11=X[(((5*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t12=X[(((5*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t13=X[(((6*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t14=X[(((6*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t15=X[(((7*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t16=X[(((7*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
buf[(0*17+t)*V+lane]=-t17;
buf[(1*17+t)*V+lane]=-t36;
buf[(2*17+t)*V+lane]=t43;
buf[(3*17+t)*V+lane]=t8;
buf[(4*17+t)*V+lane]=-t14;
buf[(5*17+t)*V+lane]=-t1;
buf[(6*17+t)*V+lane]=t44;
buf[(7*17+t)*V+lane]=t45;
buf[(8*17+t)*V+lane]=-t18;
buf[(9*17+t)*V+lane]=-t9;
buf[(10*17+t)*V+lane]=t37;
buf[(11*17+t)*V+lane]=-t7;
buf[(12*17+t)*V+lane]=t46;
buf[(13*17+t)*V+lane]=-t12;
buf[(14*17+t)*V+lane]=-t3;
buf[(15*17+t)*V+lane]=t19;
buf[(16*17+t)*V+lane]=t11;
buf[(17*17+t)*V+lane]=t47;
buf[(18*17+t)*V+lane]=t16;
buf[(19*17+t)*V+lane]=t38;
buf[(20*17+t)*V+lane]=t2;
buf[(21*17+t)*V+lane]=-t20;
buf[(22*17+t)*V+lane]=t48;
buf[(23*17+t)*V+lane]=t21;
buf[(24*17+t)*V+lane]=t49;
buf[(25*17+t)*V+lane]=t50;
buf[(26*17+t)*V+lane]=t22;
buf[(27*17+t)*V+lane]=t15;
buf[(28*17+t)*V+lane]=t41;
buf[(29*17+t)*V+lane]=-t23;
buf[(30*17+t)*V+lane]=t24;
buf[(31*17+t)*V+lane]=-t25;
buf[(32*17+t)*V+lane]=t26;
buf[(33*17+t)*V+lane]=-t39;
buf[(34*17+t)*V+lane]=-t27;
buf[(35*17+t)*V+lane]=t42;
buf[(36*17+t)*V+lane]=t51;
buf[(37*17+t)*V+lane]=t29;
buf[(38*17+t)*V+lane]=-t30;
buf[(39*17+t)*V+lane]=-t31;
buf[(40*17+t)*V+lane]=-t32;
buf[(41*17+t)*V+lane]=t33;
buf[(42*17+t)*V+lane]=t52;
buf[(43*17+t)*V+lane]=t34;
buf[(44*17+t)*V+lane]=t6;
buf[(45*17+t)*V+lane]=t28;
buf[(46*17+t)*V+lane]=t53;
buf[(47*17+t)*V+lane]=t40;
buf[(48*17+t)*V+lane]=t54;
buf[(49*17+t)*V+lane]=t55;
buf[(50*17+t)*V+lane]=t35;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=buf[(t*17+0)*V+lane];
float t2=buf[(t*17+1)*V+lane];
float t3=buf[(t*17+2)*V+lane];
float t4=buf[(t*17+3)*V+lane];
float t5=buf[(t*17+4)*V+lane];
float t6=buf[(t*17+5)*V+lane];
float t7=buf[(t*17+6)*V+lane];
float t8=buf[(t*17+7)*V+lane];
float t9=buf[(t*17+8)*V+lane];
float t10=buf[(t*17+9)*V+lane];
float t11=buf[(t*17+10)*V+lane];
float t12=buf[(t*17+11)*V+lane];
float t13=buf[(t*17+12)*V+lane];
float t14=buf[(t*17+13)*V+lane];
float t15=buf[(t*17+14)*V+lane];
float t16=buf[(t*17+15)*V+lane];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
Y[(t*51+0)*m*224+pos]=-t17;
Y[(t*51+1)*m*224+pos]=-t36;
Y[(t*51+2)*m*224+pos]=t43;
Y[(t*51+3)*m*224+pos]=t8;
Y[(t*51+4)*m*224+pos]=-t14;
Y[(t*51+5)*m*224+pos]=-t1;
Y[(t*51+6)*m*224+pos]=t44;
Y[(t*51+7)*m*224+pos]=t45;
Y[(t*51+8)*m*224+pos]=-t18;
Y[(t*51+9)*m*224+pos]=-t9;
Y[(t*51+10)*m*224+pos]=t37;
Y[(t*51+11)*m*224+pos]=-t7;
Y[(t*51+12)*m*224+pos]=t46;
Y[(t*51+13)*m*224+pos]=-t12;
Y[(t*51+14)*m*224+pos]=-t3;
Y[(t*51+15)*m*224+pos]=t19;
Y[(t*51+16)*m*224+pos]=t11;
Y[(t*51+17)*m*224+pos]=t47;
Y[(t*51+18)*m*224+pos]=t16;
Y[(t*51+19)*m*224+pos]=t38;
Y[(t*51+20)*m*224+pos]=t2;
Y[(t*51+21)*m*224+pos]=-t20;
Y[(t*51+22)*m*224+pos]=t48;
Y[(t*51+23)*m*224+pos]=t21;
Y[(t*51+24)*m*224+pos]=t49;
Y[(t*51+25)*m*224+pos]=t50;
Y[(t*51+26)*m*224+pos]=t22;
Y[(t*51+27)*m*224+pos]=t15;
Y[(t*51+28)*m*224+pos]=t41;
Y[(t*51+29)*m*224+pos]=-t23;
Y[(t*51+30)*m*224+pos]=t24;
Y[(t*51+31)*m*224+pos]=-t25;
Y[(t*51+32)*m*224+pos]=t26;
Y[(t*51+33)*m*224+pos]=-t39;
Y[(t*51+34)*m*224+pos]=-t27;
Y[(t*51+35)*m*224+pos]=t42;
Y[(t*51+36)*m*224+pos]=t51;
Y[(t*51+37)*m*224+pos]=t29;
Y[(t*51+38)*m*224+pos]=-t30;
Y[(t*51+39)*m*224+pos]=-t31;
Y[(t*51+40)*m*224+pos]=-t32;
Y[(t*51+41)*m*224+pos]=t33;
Y[(t*51+42)*m*224+pos]=t52;
Y[(t*51+43)*m*224+pos]=t34;
Y[(t*51+44)*m*224+pos]=t6;
Y[(t*51+45)*m*224+pos]=t28;
Y[(t*51+46)*m*224+pos]=t53;
Y[(t*51+47)*m*224+pos]=t40;
Y[(t*51+48)*m*224+pos]=t54;
Y[(t*51+49)*m*224+pos]=t55;
Y[(t*51+50)*m*224+pos]=t35;
}
    }
}
template<int V,int T>
__global__ void pass613_0_1(const float* __restrict__ X, __half* __restrict__ Y,int m){
    extern __shared__ __half buf16[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/56)%m,row=pos/(56*m),col=pos%56;
    for(int t=threadIdx.x/V;t<16;t+=T/V){
{
float t1=X[(((0*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t2=X[(((0*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t3=X[(((1*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t4=X[(((1*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t5=X[(((2*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t6=X[(((2*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t7=X[(((3*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t8=X[(((3*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t9=X[(((4*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t10=X[(((4*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t11=X[(((5*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t12=X[(((5*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t13=X[(((6*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t14=X[(((6*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t15=X[(((7*8+t/2)*4+row)*m+g)*224+(0*2+t%2)*56+col];
float t16=X[(((7*8+t/2)*4+row)*m+g)*224+(1*2+t%2)*56+col];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
buf16[(0*17+t)*V+lane]=-t17;
buf16[(1*17+t)*V+lane]=-t36;
buf16[(2*17+t)*V+lane]=t43;
buf16[(3*17+t)*V+lane]=t8;
buf16[(4*17+t)*V+lane]=-t14;
buf16[(5*17+t)*V+lane]=-t1;
buf16[(6*17+t)*V+lane]=t44;
buf16[(7*17+t)*V+lane]=t45;
buf16[(8*17+t)*V+lane]=-t18;
buf16[(9*17+t)*V+lane]=-t9;
buf16[(10*17+t)*V+lane]=t37;
buf16[(11*17+t)*V+lane]=-t7;
buf16[(12*17+t)*V+lane]=t46;
buf16[(13*17+t)*V+lane]=-t12;
buf16[(14*17+t)*V+lane]=-t3;
buf16[(15*17+t)*V+lane]=t19;
buf16[(16*17+t)*V+lane]=t11;
buf16[(17*17+t)*V+lane]=t47;
buf16[(18*17+t)*V+lane]=t16;
buf16[(19*17+t)*V+lane]=t38;
buf16[(20*17+t)*V+lane]=t2;
buf16[(21*17+t)*V+lane]=-t20;
buf16[(22*17+t)*V+lane]=t48;
buf16[(23*17+t)*V+lane]=t21;
buf16[(24*17+t)*V+lane]=t49;
buf16[(25*17+t)*V+lane]=t50;
buf16[(26*17+t)*V+lane]=t22;
buf16[(27*17+t)*V+lane]=t15;
buf16[(28*17+t)*V+lane]=t41;
buf16[(29*17+t)*V+lane]=-t23;
buf16[(30*17+t)*V+lane]=t24;
buf16[(31*17+t)*V+lane]=-t25;
buf16[(32*17+t)*V+lane]=t26;
buf16[(33*17+t)*V+lane]=-t39;
buf16[(34*17+t)*V+lane]=-t27;
buf16[(35*17+t)*V+lane]=t42;
buf16[(36*17+t)*V+lane]=t51;
buf16[(37*17+t)*V+lane]=t29;
buf16[(38*17+t)*V+lane]=-t30;
buf16[(39*17+t)*V+lane]=-t31;
buf16[(40*17+t)*V+lane]=-t32;
buf16[(41*17+t)*V+lane]=t33;
buf16[(42*17+t)*V+lane]=t52;
buf16[(43*17+t)*V+lane]=t34;
buf16[(44*17+t)*V+lane]=t6;
buf16[(45*17+t)*V+lane]=t28;
buf16[(46*17+t)*V+lane]=t53;
buf16[(47*17+t)*V+lane]=t40;
buf16[(48*17+t)*V+lane]=t54;
buf16[(49*17+t)*V+lane]=t55;
buf16[(50*17+t)*V+lane]=t35;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=buf16[(t*17+0)*V+lane];
float t2=buf16[(t*17+1)*V+lane];
float t3=buf16[(t*17+2)*V+lane];
float t4=buf16[(t*17+3)*V+lane];
float t5=buf16[(t*17+4)*V+lane];
float t6=buf16[(t*17+5)*V+lane];
float t7=buf16[(t*17+6)*V+lane];
float t8=buf16[(t*17+7)*V+lane];
float t9=buf16[(t*17+8)*V+lane];
float t10=buf16[(t*17+9)*V+lane];
float t11=buf16[(t*17+10)*V+lane];
float t12=buf16[(t*17+11)*V+lane];
float t13=buf16[(t*17+12)*V+lane];
float t14=buf16[(t*17+13)*V+lane];
float t15=buf16[(t*17+14)*V+lane];
float t16=buf16[(t*17+15)*V+lane];
float t17=-t16+t10;
float t18=t10+t9;
float t19=-t7+t5;
float t20=t6+t5;
float t21=t13+t11;
float t22=t14+t13;
float t23=t11+-t20;
float t24=t9+t17;
float t25=-t12+t10;
float t26=t15+t13;
float t27=t4+t3;
float t28=t6+t4;
float t29=t2+-t27;
float t30=t14+t21;
float t31=-t4+t2;
float t32=t15+t22;
float t33=t17+t21;
float t34=t6+t19;
float t35=t12+t30;
float t36=t12+-t18;
float t37=t15+-t24;
float t38=t1+t29;
float t39=t8+-t34;
float t40=t7+-t38;
float t41=t2+-t39;
float t42=t8+t40;
float t43=t11+t36;
float t44=t1+t41;
float t45=t25+t26;
float t46=-t31+-t40;
float t47=t19+-t41;
float t48=t33+t37;
float t49=t5+t3;
float t50=-t28+t42;
float t51=-t33+t35;
float t52=-t6+t3;
float t53=t11+-t5;
float t54=t16+t32;
float t55=-t12+-t23;
Y[(t*51+0)*m*224+pos]=-t17;
Y[(t*51+1)*m*224+pos]=-t36;
Y[(t*51+2)*m*224+pos]=t43;
Y[(t*51+3)*m*224+pos]=t8;
Y[(t*51+4)*m*224+pos]=-t14;
Y[(t*51+5)*m*224+pos]=-t1;
Y[(t*51+6)*m*224+pos]=t44;
Y[(t*51+7)*m*224+pos]=t45;
Y[(t*51+8)*m*224+pos]=-t18;
Y[(t*51+9)*m*224+pos]=-t9;
Y[(t*51+10)*m*224+pos]=t37;
Y[(t*51+11)*m*224+pos]=-t7;
Y[(t*51+12)*m*224+pos]=t46;
Y[(t*51+13)*m*224+pos]=-t12;
Y[(t*51+14)*m*224+pos]=-t3;
Y[(t*51+15)*m*224+pos]=t19;
Y[(t*51+16)*m*224+pos]=t11;
Y[(t*51+17)*m*224+pos]=t47;
Y[(t*51+18)*m*224+pos]=t16;
Y[(t*51+19)*m*224+pos]=t38;
Y[(t*51+20)*m*224+pos]=t2;
Y[(t*51+21)*m*224+pos]=-t20;
Y[(t*51+22)*m*224+pos]=t48;
Y[(t*51+23)*m*224+pos]=t21;
Y[(t*51+24)*m*224+pos]=t49;
Y[(t*51+25)*m*224+pos]=t50;
Y[(t*51+26)*m*224+pos]=t22;
Y[(t*51+27)*m*224+pos]=t15;
Y[(t*51+28)*m*224+pos]=t41;
Y[(t*51+29)*m*224+pos]=-t23;
Y[(t*51+30)*m*224+pos]=t24;
Y[(t*51+31)*m*224+pos]=-t25;
Y[(t*51+32)*m*224+pos]=t26;
Y[(t*51+33)*m*224+pos]=-t39;
Y[(t*51+34)*m*224+pos]=-t27;
Y[(t*51+35)*m*224+pos]=t42;
Y[(t*51+36)*m*224+pos]=t51;
Y[(t*51+37)*m*224+pos]=t29;
Y[(t*51+38)*m*224+pos]=-t30;
Y[(t*51+39)*m*224+pos]=-t31;
Y[(t*51+40)*m*224+pos]=-t32;
Y[(t*51+41)*m*224+pos]=t33;
Y[(t*51+42)*m*224+pos]=t52;
Y[(t*51+43)*m*224+pos]=t34;
Y[(t*51+44)*m*224+pos]=t6;
Y[(t*51+45)*m*224+pos]=t28;
Y[(t*51+46)*m*224+pos]=t53;
Y[(t*51+47)*m*224+pos]=t40;
Y[(t*51+48)*m*224+pos]=t54;
Y[(t*51+49)*m*224+pos]=t55;
Y[(t*51+50)*m*224+pos]=t35;
}
    }
}
template<int V,int T>
__global__ void pass613_1_0(const __half* __restrict__ X,float* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    const int Q=V/4,L=16/Q;
    int group=blockIdx.x/L,row=group/m,g=group-row*m;
    int c=lane/Q,idx=(blockIdx.x%L)*Q+lane%Q;
    int col=c*14+idx,pos=(row*m+g)*56+col;
    auto core=[&](float v){
        auto z=__shfl_xor_sync(0xffffffff,v,Q,V);
        if((row&1)&&!(c&1))v=z-v;
        z=__shfl_xor_sync(0xffffffff,v,Q*2,V);
        if((row&2)&&!(c&2))v=z-v;
        v=(v*0.5f)*(1.f+erff(0.7071067811865475f*v));
        z=__shfl_xor_sync(0xffffffff,v,Q*2,V);
        if((row&2)&&!(c&2))v+=z;
        z=__shfl_xor_sync(0xffffffff,v,Q,V);
        if((row&1)&&!(c&1))v+=z;
        return v;
    };
    for(int t=threadIdx.x/V;t<51;t+=T/V){if(idx<14){
float t1=X[(0*51+t)*m*224+pos];
float t2=X[(1*51+t)*m*224+pos];
float t3=X[(2*51+t)*m*224+pos];
float t4=X[(3*51+t)*m*224+pos];
float t5=X[(4*51+t)*m*224+pos];
float t6=X[(5*51+t)*m*224+pos];
float t7=X[(6*51+t)*m*224+pos];
float t8=X[(7*51+t)*m*224+pos];
float t9=X[(8*51+t)*m*224+pos];
float t10=X[(9*51+t)*m*224+pos];
float t11=X[(10*51+t)*m*224+pos];
float t12=X[(11*51+t)*m*224+pos];
float t13=X[(12*51+t)*m*224+pos];
float t14=X[(13*51+t)*m*224+pos];
float t15=X[(14*51+t)*m*224+pos];
float t16=X[(15*51+t)*m*224+pos];
float t17=X[(16*51+t)*m*224+pos];
float t18=X[(17*51+t)*m*224+pos];
float t19=X[(18*51+t)*m*224+pos];
float t20=X[(19*51+t)*m*224+pos];
float t21=X[(20*51+t)*m*224+pos];
float t22=X[(21*51+t)*m*224+pos];
float t23=X[(22*51+t)*m*224+pos];
float t24=X[(23*51+t)*m*224+pos];
float t25=X[(24*51+t)*m*224+pos];
float t26=X[(25*51+t)*m*224+pos];
float t27=X[(26*51+t)*m*224+pos];
float t28=X[(27*51+t)*m*224+pos];
float t29=X[(28*51+t)*m*224+pos];
float t30=X[(29*51+t)*m*224+pos];
float t31=X[(30*51+t)*m*224+pos];
float t32=X[(31*51+t)*m*224+pos];
float t33=X[(32*51+t)*m*224+pos];
float t34=X[(33*51+t)*m*224+pos];
float t35=X[(34*51+t)*m*224+pos];
float t36=X[(35*51+t)*m*224+pos];
float t37=X[(36*51+t)*m*224+pos];
float t38=X[(37*51+t)*m*224+pos];
float t39=X[(38*51+t)*m*224+pos];
float t40=X[(39*51+t)*m*224+pos];
float t41=X[(40*51+t)*m*224+pos];
float t42=X[(41*51+t)*m*224+pos];
float t43=X[(42*51+t)*m*224+pos];
float t44=X[(43*51+t)*m*224+pos];
float t45=X[(44*51+t)*m*224+pos];
float t46=X[(45*51+t)*m*224+pos];
float t47=X[(46*51+t)*m*224+pos];
float t48=X[(47*51+t)*m*224+pos];
float t49=X[(48*51+t)*m*224+pos];
float t50=X[(49*51+t)*m*224+pos];
float t51=X[(50*51+t)*m*224+pos];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
buf[(t*33+0)*V+lane]=t98;
buf[(t*33+1)*V+lane]=t90;
buf[(t*33+2)*V+lane]=t99;
buf[(t*33+3)*V+lane]=t71;
buf[(t*33+4)*V+lane]=t101;
buf[(t*33+5)*V+lane]=t102;
buf[(t*33+6)*V+lane]=t103;
buf[(t*33+7)*V+lane]=t104;
buf[(t*33+8)*V+lane]=t105;
buf[(t*33+9)*V+lane]=t106;
buf[(t*33+10)*V+lane]=t107;
buf[(t*33+11)*V+lane]=t65;
buf[(t*33+12)*V+lane]=t109;
buf[(t*33+13)*V+lane]=t112;
buf[(t*33+14)*V+lane]=t113;
buf[(t*33+15)*V+lane]=t66;
buf[(t*33+16)*V+lane]=t114;
buf[(t*33+17)*V+lane]=t116;
buf[(t*33+18)*V+lane]=t117;
buf[(t*33+19)*V+lane]=t119;
buf[(t*33+20)*V+lane]=t63;
buf[(t*33+21)*V+lane]=t75;
buf[(t*33+22)*V+lane]=t120;
buf[(t*33+23)*V+lane]=t121;
buf[(t*33+24)*V+lane]=t122;
buf[(t*33+25)*V+lane]=-t79;
buf[(t*33+26)*V+lane]=t86;
buf[(t*33+27)*V+lane]=t123;
buf[(t*33+28)*V+lane]=t124;
buf[(t*33+29)*V+lane]=t125;
buf[(t*33+30)*V+lane]=t127;
buf[(t*33+31)*V+lane]=t128;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<32;t+=T/V){
        float v[32];
{
float t1=idx<14?buf[(0*33+t)*V+lane]:0.f;
float t2=idx<14?buf[(1*33+t)*V+lane]:0.f;
float t3=idx<14?buf[(2*33+t)*V+lane]:0.f;
float t4=idx<14?buf[(3*33+t)*V+lane]:0.f;
float t5=idx<14?buf[(4*33+t)*V+lane]:0.f;
float t6=idx<14?buf[(5*33+t)*V+lane]:0.f;
float t7=idx<14?buf[(6*33+t)*V+lane]:0.f;
float t8=idx<14?buf[(7*33+t)*V+lane]:0.f;
float t9=idx<14?buf[(8*33+t)*V+lane]:0.f;
float t10=idx<14?buf[(9*33+t)*V+lane]:0.f;
float t11=idx<14?buf[(10*33+t)*V+lane]:0.f;
float t12=idx<14?buf[(11*33+t)*V+lane]:0.f;
float t13=idx<14?buf[(12*33+t)*V+lane]:0.f;
float t14=idx<14?buf[(13*33+t)*V+lane]:0.f;
float t15=idx<14?buf[(14*33+t)*V+lane]:0.f;
float t16=idx<14?buf[(15*33+t)*V+lane]:0.f;
float t17=idx<14?buf[(16*33+t)*V+lane]:0.f;
float t18=idx<14?buf[(17*33+t)*V+lane]:0.f;
float t19=idx<14?buf[(18*33+t)*V+lane]:0.f;
float t20=idx<14?buf[(19*33+t)*V+lane]:0.f;
float t21=idx<14?buf[(20*33+t)*V+lane]:0.f;
float t22=idx<14?buf[(21*33+t)*V+lane]:0.f;
float t23=idx<14?buf[(22*33+t)*V+lane]:0.f;
float t24=idx<14?buf[(23*33+t)*V+lane]:0.f;
float t25=idx<14?buf[(24*33+t)*V+lane]:0.f;
float t26=idx<14?buf[(25*33+t)*V+lane]:0.f;
float t27=idx<14?buf[(26*33+t)*V+lane]:0.f;
float t28=idx<14?buf[(27*33+t)*V+lane]:0.f;
float t29=idx<14?buf[(28*33+t)*V+lane]:0.f;
float t30=idx<14?buf[(29*33+t)*V+lane]:0.f;
float t31=idx<14?buf[(30*33+t)*V+lane]:0.f;
float t32=idx<14?buf[(31*33+t)*V+lane]:0.f;
float t33=idx<14?buf[(32*33+t)*V+lane]:0.f;
float t34=idx<14?buf[(33*33+t)*V+lane]:0.f;
float t35=idx<14?buf[(34*33+t)*V+lane]:0.f;
float t36=idx<14?buf[(35*33+t)*V+lane]:0.f;
float t37=idx<14?buf[(36*33+t)*V+lane]:0.f;
float t38=idx<14?buf[(37*33+t)*V+lane]:0.f;
float t39=idx<14?buf[(38*33+t)*V+lane]:0.f;
float t40=idx<14?buf[(39*33+t)*V+lane]:0.f;
float t41=idx<14?buf[(40*33+t)*V+lane]:0.f;
float t42=idx<14?buf[(41*33+t)*V+lane]:0.f;
float t43=idx<14?buf[(42*33+t)*V+lane]:0.f;
float t44=idx<14?buf[(43*33+t)*V+lane]:0.f;
float t45=idx<14?buf[(44*33+t)*V+lane]:0.f;
float t46=idx<14?buf[(45*33+t)*V+lane]:0.f;
float t47=idx<14?buf[(46*33+t)*V+lane]:0.f;
float t48=idx<14?buf[(47*33+t)*V+lane]:0.f;
float t49=idx<14?buf[(48*33+t)*V+lane]:0.f;
float t50=idx<14?buf[(49*33+t)*V+lane]:0.f;
float t51=idx<14?buf[(50*33+t)*V+lane]:0.f;
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
v[0]=t98;
v[1]=t90;
v[2]=t99;
v[3]=t71;
v[4]=t101;
v[5]=t102;
v[6]=t103;
v[7]=t104;
v[8]=t105;
v[9]=t106;
v[10]=t107;
v[11]=t65;
v[12]=t109;
v[13]=t112;
v[14]=t113;
v[15]=t66;
v[16]=t114;
v[17]=t116;
v[18]=t117;
v[19]=t119;
v[20]=t63;
v[21]=t75;
v[22]=t120;
v[23]=t121;
v[24]=t122;
v[25]=-t79;
v[26]=t86;
v[27]=t123;
v[28]=t124;
v[29]=t125;
v[30]=t127;
v[31]=t128;
}
        #pragma unroll
        for(int j=0;j<32;j++){
            float z=core(v[j]);
            if(idx<14)Y[(((t/4*8+j/4)*4+row)*m+g)*896+(t%4*4+j%4)*56+col]=z;
        }
    }
}
template<int V,int T>
__global__ void pass613_1_1(const __half* __restrict__ X,float* __restrict__ Y,int m){
    extern __shared__ __half buf16[];
    const int lane=threadIdx.x%V;
    const int Q=V/4,L=16/Q;
    int group=blockIdx.x/L,row=group/m,g=group-row*m;
    int c=lane/Q,idx=(blockIdx.x%L)*Q+lane%Q;
    int col=c*14+idx,pos=(row*m+g)*56+col;
    auto core=[&](float v){
        auto z=__shfl_xor_sync(0xffffffff,v,Q,V);
        if((row&1)&&!(c&1))v=z-v;
        z=__shfl_xor_sync(0xffffffff,v,Q*2,V);
        if((row&2)&&!(c&2))v=z-v;
        v=(v*0.5f)*(1.f+erff(0.7071067811865475f*v));
        z=__shfl_xor_sync(0xffffffff,v,Q*2,V);
        if((row&2)&&!(c&2))v+=z;
        z=__shfl_xor_sync(0xffffffff,v,Q,V);
        if((row&1)&&!(c&1))v+=z;
        return v;
    };
    for(int t=threadIdx.x/V;t<51;t+=T/V){if(idx<14){
float t1=X[(0*51+t)*m*224+pos];
float t2=X[(1*51+t)*m*224+pos];
float t3=X[(2*51+t)*m*224+pos];
float t4=X[(3*51+t)*m*224+pos];
float t5=X[(4*51+t)*m*224+pos];
float t6=X[(5*51+t)*m*224+pos];
float t7=X[(6*51+t)*m*224+pos];
float t8=X[(7*51+t)*m*224+pos];
float t9=X[(8*51+t)*m*224+pos];
float t10=X[(9*51+t)*m*224+pos];
float t11=X[(10*51+t)*m*224+pos];
float t12=X[(11*51+t)*m*224+pos];
float t13=X[(12*51+t)*m*224+pos];
float t14=X[(13*51+t)*m*224+pos];
float t15=X[(14*51+t)*m*224+pos];
float t16=X[(15*51+t)*m*224+pos];
float t17=X[(16*51+t)*m*224+pos];
float t18=X[(17*51+t)*m*224+pos];
float t19=X[(18*51+t)*m*224+pos];
float t20=X[(19*51+t)*m*224+pos];
float t21=X[(20*51+t)*m*224+pos];
float t22=X[(21*51+t)*m*224+pos];
float t23=X[(22*51+t)*m*224+pos];
float t24=X[(23*51+t)*m*224+pos];
float t25=X[(24*51+t)*m*224+pos];
float t26=X[(25*51+t)*m*224+pos];
float t27=X[(26*51+t)*m*224+pos];
float t28=X[(27*51+t)*m*224+pos];
float t29=X[(28*51+t)*m*224+pos];
float t30=X[(29*51+t)*m*224+pos];
float t31=X[(30*51+t)*m*224+pos];
float t32=X[(31*51+t)*m*224+pos];
float t33=X[(32*51+t)*m*224+pos];
float t34=X[(33*51+t)*m*224+pos];
float t35=X[(34*51+t)*m*224+pos];
float t36=X[(35*51+t)*m*224+pos];
float t37=X[(36*51+t)*m*224+pos];
float t38=X[(37*51+t)*m*224+pos];
float t39=X[(38*51+t)*m*224+pos];
float t40=X[(39*51+t)*m*224+pos];
float t41=X[(40*51+t)*m*224+pos];
float t42=X[(41*51+t)*m*224+pos];
float t43=X[(42*51+t)*m*224+pos];
float t44=X[(43*51+t)*m*224+pos];
float t45=X[(44*51+t)*m*224+pos];
float t46=X[(45*51+t)*m*224+pos];
float t47=X[(46*51+t)*m*224+pos];
float t48=X[(47*51+t)*m*224+pos];
float t49=X[(48*51+t)*m*224+pos];
float t50=X[(49*51+t)*m*224+pos];
float t51=X[(50*51+t)*m*224+pos];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
buf16[(t*33+0)*V+lane]=t98;
buf16[(t*33+1)*V+lane]=t90;
buf16[(t*33+2)*V+lane]=t99;
buf16[(t*33+3)*V+lane]=t71;
buf16[(t*33+4)*V+lane]=t101;
buf16[(t*33+5)*V+lane]=t102;
buf16[(t*33+6)*V+lane]=t103;
buf16[(t*33+7)*V+lane]=t104;
buf16[(t*33+8)*V+lane]=t105;
buf16[(t*33+9)*V+lane]=t106;
buf16[(t*33+10)*V+lane]=t107;
buf16[(t*33+11)*V+lane]=t65;
buf16[(t*33+12)*V+lane]=t109;
buf16[(t*33+13)*V+lane]=t112;
buf16[(t*33+14)*V+lane]=t113;
buf16[(t*33+15)*V+lane]=t66;
buf16[(t*33+16)*V+lane]=t114;
buf16[(t*33+17)*V+lane]=t116;
buf16[(t*33+18)*V+lane]=t117;
buf16[(t*33+19)*V+lane]=t119;
buf16[(t*33+20)*V+lane]=t63;
buf16[(t*33+21)*V+lane]=t75;
buf16[(t*33+22)*V+lane]=t120;
buf16[(t*33+23)*V+lane]=t121;
buf16[(t*33+24)*V+lane]=t122;
buf16[(t*33+25)*V+lane]=-t79;
buf16[(t*33+26)*V+lane]=t86;
buf16[(t*33+27)*V+lane]=t123;
buf16[(t*33+28)*V+lane]=t124;
buf16[(t*33+29)*V+lane]=t125;
buf16[(t*33+30)*V+lane]=t127;
buf16[(t*33+31)*V+lane]=t128;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<32;t+=T/V){
        float v[32];
{
float t1=idx<14?(float)buf16[(0*33+t)*V+lane]:0.f;
float t2=idx<14?(float)buf16[(1*33+t)*V+lane]:0.f;
float t3=idx<14?(float)buf16[(2*33+t)*V+lane]:0.f;
float t4=idx<14?(float)buf16[(3*33+t)*V+lane]:0.f;
float t5=idx<14?(float)buf16[(4*33+t)*V+lane]:0.f;
float t6=idx<14?(float)buf16[(5*33+t)*V+lane]:0.f;
float t7=idx<14?(float)buf16[(6*33+t)*V+lane]:0.f;
float t8=idx<14?(float)buf16[(7*33+t)*V+lane]:0.f;
float t9=idx<14?(float)buf16[(8*33+t)*V+lane]:0.f;
float t10=idx<14?(float)buf16[(9*33+t)*V+lane]:0.f;
float t11=idx<14?(float)buf16[(10*33+t)*V+lane]:0.f;
float t12=idx<14?(float)buf16[(11*33+t)*V+lane]:0.f;
float t13=idx<14?(float)buf16[(12*33+t)*V+lane]:0.f;
float t14=idx<14?(float)buf16[(13*33+t)*V+lane]:0.f;
float t15=idx<14?(float)buf16[(14*33+t)*V+lane]:0.f;
float t16=idx<14?(float)buf16[(15*33+t)*V+lane]:0.f;
float t17=idx<14?(float)buf16[(16*33+t)*V+lane]:0.f;
float t18=idx<14?(float)buf16[(17*33+t)*V+lane]:0.f;
float t19=idx<14?(float)buf16[(18*33+t)*V+lane]:0.f;
float t20=idx<14?(float)buf16[(19*33+t)*V+lane]:0.f;
float t21=idx<14?(float)buf16[(20*33+t)*V+lane]:0.f;
float t22=idx<14?(float)buf16[(21*33+t)*V+lane]:0.f;
float t23=idx<14?(float)buf16[(22*33+t)*V+lane]:0.f;
float t24=idx<14?(float)buf16[(23*33+t)*V+lane]:0.f;
float t25=idx<14?(float)buf16[(24*33+t)*V+lane]:0.f;
float t26=idx<14?(float)buf16[(25*33+t)*V+lane]:0.f;
float t27=idx<14?(float)buf16[(26*33+t)*V+lane]:0.f;
float t28=idx<14?(float)buf16[(27*33+t)*V+lane]:0.f;
float t29=idx<14?(float)buf16[(28*33+t)*V+lane]:0.f;
float t30=idx<14?(float)buf16[(29*33+t)*V+lane]:0.f;
float t31=idx<14?(float)buf16[(30*33+t)*V+lane]:0.f;
float t32=idx<14?(float)buf16[(31*33+t)*V+lane]:0.f;
float t33=idx<14?(float)buf16[(32*33+t)*V+lane]:0.f;
float t34=idx<14?(float)buf16[(33*33+t)*V+lane]:0.f;
float t35=idx<14?(float)buf16[(34*33+t)*V+lane]:0.f;
float t36=idx<14?(float)buf16[(35*33+t)*V+lane]:0.f;
float t37=idx<14?(float)buf16[(36*33+t)*V+lane]:0.f;
float t38=idx<14?(float)buf16[(37*33+t)*V+lane]:0.f;
float t39=idx<14?(float)buf16[(38*33+t)*V+lane]:0.f;
float t40=idx<14?(float)buf16[(39*33+t)*V+lane]:0.f;
float t41=idx<14?(float)buf16[(40*33+t)*V+lane]:0.f;
float t42=idx<14?(float)buf16[(41*33+t)*V+lane]:0.f;
float t43=idx<14?(float)buf16[(42*33+t)*V+lane]:0.f;
float t44=idx<14?(float)buf16[(43*33+t)*V+lane]:0.f;
float t45=idx<14?(float)buf16[(44*33+t)*V+lane]:0.f;
float t46=idx<14?(float)buf16[(45*33+t)*V+lane]:0.f;
float t47=idx<14?(float)buf16[(46*33+t)*V+lane]:0.f;
float t48=idx<14?(float)buf16[(47*33+t)*V+lane]:0.f;
float t49=idx<14?(float)buf16[(48*33+t)*V+lane]:0.f;
float t50=idx<14?(float)buf16[(49*33+t)*V+lane]:0.f;
float t51=idx<14?(float)buf16[(50*33+t)*V+lane]:0.f;
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
v[0]=t98;
v[1]=t90;
v[2]=t99;
v[3]=t71;
v[4]=t101;
v[5]=t102;
v[6]=t103;
v[7]=t104;
v[8]=t105;
v[9]=t106;
v[10]=t107;
v[11]=t65;
v[12]=t109;
v[13]=t112;
v[14]=t113;
v[15]=t66;
v[16]=t114;
v[17]=t116;
v[18]=t117;
v[19]=t119;
v[20]=t63;
v[21]=t75;
v[22]=t120;
v[23]=t121;
v[24]=t122;
v[25]=-t79;
v[26]=t86;
v[27]=t123;
v[28]=t124;
v[29]=t125;
v[30]=t127;
v[31]=t128;
}
        #pragma unroll
        for(int j=0;j<32;j++){
            float z=core(v[j]);
            if(idx<14)Y[(((t/4*8+j/4)*4+row)*m+g)*896+(t%4*4+j%4)*56+col]=z;
        }
    }
}
template<int V,int T>
__global__ void pass613_2_0(const float* __restrict__ X, __half* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/56)%m,row=pos/(56*m),col=pos%56;
    for(int t=threadIdx.x/V;t<32;t+=T/V){
{
float t1=X[(((0*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t2=X[(((0*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t3=X[(((0*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t4=X[(((0*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t5=X[(((1*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t6=X[(((1*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t7=X[(((1*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t8=X[(((1*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t9=X[(((2*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t10=X[(((2*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t11=X[(((2*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t12=X[(((2*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t13=X[(((3*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t14=X[(((3*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t15=X[(((3*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t16=X[(((3*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t17=X[(((4*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t18=X[(((4*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t19=X[(((4*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t20=X[(((4*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t21=X[(((5*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t22=X[(((5*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t23=X[(((5*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t24=X[(((5*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t25=X[(((6*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t26=X[(((6*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t27=X[(((6*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t28=X[(((6*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t29=X[(((7*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t30=X[(((7*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t31=X[(((7*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t32=X[(((7*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
buf[(0*33+t)*V+lane]=t88;
buf[(1*33+t)*V+lane]=-t67;
buf[(2*33+t)*V+lane]=-t68;
buf[(3*33+t)*V+lane]=-t15;
buf[(4*33+t)*V+lane]=t28;
buf[(5*33+t)*V+lane]=-t1;
buf[(6*33+t)*V+lane]=t61;
buf[(7*33+t)*V+lane]=-t48;
buf[(8*33+t)*V+lane]=-t80;
buf[(9*33+t)*V+lane]=t20;
buf[(10*33+t)*V+lane]=t29;
buf[(11*33+t)*V+lane]=t84;
buf[(12*33+t)*V+lane]=t72;
buf[(13*33+t)*V+lane]=t33;
buf[(14*33+t)*V+lane]=t76;
buf[(15*33+t)*V+lane]=t34;
buf[(16*33+t)*V+lane]=-t90;
buf[(17*33+t)*V+lane]=-t14;
buf[(18*33+t)*V+lane]=t82;
buf[(19*33+t)*V+lane]=-t74;
buf[(20*33+t)*V+lane]=t41;
buf[(21*33+t)*V+lane]=-t86;
buf[(22*33+t)*V+lane]=-t18;
buf[(23*33+t)*V+lane]=-t52;
buf[(24*33+t)*V+lane]=t62;
buf[(25*33+t)*V+lane]=t63;
buf[(26*33+t)*V+lane]=t59;
buf[(27*33+t)*V+lane]=t46;
buf[(28*33+t)*V+lane]=-t42;
buf[(29*33+t)*V+lane]=-t70;
buf[(30*33+t)*V+lane]=t81;
buf[(31*33+t)*V+lane]=-t49;
buf[(32*33+t)*V+lane]=-t50;
buf[(33*33+t)*V+lane]=-t43;
buf[(34*33+t)*V+lane]=t35;
buf[(35*33+t)*V+lane]=t64;
buf[(36*33+t)*V+lane]=-t56;
buf[(37*33+t)*V+lane]=t36;
buf[(38*33+t)*V+lane]=t58;
buf[(39*33+t)*V+lane]=t37;
buf[(40*33+t)*V+lane]=-t45;
buf[(41*33+t)*V+lane]=t53;
buf[(42*33+t)*V+lane]=t77;
buf[(43*33+t)*V+lane]=-t38;
buf[(44*33+t)*V+lane]=t78;
buf[(45*33+t)*V+lane]=t39;
buf[(46*33+t)*V+lane]=-t65;
buf[(47*33+t)*V+lane]=t73;
buf[(48*33+t)*V+lane]=t31;
buf[(49*33+t)*V+lane]=-t69;
buf[(50*33+t)*V+lane]=t57;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=buf[(t*33+0)*V+lane];
float t2=buf[(t*33+1)*V+lane];
float t3=buf[(t*33+2)*V+lane];
float t4=buf[(t*33+3)*V+lane];
float t5=buf[(t*33+4)*V+lane];
float t6=buf[(t*33+5)*V+lane];
float t7=buf[(t*33+6)*V+lane];
float t8=buf[(t*33+7)*V+lane];
float t9=buf[(t*33+8)*V+lane];
float t10=buf[(t*33+9)*V+lane];
float t11=buf[(t*33+10)*V+lane];
float t12=buf[(t*33+11)*V+lane];
float t13=buf[(t*33+12)*V+lane];
float t14=buf[(t*33+13)*V+lane];
float t15=buf[(t*33+14)*V+lane];
float t16=buf[(t*33+15)*V+lane];
float t17=buf[(t*33+16)*V+lane];
float t18=buf[(t*33+17)*V+lane];
float t19=buf[(t*33+18)*V+lane];
float t20=buf[(t*33+19)*V+lane];
float t21=buf[(t*33+20)*V+lane];
float t22=buf[(t*33+21)*V+lane];
float t23=buf[(t*33+22)*V+lane];
float t24=buf[(t*33+23)*V+lane];
float t25=buf[(t*33+24)*V+lane];
float t26=buf[(t*33+25)*V+lane];
float t27=buf[(t*33+26)*V+lane];
float t28=buf[(t*33+27)*V+lane];
float t29=buf[(t*33+28)*V+lane];
float t30=buf[(t*33+29)*V+lane];
float t31=buf[(t*33+30)*V+lane];
float t32=buf[(t*33+31)*V+lane];
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
Y[(t*51+0)*m*224+pos]=t88;
Y[(t*51+1)*m*224+pos]=-t67;
Y[(t*51+2)*m*224+pos]=-t68;
Y[(t*51+3)*m*224+pos]=-t15;
Y[(t*51+4)*m*224+pos]=t28;
Y[(t*51+5)*m*224+pos]=-t1;
Y[(t*51+6)*m*224+pos]=t61;
Y[(t*51+7)*m*224+pos]=-t48;
Y[(t*51+8)*m*224+pos]=-t80;
Y[(t*51+9)*m*224+pos]=t20;
Y[(t*51+10)*m*224+pos]=t29;
Y[(t*51+11)*m*224+pos]=t84;
Y[(t*51+12)*m*224+pos]=t72;
Y[(t*51+13)*m*224+pos]=t33;
Y[(t*51+14)*m*224+pos]=t76;
Y[(t*51+15)*m*224+pos]=t34;
Y[(t*51+16)*m*224+pos]=-t90;
Y[(t*51+17)*m*224+pos]=-t14;
Y[(t*51+18)*m*224+pos]=t82;
Y[(t*51+19)*m*224+pos]=-t74;
Y[(t*51+20)*m*224+pos]=t41;
Y[(t*51+21)*m*224+pos]=-t86;
Y[(t*51+22)*m*224+pos]=-t18;
Y[(t*51+23)*m*224+pos]=-t52;
Y[(t*51+24)*m*224+pos]=t62;
Y[(t*51+25)*m*224+pos]=t63;
Y[(t*51+26)*m*224+pos]=t59;
Y[(t*51+27)*m*224+pos]=t46;
Y[(t*51+28)*m*224+pos]=-t42;
Y[(t*51+29)*m*224+pos]=-t70;
Y[(t*51+30)*m*224+pos]=t81;
Y[(t*51+31)*m*224+pos]=-t49;
Y[(t*51+32)*m*224+pos]=-t50;
Y[(t*51+33)*m*224+pos]=-t43;
Y[(t*51+34)*m*224+pos]=t35;
Y[(t*51+35)*m*224+pos]=t64;
Y[(t*51+36)*m*224+pos]=-t56;
Y[(t*51+37)*m*224+pos]=t36;
Y[(t*51+38)*m*224+pos]=t58;
Y[(t*51+39)*m*224+pos]=t37;
Y[(t*51+40)*m*224+pos]=-t45;
Y[(t*51+41)*m*224+pos]=t53;
Y[(t*51+42)*m*224+pos]=t77;
Y[(t*51+43)*m*224+pos]=-t38;
Y[(t*51+44)*m*224+pos]=t78;
Y[(t*51+45)*m*224+pos]=t39;
Y[(t*51+46)*m*224+pos]=-t65;
Y[(t*51+47)*m*224+pos]=t73;
Y[(t*51+48)*m*224+pos]=t31;
Y[(t*51+49)*m*224+pos]=-t69;
Y[(t*51+50)*m*224+pos]=t57;
}
    }
}
template<int V,int T>
__global__ void pass613_2_1(const float* __restrict__ X, __half* __restrict__ Y,int m){
    extern __shared__ __half buf16[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/56)%m,row=pos/(56*m),col=pos%56;
    for(int t=threadIdx.x/V;t<32;t+=T/V){
{
float t1=X[(((0*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t2=X[(((0*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t3=X[(((0*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t4=X[(((0*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t5=X[(((1*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t6=X[(((1*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t7=X[(((1*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t8=X[(((1*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t9=X[(((2*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t10=X[(((2*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t11=X[(((2*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t12=X[(((2*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t13=X[(((3*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t14=X[(((3*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t15=X[(((3*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t16=X[(((3*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t17=X[(((4*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t18=X[(((4*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t19=X[(((4*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t20=X[(((4*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t21=X[(((5*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t22=X[(((5*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t23=X[(((5*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t24=X[(((5*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t25=X[(((6*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t26=X[(((6*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t27=X[(((6*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t28=X[(((6*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t29=X[(((7*8+t/4)*4+row)*m+g)*896+(0*4+t%4)*56+col];
float t30=X[(((7*8+t/4)*4+row)*m+g)*896+(1*4+t%4)*56+col];
float t31=X[(((7*8+t/4)*4+row)*m+g)*896+(2*4+t%4)*56+col];
float t32=X[(((7*8+t/4)*4+row)*m+g)*896+(3*4+t%4)*56+col];
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
buf16[(0*33+t)*V+lane]=t88;
buf16[(1*33+t)*V+lane]=-t67;
buf16[(2*33+t)*V+lane]=-t68;
buf16[(3*33+t)*V+lane]=-t15;
buf16[(4*33+t)*V+lane]=t28;
buf16[(5*33+t)*V+lane]=-t1;
buf16[(6*33+t)*V+lane]=t61;
buf16[(7*33+t)*V+lane]=-t48;
buf16[(8*33+t)*V+lane]=-t80;
buf16[(9*33+t)*V+lane]=t20;
buf16[(10*33+t)*V+lane]=t29;
buf16[(11*33+t)*V+lane]=t84;
buf16[(12*33+t)*V+lane]=t72;
buf16[(13*33+t)*V+lane]=t33;
buf16[(14*33+t)*V+lane]=t76;
buf16[(15*33+t)*V+lane]=t34;
buf16[(16*33+t)*V+lane]=-t90;
buf16[(17*33+t)*V+lane]=-t14;
buf16[(18*33+t)*V+lane]=t82;
buf16[(19*33+t)*V+lane]=-t74;
buf16[(20*33+t)*V+lane]=t41;
buf16[(21*33+t)*V+lane]=-t86;
buf16[(22*33+t)*V+lane]=-t18;
buf16[(23*33+t)*V+lane]=-t52;
buf16[(24*33+t)*V+lane]=t62;
buf16[(25*33+t)*V+lane]=t63;
buf16[(26*33+t)*V+lane]=t59;
buf16[(27*33+t)*V+lane]=t46;
buf16[(28*33+t)*V+lane]=-t42;
buf16[(29*33+t)*V+lane]=-t70;
buf16[(30*33+t)*V+lane]=t81;
buf16[(31*33+t)*V+lane]=-t49;
buf16[(32*33+t)*V+lane]=-t50;
buf16[(33*33+t)*V+lane]=-t43;
buf16[(34*33+t)*V+lane]=t35;
buf16[(35*33+t)*V+lane]=t64;
buf16[(36*33+t)*V+lane]=-t56;
buf16[(37*33+t)*V+lane]=t36;
buf16[(38*33+t)*V+lane]=t58;
buf16[(39*33+t)*V+lane]=t37;
buf16[(40*33+t)*V+lane]=-t45;
buf16[(41*33+t)*V+lane]=t53;
buf16[(42*33+t)*V+lane]=t77;
buf16[(43*33+t)*V+lane]=-t38;
buf16[(44*33+t)*V+lane]=t78;
buf16[(45*33+t)*V+lane]=t39;
buf16[(46*33+t)*V+lane]=-t65;
buf16[(47*33+t)*V+lane]=t73;
buf16[(48*33+t)*V+lane]=t31;
buf16[(49*33+t)*V+lane]=-t69;
buf16[(50*33+t)*V+lane]=t57;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=buf16[(t*33+0)*V+lane];
float t2=buf16[(t*33+1)*V+lane];
float t3=buf16[(t*33+2)*V+lane];
float t4=buf16[(t*33+3)*V+lane];
float t5=buf16[(t*33+4)*V+lane];
float t6=buf16[(t*33+5)*V+lane];
float t7=buf16[(t*33+6)*V+lane];
float t8=buf16[(t*33+7)*V+lane];
float t9=buf16[(t*33+8)*V+lane];
float t10=buf16[(t*33+9)*V+lane];
float t11=buf16[(t*33+10)*V+lane];
float t12=buf16[(t*33+11)*V+lane];
float t13=buf16[(t*33+12)*V+lane];
float t14=buf16[(t*33+13)*V+lane];
float t15=buf16[(t*33+14)*V+lane];
float t16=buf16[(t*33+15)*V+lane];
float t17=buf16[(t*33+16)*V+lane];
float t18=buf16[(t*33+17)*V+lane];
float t19=buf16[(t*33+18)*V+lane];
float t20=buf16[(t*33+19)*V+lane];
float t21=buf16[(t*33+20)*V+lane];
float t22=buf16[(t*33+21)*V+lane];
float t23=buf16[(t*33+22)*V+lane];
float t24=buf16[(t*33+23)*V+lane];
float t25=buf16[(t*33+24)*V+lane];
float t26=buf16[(t*33+25)*V+lane];
float t27=buf16[(t*33+26)*V+lane];
float t28=buf16[(t*33+27)*V+lane];
float t29=buf16[(t*33+28)*V+lane];
float t30=buf16[(t*33+29)*V+lane];
float t31=buf16[(t*33+30)*V+lane];
float t32=buf16[(t*33+31)*V+lane];
float t33=t19+t23;
float t34=t9+t11;
float t35=t3+t7;
float t36=t5+t35;
float t37=t5+t7;
float t38=t13+t34;
float t39=t5+t6;
float t40=t2+t14;
float t41=t36+-t40;
float t42=t1+t40;
float t43=t13+t42;
float t44=t27+-t31;
float t45=t28+-t44;
float t46=t32+-t45;
float t47=t18+t30;
float t48=t31+-t47;
float t49=t19+t48;
float t50=t45+-t47;
float t51=t26+-t44;
float t52=t30+-t51;
float t53=t25+t52;
float t54=t4+t8;
float t55=t18+t53;
float t56=t48+t55;
float t57=t22+t55;
float t58=t25+-t57;
float t59=t44+t58;
float t60=t41+t54;
float t61=t42+t60;
float t62=t10+-t60;
float t63=t14+t60;
float t64=t16+t60;
float t65=t12+-t60;
float t66=t21+-t57;
float t67=t33+t66;
float t68=t23+t66;
float t69=t24+t66;
float t70=t65+t69;
float t71=t8+t37;
float t72=t63+-t71;
float t73=t64+-t71;
float t74=t3+-t73;
float t75=t10+t14;
float t76=t6+-t75;
float t77=t39+-t75;
float t78=t11+t77;
float t79=t17+t29;
float t80=t67+t79;
float t81=t20+t79;
float t82=t32+t81;
float t83=t15+t38;
float t84=t73+t83;
float t85=t13+t70;
float t86=t9+t85;
float t87=t17+t53;
float t88=t20+t87;
float t89=t24+t65;
float t90=t58+t89;
Y[(t*51+0)*m*224+pos]=t88;
Y[(t*51+1)*m*224+pos]=-t67;
Y[(t*51+2)*m*224+pos]=-t68;
Y[(t*51+3)*m*224+pos]=-t15;
Y[(t*51+4)*m*224+pos]=t28;
Y[(t*51+5)*m*224+pos]=-t1;
Y[(t*51+6)*m*224+pos]=t61;
Y[(t*51+7)*m*224+pos]=-t48;
Y[(t*51+8)*m*224+pos]=-t80;
Y[(t*51+9)*m*224+pos]=t20;
Y[(t*51+10)*m*224+pos]=t29;
Y[(t*51+11)*m*224+pos]=t84;
Y[(t*51+12)*m*224+pos]=t72;
Y[(t*51+13)*m*224+pos]=t33;
Y[(t*51+14)*m*224+pos]=t76;
Y[(t*51+15)*m*224+pos]=t34;
Y[(t*51+16)*m*224+pos]=-t90;
Y[(t*51+17)*m*224+pos]=-t14;
Y[(t*51+18)*m*224+pos]=t82;
Y[(t*51+19)*m*224+pos]=-t74;
Y[(t*51+20)*m*224+pos]=t41;
Y[(t*51+21)*m*224+pos]=-t86;
Y[(t*51+22)*m*224+pos]=-t18;
Y[(t*51+23)*m*224+pos]=-t52;
Y[(t*51+24)*m*224+pos]=t62;
Y[(t*51+25)*m*224+pos]=t63;
Y[(t*51+26)*m*224+pos]=t59;
Y[(t*51+27)*m*224+pos]=t46;
Y[(t*51+28)*m*224+pos]=-t42;
Y[(t*51+29)*m*224+pos]=-t70;
Y[(t*51+30)*m*224+pos]=t81;
Y[(t*51+31)*m*224+pos]=-t49;
Y[(t*51+32)*m*224+pos]=-t50;
Y[(t*51+33)*m*224+pos]=-t43;
Y[(t*51+34)*m*224+pos]=t35;
Y[(t*51+35)*m*224+pos]=t64;
Y[(t*51+36)*m*224+pos]=-t56;
Y[(t*51+37)*m*224+pos]=t36;
Y[(t*51+38)*m*224+pos]=t58;
Y[(t*51+39)*m*224+pos]=t37;
Y[(t*51+40)*m*224+pos]=-t45;
Y[(t*51+41)*m*224+pos]=t53;
Y[(t*51+42)*m*224+pos]=t77;
Y[(t*51+43)*m*224+pos]=-t38;
Y[(t*51+44)*m*224+pos]=t78;
Y[(t*51+45)*m*224+pos]=t39;
Y[(t*51+46)*m*224+pos]=-t65;
Y[(t*51+47)*m*224+pos]=t73;
Y[(t*51+48)*m*224+pos]=t31;
Y[(t*51+49)*m*224+pos]=-t69;
Y[(t*51+50)*m*224+pos]=t57;
}
    }
}
template<int V,int T>
__global__ void pass613_3_0(const __half* __restrict__ X, float* __restrict__ Y,int m){
    extern __shared__ float buf[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/56)%m,row=pos/(56*m),col=pos%56;
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=X[(0*51+t)*m*224+pos];
float t2=X[(1*51+t)*m*224+pos];
float t3=X[(2*51+t)*m*224+pos];
float t4=X[(3*51+t)*m*224+pos];
float t5=X[(4*51+t)*m*224+pos];
float t6=X[(5*51+t)*m*224+pos];
float t7=X[(6*51+t)*m*224+pos];
float t8=X[(7*51+t)*m*224+pos];
float t9=X[(8*51+t)*m*224+pos];
float t10=X[(9*51+t)*m*224+pos];
float t11=X[(10*51+t)*m*224+pos];
float t12=X[(11*51+t)*m*224+pos];
float t13=X[(12*51+t)*m*224+pos];
float t14=X[(13*51+t)*m*224+pos];
float t15=X[(14*51+t)*m*224+pos];
float t16=X[(15*51+t)*m*224+pos];
float t17=X[(16*51+t)*m*224+pos];
float t18=X[(17*51+t)*m*224+pos];
float t19=X[(18*51+t)*m*224+pos];
float t20=X[(19*51+t)*m*224+pos];
float t21=X[(20*51+t)*m*224+pos];
float t22=X[(21*51+t)*m*224+pos];
float t23=X[(22*51+t)*m*224+pos];
float t24=X[(23*51+t)*m*224+pos];
float t25=X[(24*51+t)*m*224+pos];
float t26=X[(25*51+t)*m*224+pos];
float t27=X[(26*51+t)*m*224+pos];
float t28=X[(27*51+t)*m*224+pos];
float t29=X[(28*51+t)*m*224+pos];
float t30=X[(29*51+t)*m*224+pos];
float t31=X[(30*51+t)*m*224+pos];
float t32=X[(31*51+t)*m*224+pos];
float t33=X[(32*51+t)*m*224+pos];
float t34=X[(33*51+t)*m*224+pos];
float t35=X[(34*51+t)*m*224+pos];
float t36=X[(35*51+t)*m*224+pos];
float t37=X[(36*51+t)*m*224+pos];
float t38=X[(37*51+t)*m*224+pos];
float t39=X[(38*51+t)*m*224+pos];
float t40=X[(39*51+t)*m*224+pos];
float t41=X[(40*51+t)*m*224+pos];
float t42=X[(41*51+t)*m*224+pos];
float t43=X[(42*51+t)*m*224+pos];
float t44=X[(43*51+t)*m*224+pos];
float t45=X[(44*51+t)*m*224+pos];
float t46=X[(45*51+t)*m*224+pos];
float t47=X[(46*51+t)*m*224+pos];
float t48=X[(47*51+t)*m*224+pos];
float t49=X[(48*51+t)*m*224+pos];
float t50=X[(49*51+t)*m*224+pos];
float t51=X[(50*51+t)*m*224+pos];
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
buf[(t*17+0)*V+lane]=t85;
buf[(t*17+1)*V+lane]=t88;
buf[(t*17+2)*V+lane]=t91;
buf[(t*17+3)*V+lane]=t93;
buf[(t*17+4)*V+lane]=t96;
buf[(t*17+5)*V+lane]=t100;
buf[(t*17+6)*V+lane]=t102;
buf[(t*17+7)*V+lane]=t104;
buf[(t*17+8)*V+lane]=t106;
buf[(t*17+9)*V+lane]=t108;
buf[(t*17+10)*V+lane]=t112;
buf[(t*17+11)*V+lane]=t116;
buf[(t*17+12)*V+lane]=t118;
buf[(t*17+13)*V+lane]=t120;
buf[(t*17+14)*V+lane]=t123;
buf[(t*17+15)*V+lane]=t125;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<16;t+=T/V){
{
float t1=buf[(0*17+t)*V+lane];
float t2=buf[(1*17+t)*V+lane];
float t3=buf[(2*17+t)*V+lane];
float t4=buf[(3*17+t)*V+lane];
float t5=buf[(4*17+t)*V+lane];
float t6=buf[(5*17+t)*V+lane];
float t7=buf[(6*17+t)*V+lane];
float t8=buf[(7*17+t)*V+lane];
float t9=buf[(8*17+t)*V+lane];
float t10=buf[(9*17+t)*V+lane];
float t11=buf[(10*17+t)*V+lane];
float t12=buf[(11*17+t)*V+lane];
float t13=buf[(12*17+t)*V+lane];
float t14=buf[(13*17+t)*V+lane];
float t15=buf[(14*17+t)*V+lane];
float t16=buf[(15*17+t)*V+lane];
float t17=buf[(16*17+t)*V+lane];
float t18=buf[(17*17+t)*V+lane];
float t19=buf[(18*17+t)*V+lane];
float t20=buf[(19*17+t)*V+lane];
float t21=buf[(20*17+t)*V+lane];
float t22=buf[(21*17+t)*V+lane];
float t23=buf[(22*17+t)*V+lane];
float t24=buf[(23*17+t)*V+lane];
float t25=buf[(24*17+t)*V+lane];
float t26=buf[(25*17+t)*V+lane];
float t27=buf[(26*17+t)*V+lane];
float t28=buf[(27*17+t)*V+lane];
float t29=buf[(28*17+t)*V+lane];
float t30=buf[(29*17+t)*V+lane];
float t31=buf[(30*17+t)*V+lane];
float t32=buf[(31*17+t)*V+lane];
float t33=buf[(32*17+t)*V+lane];
float t34=buf[(33*17+t)*V+lane];
float t35=buf[(34*17+t)*V+lane];
float t36=buf[(35*17+t)*V+lane];
float t37=buf[(36*17+t)*V+lane];
float t38=buf[(37*17+t)*V+lane];
float t39=buf[(38*17+t)*V+lane];
float t40=buf[(39*17+t)*V+lane];
float t41=buf[(40*17+t)*V+lane];
float t42=buf[(41*17+t)*V+lane];
float t43=buf[(42*17+t)*V+lane];
float t44=buf[(43*17+t)*V+lane];
float t45=buf[(44*17+t)*V+lane];
float t46=buf[(45*17+t)*V+lane];
float t47=buf[(46*17+t)*V+lane];
float t48=buf[(47*17+t)*V+lane];
float t49=buf[(48*17+t)*V+lane];
float t50=buf[(49*17+t)*V+lane];
float t51=buf[(50*17+t)*V+lane];
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
Y[(((t/2*8+0)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t85;
Y[(((t/2*8+0)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t88;
Y[(((t/2*8+1)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t91;
Y[(((t/2*8+1)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t93;
Y[(((t/2*8+2)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t96;
Y[(((t/2*8+2)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t100;
Y[(((t/2*8+3)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t102;
Y[(((t/2*8+3)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t104;
Y[(((t/2*8+4)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t106;
Y[(((t/2*8+4)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t108;
Y[(((t/2*8+5)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t112;
Y[(((t/2*8+5)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t116;
Y[(((t/2*8+6)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t118;
Y[(((t/2*8+6)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t120;
Y[(((t/2*8+7)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t123;
Y[(((t/2*8+7)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t125;
}
    }
}
template<int V,int T>
__global__ void pass613_3_1(const __half* __restrict__ X, float* __restrict__ Y,int m){
    extern __shared__ __half buf16[];
    const int lane=threadIdx.x%V;
    int pos=blockIdx.x*V+lane,g=(pos/56)%m,row=pos/(56*m),col=pos%56;
    for(int t=threadIdx.x/V;t<51;t+=T/V){
{
float t1=X[(0*51+t)*m*224+pos];
float t2=X[(1*51+t)*m*224+pos];
float t3=X[(2*51+t)*m*224+pos];
float t4=X[(3*51+t)*m*224+pos];
float t5=X[(4*51+t)*m*224+pos];
float t6=X[(5*51+t)*m*224+pos];
float t7=X[(6*51+t)*m*224+pos];
float t8=X[(7*51+t)*m*224+pos];
float t9=X[(8*51+t)*m*224+pos];
float t10=X[(9*51+t)*m*224+pos];
float t11=X[(10*51+t)*m*224+pos];
float t12=X[(11*51+t)*m*224+pos];
float t13=X[(12*51+t)*m*224+pos];
float t14=X[(13*51+t)*m*224+pos];
float t15=X[(14*51+t)*m*224+pos];
float t16=X[(15*51+t)*m*224+pos];
float t17=X[(16*51+t)*m*224+pos];
float t18=X[(17*51+t)*m*224+pos];
float t19=X[(18*51+t)*m*224+pos];
float t20=X[(19*51+t)*m*224+pos];
float t21=X[(20*51+t)*m*224+pos];
float t22=X[(21*51+t)*m*224+pos];
float t23=X[(22*51+t)*m*224+pos];
float t24=X[(23*51+t)*m*224+pos];
float t25=X[(24*51+t)*m*224+pos];
float t26=X[(25*51+t)*m*224+pos];
float t27=X[(26*51+t)*m*224+pos];
float t28=X[(27*51+t)*m*224+pos];
float t29=X[(28*51+t)*m*224+pos];
float t30=X[(29*51+t)*m*224+pos];
float t31=X[(30*51+t)*m*224+pos];
float t32=X[(31*51+t)*m*224+pos];
float t33=X[(32*51+t)*m*224+pos];
float t34=X[(33*51+t)*m*224+pos];
float t35=X[(34*51+t)*m*224+pos];
float t36=X[(35*51+t)*m*224+pos];
float t37=X[(36*51+t)*m*224+pos];
float t38=X[(37*51+t)*m*224+pos];
float t39=X[(38*51+t)*m*224+pos];
float t40=X[(39*51+t)*m*224+pos];
float t41=X[(40*51+t)*m*224+pos];
float t42=X[(41*51+t)*m*224+pos];
float t43=X[(42*51+t)*m*224+pos];
float t44=X[(43*51+t)*m*224+pos];
float t45=X[(44*51+t)*m*224+pos];
float t46=X[(45*51+t)*m*224+pos];
float t47=X[(46*51+t)*m*224+pos];
float t48=X[(47*51+t)*m*224+pos];
float t49=X[(48*51+t)*m*224+pos];
float t50=X[(49*51+t)*m*224+pos];
float t51=X[(50*51+t)*m*224+pos];
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
buf16[(t*17+0)*V+lane]=t85;
buf16[(t*17+1)*V+lane]=t88;
buf16[(t*17+2)*V+lane]=t91;
buf16[(t*17+3)*V+lane]=t93;
buf16[(t*17+4)*V+lane]=t96;
buf16[(t*17+5)*V+lane]=t100;
buf16[(t*17+6)*V+lane]=t102;
buf16[(t*17+7)*V+lane]=t104;
buf16[(t*17+8)*V+lane]=t106;
buf16[(t*17+9)*V+lane]=t108;
buf16[(t*17+10)*V+lane]=t112;
buf16[(t*17+11)*V+lane]=t116;
buf16[(t*17+12)*V+lane]=t118;
buf16[(t*17+13)*V+lane]=t120;
buf16[(t*17+14)*V+lane]=t123;
buf16[(t*17+15)*V+lane]=t125;
}
    }
    __syncthreads();
    for(int t=threadIdx.x/V;t<16;t+=T/V){
{
float t1=buf16[(0*17+t)*V+lane];
float t2=buf16[(1*17+t)*V+lane];
float t3=buf16[(2*17+t)*V+lane];
float t4=buf16[(3*17+t)*V+lane];
float t5=buf16[(4*17+t)*V+lane];
float t6=buf16[(5*17+t)*V+lane];
float t7=buf16[(6*17+t)*V+lane];
float t8=buf16[(7*17+t)*V+lane];
float t9=buf16[(8*17+t)*V+lane];
float t10=buf16[(9*17+t)*V+lane];
float t11=buf16[(10*17+t)*V+lane];
float t12=buf16[(11*17+t)*V+lane];
float t13=buf16[(12*17+t)*V+lane];
float t14=buf16[(13*17+t)*V+lane];
float t15=buf16[(14*17+t)*V+lane];
float t16=buf16[(15*17+t)*V+lane];
float t17=buf16[(16*17+t)*V+lane];
float t18=buf16[(17*17+t)*V+lane];
float t19=buf16[(18*17+t)*V+lane];
float t20=buf16[(19*17+t)*V+lane];
float t21=buf16[(20*17+t)*V+lane];
float t22=buf16[(21*17+t)*V+lane];
float t23=buf16[(22*17+t)*V+lane];
float t24=buf16[(23*17+t)*V+lane];
float t25=buf16[(24*17+t)*V+lane];
float t26=buf16[(25*17+t)*V+lane];
float t27=buf16[(26*17+t)*V+lane];
float t28=buf16[(27*17+t)*V+lane];
float t29=buf16[(28*17+t)*V+lane];
float t30=buf16[(29*17+t)*V+lane];
float t31=buf16[(30*17+t)*V+lane];
float t32=buf16[(31*17+t)*V+lane];
float t33=buf16[(32*17+t)*V+lane];
float t34=buf16[(33*17+t)*V+lane];
float t35=buf16[(34*17+t)*V+lane];
float t36=buf16[(35*17+t)*V+lane];
float t37=buf16[(36*17+t)*V+lane];
float t38=buf16[(37*17+t)*V+lane];
float t39=buf16[(38*17+t)*V+lane];
float t40=buf16[(39*17+t)*V+lane];
float t41=buf16[(40*17+t)*V+lane];
float t42=buf16[(41*17+t)*V+lane];
float t43=buf16[(42*17+t)*V+lane];
float t44=buf16[(43*17+t)*V+lane];
float t45=buf16[(44*17+t)*V+lane];
float t46=buf16[(45*17+t)*V+lane];
float t47=buf16[(46*17+t)*V+lane];
float t48=buf16[(47*17+t)*V+lane];
float t49=buf16[(48*17+t)*V+lane];
float t50=buf16[(49*17+t)*V+lane];
float t51=buf16[(50*17+t)*V+lane];
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
Y[(((t/2*8+0)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t85;
Y[(((t/2*8+0)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t88;
Y[(((t/2*8+1)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t91;
Y[(((t/2*8+1)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t93;
Y[(((t/2*8+2)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t96;
Y[(((t/2*8+2)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t100;
Y[(((t/2*8+3)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t102;
Y[(((t/2*8+3)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t104;
Y[(((t/2*8+4)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t106;
Y[(((t/2*8+4)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t108;
Y[(((t/2*8+5)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t112;
Y[(((t/2*8+5)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t116;
Y[(((t/2*8+6)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t118;
Y[(((t/2*8+6)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t120;
Y[(((t/2*8+7)*4+row)*m+g)*224+(t%2*2+0)*56+col]=t123;
Y[(((t/2*8+7)*4+row)*m+g)*224+(t%2*2+1)*56+col]=t125;
}
    }
}
extern "C" int map613(void*x,void*y,int m,int i,int opt,cudaStream_t st){
if(i==0&&opt==0){static int r=cudaFuncSetAttribute(pass613_0_0<32,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_0_0<32,384><<<m*7,384,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==1){static int r=cudaFuncSetAttribute(pass613_0_0<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_0_0<32,512><<<m*7,512,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==2){static int r=cudaFuncSetAttribute(pass613_0_0<32,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_0_0<32,640><<<m*7,640,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==3){static int r=cudaFuncSetAttribute(pass613_0_0<32,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_0_0<32,768><<<m*7,768,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==4){static int r=cudaFuncSetAttribute(pass613_0_0<32,832>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_0_0<32,832><<<m*7,832,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==5){static int r=cudaFuncSetAttribute(pass613_0_0<32,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_0_0<32,1024><<<m*7,1024,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==6){static int r=cudaFuncSetAttribute(pass613_0_0<16,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_0<16,384><<<m*14,384,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==7){static int r=cudaFuncSetAttribute(pass613_0_0<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_0<16,512><<<m*14,512,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==8){static int r=cudaFuncSetAttribute(pass613_0_0<16,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_0<16,640><<<m*14,640,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==9){static int r=cudaFuncSetAttribute(pass613_0_0<16,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_0<16,768><<<m*14,768,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==10){static int r=cudaFuncSetAttribute(pass613_0_0<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_0<16,256><<<m*14,256,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==11){static int r=cudaFuncSetAttribute(pass613_0_0<32,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_0_0<32,256><<<m*7,256,110976,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==12){static int r=cudaFuncSetAttribute(pass613_0_1<32,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_1<32,384><<<m*7,384,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==13){static int r=cudaFuncSetAttribute(pass613_0_1<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_1<32,512><<<m*7,512,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==14){static int r=cudaFuncSetAttribute(pass613_0_1<32,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_1<32,640><<<m*7,640,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==15){static int r=cudaFuncSetAttribute(pass613_0_1<32,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_1<32,768><<<m*7,768,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==16){static int r=cudaFuncSetAttribute(pass613_0_1<32,832>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_1<32,832><<<m*7,832,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==17){static int r=cudaFuncSetAttribute(pass613_0_1<32,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_1<32,1024><<<m*7,1024,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==18){static int r=cudaFuncSetAttribute(pass613_0_1<16,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_0_1<16,384><<<m*14,384,27744,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==19){static int r=cudaFuncSetAttribute(pass613_0_1<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_0_1<16,512><<<m*14,512,27744,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==20){static int r=cudaFuncSetAttribute(pass613_0_1<16,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_0_1<16,640><<<m*14,640,27744,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==21){static int r=cudaFuncSetAttribute(pass613_0_1<16,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_0_1<16,768><<<m*14,768,27744,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==22){static int r=cudaFuncSetAttribute(pass613_0_1<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_0_1<16,256><<<m*14,256,27744,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==0&&opt==23){static int r=cudaFuncSetAttribute(pass613_0_1<32,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_0_1<32,256><<<m*7,256,55488,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==1&&opt==0){static int r=cudaFuncSetAttribute(pass613_1_0<32,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_1_0<32,384><<<m*8,384,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==1){static int r=cudaFuncSetAttribute(pass613_1_0<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_1_0<32,512><<<m*8,512,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==2){static int r=cudaFuncSetAttribute(pass613_1_0<32,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_1_0<32,640><<<m*8,640,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==3){static int r=cudaFuncSetAttribute(pass613_1_0<32,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_1_0<32,768><<<m*8,768,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==4){static int r=cudaFuncSetAttribute(pass613_1_0<32,832>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_1_0<32,832><<<m*8,832,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==5){static int r=cudaFuncSetAttribute(pass613_1_0<32,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_1_0<32,1024><<<m*8,1024,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==6){static int r=cudaFuncSetAttribute(pass613_1_0<16,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_0<16,384><<<m*16,384,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==7){static int r=cudaFuncSetAttribute(pass613_1_0<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_0<16,512><<<m*16,512,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==8){static int r=cudaFuncSetAttribute(pass613_1_0<16,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_0<16,640><<<m*16,640,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==9){static int r=cudaFuncSetAttribute(pass613_1_0<16,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_0<16,768><<<m*16,768,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==10){static int r=cudaFuncSetAttribute(pass613_1_0<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_0<16,256><<<m*16,256,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==11){static int r=cudaFuncSetAttribute(pass613_1_0<32,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_1_0<32,256><<<m*8,256,215424,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==12){static int r=cudaFuncSetAttribute(pass613_1_1<32,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_1<32,384><<<m*8,384,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==13){static int r=cudaFuncSetAttribute(pass613_1_1<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_1<32,512><<<m*8,512,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==14){static int r=cudaFuncSetAttribute(pass613_1_1<32,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_1<32,640><<<m*8,640,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==15){static int r=cudaFuncSetAttribute(pass613_1_1<32,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_1<32,768><<<m*8,768,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==16){static int r=cudaFuncSetAttribute(pass613_1_1<32,832>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_1<32,832><<<m*8,832,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==17){static int r=cudaFuncSetAttribute(pass613_1_1<32,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_1<32,1024><<<m*8,1024,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==18){static int r=cudaFuncSetAttribute(pass613_1_1<16,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_1_1<16,384><<<m*16,384,53856,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==19){static int r=cudaFuncSetAttribute(pass613_1_1<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_1_1<16,512><<<m*16,512,53856,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==20){static int r=cudaFuncSetAttribute(pass613_1_1<16,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_1_1<16,640><<<m*16,640,53856,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==21){static int r=cudaFuncSetAttribute(pass613_1_1<16,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_1_1<16,768><<<m*16,768,53856,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==22){static int r=cudaFuncSetAttribute(pass613_1_1<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_1_1<16,256><<<m*16,256,53856,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==1&&opt==23){static int r=cudaFuncSetAttribute(pass613_1_1<32,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_1_1<32,256><<<m*8,256,107712,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==2&&opt==0){static int r=cudaFuncSetAttribute(pass613_2_0<32,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_2_0<32,384><<<m*7,384,215424,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==1){static int r=cudaFuncSetAttribute(pass613_2_0<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_2_0<32,512><<<m*7,512,215424,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==2){static int r=cudaFuncSetAttribute(pass613_2_0<32,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_2_0<32,640><<<m*7,640,215424,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==3){static int r=cudaFuncSetAttribute(pass613_2_0<32,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_2_0<32,768><<<m*7,768,215424,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==4){static int r=cudaFuncSetAttribute(pass613_2_0<32,832>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_2_0<32,832><<<m*7,832,215424,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==5){static int r=cudaFuncSetAttribute(pass613_2_0<32,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_2_0<32,1024><<<m*7,1024,215424,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==6){static int r=cudaFuncSetAttribute(pass613_2_0<16,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_0<16,384><<<m*14,384,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==7){static int r=cudaFuncSetAttribute(pass613_2_0<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_0<16,512><<<m*14,512,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==8){static int r=cudaFuncSetAttribute(pass613_2_0<16,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_0<16,640><<<m*14,640,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==9){static int r=cudaFuncSetAttribute(pass613_2_0<16,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_0<16,768><<<m*14,768,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==10){static int r=cudaFuncSetAttribute(pass613_2_0<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_0<16,256><<<m*14,256,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==11){static int r=cudaFuncSetAttribute(pass613_2_0<32,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,215424);if(r)return r;pass613_2_0<32,256><<<m*7,256,215424,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==12){static int r=cudaFuncSetAttribute(pass613_2_1<32,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_1<32,384><<<m*7,384,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==13){static int r=cudaFuncSetAttribute(pass613_2_1<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_1<32,512><<<m*7,512,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==14){static int r=cudaFuncSetAttribute(pass613_2_1<32,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_1<32,640><<<m*7,640,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==15){static int r=cudaFuncSetAttribute(pass613_2_1<32,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_1<32,768><<<m*7,768,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==16){static int r=cudaFuncSetAttribute(pass613_2_1<32,832>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_1<32,832><<<m*7,832,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==17){static int r=cudaFuncSetAttribute(pass613_2_1<32,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_1<32,1024><<<m*7,1024,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==18){static int r=cudaFuncSetAttribute(pass613_2_1<16,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_2_1<16,384><<<m*14,384,53856,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==19){static int r=cudaFuncSetAttribute(pass613_2_1<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_2_1<16,512><<<m*14,512,53856,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==20){static int r=cudaFuncSetAttribute(pass613_2_1<16,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_2_1<16,640><<<m*14,640,53856,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==21){static int r=cudaFuncSetAttribute(pass613_2_1<16,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_2_1<16,768><<<m*14,768,53856,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==22){static int r=cudaFuncSetAttribute(pass613_2_1<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,53856);if(r)return r;pass613_2_1<16,256><<<m*14,256,53856,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==2&&opt==23){static int r=cudaFuncSetAttribute(pass613_2_1<32,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,107712);if(r)return r;pass613_2_1<32,256><<<m*7,256,107712,st>>>((float*)x,(__half*)y,m);return cudaGetLastError();}
if(i==3&&opt==0){static int r=cudaFuncSetAttribute(pass613_3_0<32,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_3_0<32,384><<<m*7,384,110976,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==1){static int r=cudaFuncSetAttribute(pass613_3_0<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_3_0<32,512><<<m*7,512,110976,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==2){static int r=cudaFuncSetAttribute(pass613_3_0<32,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_3_0<32,640><<<m*7,640,110976,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==3){static int r=cudaFuncSetAttribute(pass613_3_0<32,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_3_0<32,768><<<m*7,768,110976,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==4){static int r=cudaFuncSetAttribute(pass613_3_0<32,832>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_3_0<32,832><<<m*7,832,110976,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==5){static int r=cudaFuncSetAttribute(pass613_3_0<32,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_3_0<32,1024><<<m*7,1024,110976,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==6){static int r=cudaFuncSetAttribute(pass613_3_0<16,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_0<16,384><<<m*14,384,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==7){static int r=cudaFuncSetAttribute(pass613_3_0<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_0<16,512><<<m*14,512,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==8){static int r=cudaFuncSetAttribute(pass613_3_0<16,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_0<16,640><<<m*14,640,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==9){static int r=cudaFuncSetAttribute(pass613_3_0<16,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_0<16,768><<<m*14,768,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==10){static int r=cudaFuncSetAttribute(pass613_3_0<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_0<16,256><<<m*14,256,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==11){static int r=cudaFuncSetAttribute(pass613_3_0<32,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,110976);if(r)return r;pass613_3_0<32,256><<<m*7,256,110976,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==12){static int r=cudaFuncSetAttribute(pass613_3_1<32,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_1<32,384><<<m*7,384,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==13){static int r=cudaFuncSetAttribute(pass613_3_1<32,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_1<32,512><<<m*7,512,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==14){static int r=cudaFuncSetAttribute(pass613_3_1<32,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_1<32,640><<<m*7,640,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==15){static int r=cudaFuncSetAttribute(pass613_3_1<32,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_1<32,768><<<m*7,768,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==16){static int r=cudaFuncSetAttribute(pass613_3_1<32,832>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_1<32,832><<<m*7,832,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==17){static int r=cudaFuncSetAttribute(pass613_3_1<32,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_1<32,1024><<<m*7,1024,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==18){static int r=cudaFuncSetAttribute(pass613_3_1<16,384>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_3_1<16,384><<<m*14,384,27744,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==19){static int r=cudaFuncSetAttribute(pass613_3_1<16,512>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_3_1<16,512><<<m*14,512,27744,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==20){static int r=cudaFuncSetAttribute(pass613_3_1<16,640>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_3_1<16,640><<<m*14,640,27744,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==21){static int r=cudaFuncSetAttribute(pass613_3_1<16,768>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_3_1<16,768><<<m*14,768,27744,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==22){static int r=cudaFuncSetAttribute(pass613_3_1<16,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,27744);if(r)return r;pass613_3_1<16,256><<<m*14,256,27744,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
if(i==3&&opt==23){static int r=cudaFuncSetAttribute(pass613_3_1<32,256>,cudaFuncAttributeMaxDynamicSharedMemorySize,55488);if(r)return r;pass613_3_1<32,256><<<m*7,256,55488,st>>>((__half*)x,(float*)y,m);return cudaGetLastError();}
return -1;}
""",
    'libgf655.so': r"""__constant__ unsigned short perm655[2601]={1508,1304,1504,80,1480,1517,1967,1300,1100,1500,1526,2426,335,1485,76,1276,1313,1963,1520,2120,1529,2579,1096,1296,52,89,1322,1939,1976,2422,331,1281,437,1487,1514,1814,845,1457,1495,1507,1516,1519,1916,2069,72,1072,1109,1959,98,1985,2398,2435,57,307,344,1316,1944,2116,1511,1521,1661,2171,1325,2575,1092,1118,2418,2444,131,386,1481,1486,1528,2528,327,1077,92,353,1979,2092,2129,2403,312,433,1283,1310,1810,101,1988,2551,2588,998,1202,1498,1502,1525,2375,841,1291,1303,1312,1315,1453,1912,2065,1112,2112,2138,2438,59,86,347,409,446,1307,1317,1657,1786,1823,1946,1973,2097,2167,29,1479,1121,2571,2447,2597,1509,1522,1559,2222,67,79,88,91,817,854,1429,1466,1888,1925,1954,1966,1975,1978,2041,2078,356,2556,127,382,1277,1282,1324,2524,1355,1505,429,1079,1106,1806,83,93,455,1633,1670,1832,1970,1980,2132,2143,2180,2405,2432,314,341,414,994,1198,1294,1298,1321,1791,2371,837,1087,1099,1108,1111,1449,1908,2061,863,1475,1934,2087,2413,2425,2434,2437,2141,2591,53,58,100,103,140,322,334,343,346,358,395,822,1434,1893,1940,1945,1987,2046,2500,2537,2600,1523,2273,1103,1113,1653,2163,25,1275,1679,2189,2429,2439,1305,1318,1555,2218,70,74,97,338,348,449,970,1007,1174,1211,1638,1826,1957,1961,1984,2099,2126,2148,2347,2384,641,743,1491,1493,123,378,1073,1078,1120,2520,149,404,857,1469,1928,2081,2107,2119,2128,2131,2399,2404,2446,2546,458,1835,2558,2585,108,308,313,355,363,1301,1351,2505,1,38,51,866,1478,1937,1938,2090,2566,2578,2587,2590,1253,1503,1510,1512,1518,1610,1712,2018,990,1090,1094,1117,1194,2367,81,94,1531,1568,1968,1981,2194,2231,1016,1220,1673,2123,2133,2183,2393,2416,2420,2443,325,329,352,416,443,975,1179,1793,1820,2352,1049,1499,1682,2192,2582,2592,77,143,398,424,436,445,448,824,851,1319,1327,1364,1436,1463,1801,1813,1822,1825,1895,1922,1964,2048,2075,2093,2098,2140,2269,2540,21,1071,47,2397,1101,1114,1551,2214,832,844,853,856,1444,1456,1465,1468,1577,1903,1915,1924,1927,2056,2068,2077,2080,2240,2427,2440,6,152,306,407,2549,2552,2557,2599,336,349,637,739,1287,1289,1536,2199,440,450,1010,1214,1640,1667,1817,1827,2110,2114,2137,2150,2177,2387,896,1496,1513,1515,1763,1865,1097,1347,95,848,858,1373,1460,1470,1648,1660,1669,1672,1919,1929,1982,2072,2082,2158,2170,2179,2182,2245,2282,2423,1019,1223,2396,2569,2573,2596,110,137,332,365,392,410,415,457,1249,1299,1306,1308,1314,1332,1606,1708,1787,1792,1834,2014,2507,2534,41,2091,63,65,118,130,139,142,373,385,394,397,613,650,715,752,818,823,865,1045,1295,1430,1435,1477,1571,1889,1894,1936,1950,1952,2042,2047,2089,2121,2134,2234,2515,2527,2536,2539,1664,1674,2174,2184,50,2550,427,431,454,977,1004,1181,1208,1804,1808,1831,2354,2381,1115,2265,1580,2243,2580,2593,2291,2441,75,82,84,90,134,144,350,389,399,835,839,862,985,997,1006,1009,1189,1201,1210,1213,1225,1262,1367,1447,1451,1474,1582,1619,1634,1639,1681,1684,1721,1906,1910,1933,1962,1969,1971,1977,1990,2027,2059,2063,2086,2117,2144,2149,2191,2250,2362,2374,2383,2386,2531,2541,590,1490,633,735,1083,1085,71,659,761,1021,1058,1958,2409,2411,8,35,408,1376,1785,2576,104,109,151,318,320,359,364,406,438,451,618,720,892,1292,1309,1311,1538,1565,1759,1815,1828,1861,2201,2228,2501,2506,2548,1001,1011,1205,1215,1651,1655,1678,2161,2165,2188,2378,2388,16,28,37,40,816,1428,1887,2040,794,1494,1527,2477,1095,1102,1104,1110,1245,1602,1704,2010,846,859,1458,1471,1546,1558,1567,1570,1917,1930,2070,2083,2209,2221,2230,2233,1271,1628,1730,2036,2135,2285,2421,2428,2430,2436,121,125,148,330,337,339,345,376,380,403,434,971,976,1018,1175,1180,1222,1230,1334,1361,1587,1689,1811,1995,2348,2353,2395,2518,2522,2545,1041,1091,1067,2417,32,42,1632,2142,2294,2594,68,85,87,326,653,755,842,868,905,1026,1342,1354,1363,1366,1454,1562,1572,1662,1675,1735,1772,1837,1874,1913,1955,1972,1974,2066,2103,2105,2172,2185,2225,2235,988,992,1015,1192,1196,1219,2365,2369,2392,2,7,49,102,357,662,764,2499,2562,2564,132,145,387,400,586,1286,1532,1537,1579,2195,2200,2242,2529,2542,452,1265,1358,1368,1622,1658,1724,1829,2030,2115,2122,2124,2130,2168,2252,2279,233,692,1483,1492,888,1088,1105,1107,1755,1857,860,914,1061,1472,1781,1883,1931,2084,2111,2260,2272,2281,2284,2414,2431,2433,19,23,46,969,1173,1274,1631,1733,2039,2346,2574,2581,2583,2589,128,323,340,342,383,420,422,620,647,722,749,790,873,999,1012,1203,1216,1290,1323,1328,1333,1375,1549,1553,1576,1740,1797,1799,1842,2212,2216,2239,2376,2389,2473,2525,1070,2570,62,562,599,628,640,649,652,730,742,751,754,828,830,1440,1442,1899,1901,1949,2052,2054,1676,2186,2276,2286,0,432,439,441,447,995,1199,1232,1259,1345,1349,1372,1589,1616,1691,1718,1809,1816,1818,1824,1997,2024,2372,30,43,1530,2193,1560,1573,2223,2236,66,99,146,401,428,644,654,746,756,766,803,840,847,849,855,908,1028,1055,1240,1252,1261,1264,1452,1459,1461,1467,1597,1609,1618,1621,1644,1646,1699,1711,1720,1723,1775,1805,1877,1911,1918,1920,1926,1953,1986,2005,2017,2026,2029,2064,2071,2073,2079,2108,2125,2127,2154,2156,2246,2251,2293,2449,2486,2543,582,1082,608,836,1036,1048,1057,1060,1448,1907,2060,2408,26,917,1326,1784,1886,2567,2584,2586,114,116,229,317,369,371,567,614,619,661,688,716,721,763,1279,1288,1356,1369,1556,2219,2511,2513,1013,1217,1256,1266,1613,1623,1656,1663,1665,1671,1715,1725,2021,2031,2166,2173,2175,2181,2263,2267,2290,2390,488,539,947,1151,1406,1488,1489,1497,1501,1506,1524,2324,786,1086,1119,2469,812,1052,1062,1652,2162,2412,2445,2495,126,133,135,141,321,354,381,388,390,396,425,442,444,631,635,658,733,737,760,771,875,902,981,983,1185,1187,1226,1231,1273,1352,1583,1588,1630,1685,1690,1732,1742,1769,1802,1819,1821,1844,1871,1991,1996,2038,2358,2360,2454,2523,2530,2532,2538,44,2244,55,64,122,205,242,377,602,664,701,833,850,852,883,895,904,907,1022,1027,1069,1445,1462,1464,1574,1750,1762,1771,1774,1852,1864,1873,1876,1904,1921,1923,1942,1951,2057,2074,2076,2102,2237,2274,2287,2519,993,1000,1002,1008,1197,1204,1206,1212,1243,1247,1270,1600,1604,1627,1702,1706,1729,2008,2012,2035,2370,2377,2379,2385,12,14,611,612,714,2561,642,655,744,757,1542,1544,2205,2207,806,899,909,989,1039,1043,1066,1193,1370,1649,1666,1668,1766,1776,1868,1878,2106,2139,2159,2176,2178,2270,2366,2489,284,1484,225,684,1075,1084,251,710,2401,2410,24,31,33,39,815,1224,1581,1683,1989,2498,2565,2598,119,136,138,210,310,319,374,391,393,419,484,535,569,596,638,669,740,869,874,916,943,1147,1254,1267,1284,1285,1293,1297,1302,1320,1338,1340,1402,1554,1561,1563,1569,1611,1624,1713,1726,1736,1741,1783,1796,1838,1843,1885,2019,2032,2217,2224,2226,2232,2320,2516,2533,2535,20,1020,577,589,598,601,827,1050,1063,1439,1550,1898,2051,2213,2288,423,456,773,800,886,890,913,986,1003,1005,1190,1207,1209,1250,1350,1357,1359,1365,1607,1709,1753,1757,1780,1800,1833,1855,1859,1882,2015,2363,2380,2382,2456,2483,60,61,69,73,78,96,245,460,497,511,548,593,603,656,704,758,781,793,802,805,831,864,919,956,1046,1123,1160,1346,1378,1415,1443,1476,1643,1902,1935,1947,1948,1956,1960,1965,1983,2055,2088,2095,2104,2153,2256,2258,2296,2333,2464,2476,2485,2488,17,34,36,254,713,867,1734,1836,2554,2563,113,280,368,563,568,610,624,626,726,728,897,910,1280,1547,1564,1566,1764,1777,1866,1879,2210,2227,2229,2510,797,807,1268,1625,1647,1680,1727,2033,2157,2190,2268,2275,2277,2283,2480,2490,480,531,939,1080,1081,1089,1093,1098,1116,1143,1398,2316,506,557,965,1064,1169,1424,2264,2342,2406,2407,2415,2419,2424,2442,117,150,212,239,315,316,324,328,333,351,372,405,412,421,465,516,580,584,607,636,643,645,651,671,698,738,745,747,753,767,772,814,893,924,980,1128,1184,1236,1238,1343,1360,1362,1383,1593,1595,1695,1697,1760,1789,1798,1862,2001,2003,2301,2357,2450,2455,2497,2514,2547,56,220,232,241,244,256,293,632,679,691,700,703,734,820,829,1032,1034,1432,1441,1891,1900,1943,2044,2053,784,788,811,984,1017,1188,1221,1248,1255,1257,1263,1605,1612,1614,1620,1707,1714,1716,1722,2013,2020,2022,2028,2361,2394,2467,2471,2494,11,561,591,604,1541,2204,236,246,500,551,695,705,911,959,1044,1051,1053,1059,1163,1244,1418,1601,1636,1645,1703,1778,1880,2009,2100,2101,2109,2113,2118,2136,2146,2155,2261,2278,2280,2336,276,1076,302,1040,2402,15,48,509,560,765,968,1172,1427,2345,2448,2559,2560,2568,2572,2577,2595,106,115,206,211,253,261,311,361,370,587,629,646,648,665,670,712,731,748,750,795,808,879,881,1337,1545,1578,1746,1748,1848,1850,2208,2241,2478,2491,2503,2512,223,227,250,417,418,426,430,435,453,467,494,518,545,682,686,709,791,891,898,900,906,926,953,973,982,1130,1157,1177,1186,1241,1258,1260,1341,1374,1385,1412,1598,1615,1617,1700,1717,1719,1758,1765,1767,1773,1794,1795,1803,1807,1812,1830,1860,1867,1869,1875,2006,2023,2025,2303,2330,2350,2359,2474,296,475,487,496,499,526,538,547,550,605,825,826,834,838,843,861,887,934,946,955,958,1037,1054,1056,1138,1150,1159,1162,1393,1405,1414,1417,1437,1438,1446,1450,1455,1473,1754,1856,1896,1897,1905,1909,1914,1932,2049,2050,2058,2062,2067,2085,2096,2255,2311,2323,2332,2335,4,13,204,305,663,2555,234,247,573,575,623,693,706,725,1534,1543,2197,2206,491,501,542,552,809,950,960,1154,1164,1409,1419,1641,1642,1650,1654,1659,1677,2151,2152,2160,2164,2169,2187,2259,2292,2327,2337,2492,182,1482,111,112,120,124,129,147,230,263,290,366,367,375,379,384,402,413,461,466,508,512,517,559,585,592,594,600,627,660,689,729,762,777,779,884,901,903,920,925,967,1124,1129,1171,1235,1330,1339,1379,1384,1426,1592,1694,1751,1768,1770,1790,1853,1870,1872,2000,2297,2302,2344,2460,2462,2508,2509,2517,2521,2526,2544,271,283,292,295,581,821,1031,1433,1892,2045,478,482,505,529,533,556,789,796,798,804,937,941,964,978,979,987,991,996,1014,1141,1145,1168,1182,1183,1191,1195,1200,1218,1239,1272,1396,1400,1423,1596,1629,1698,1731,2004,2037,2314,2318,2341,2355,2356,2364,2368,2373,2391,2472,2479,2481,2487,248,287,297,707,785,1035,1068,1637,2147,2248,2257,2468,9,10,18,22,27,45,459,510,918,1122,1377,2295,107,178,216,218,257,262,304,362,489,502,540,553,578,595,597,616,625,675,677,718,727,878,948,961,1152,1165,1278,1407,1420,1539,1540,1548,1552,1557,1575,1745,1847,2202,2203,2211,2215,2220,2238,2325,2338,2504,228,235,237,243,274,278,301,485,536,687,694,696,702,782,799,801,882,915,944,974,1148,1178,1228,1237,1335,1336,1344,1348,1353,1371,1403,1585,1594,1687,1696,1749,1782,1851,1884,1993,2002,2321,2351,2465,2482,2484,54,154,191,224,683,1024,1033,1941,5,255,285,298,572,1535,2198,503,554,962,1166,1421,2253,2254,2262,2266,2271,2289,2339,174,1074,200,2400,159,221,238,240,281,309,471,473,522,524,576,609,621,622,630,634,639,657,680,697,699,723,724,732,736,741,759,776,871,880,930,932,1134,1136,1331,1389,1391,1738,1747,1840,1849,2307,2309,2459,483,490,492,498,534,541,543,549,780,813,942,949,951,957,1146,1153,1155,1161,1233,1234,1242,1246,1251,1269,1401,1408,1410,1416,1590,1591,1599,1603,1608,1626,1692,1693,1701,1705,1710,1728,1998,1999,2007,2011,2016,2034,2319,2326,2328,2334,2463,2496,194,299,479,530,938,1029,1030,1038,1042,1047,1065,1142,1397,2094,2249,2315,203,2553,215,267,269,565,574,617,674,719,161,188,219,252,279,286,288,294,411,476,493,495,527,544,546,678,711,769,778,876,877,885,889,894,912,935,952,954,1139,1156,1158,1229,1394,1411,1413,1586,1688,1743,1744,1752,1756,1761,1779,1788,1845,1846,1854,1858,1863,1881,1994,2312,2329,2331,2452,2461,169,181,190,193,275,819,1025,1431,1890,2043,185,195,1635,2145,105,155,160,202,208,217,272,289,291,360,470,521,570,571,579,583,588,606,667,676,872,929,1133,1388,1739,1841,2306,2502,172,176,199,474,507,525,558,774,775,783,787,792,810,933,966,972,1137,1170,1176,1392,1425,2310,2343,2349,2457,2458,2466,2470,2475,2493,3,153,183,196,266,566,1533,2196,179,213,214,222,226,231,249,270,303,463,472,514,523,672,673,681,685,690,708,770,922,931,1126,1135,1329,1381,1390,2299,2308,2453,197,2247,165,167,209,259,268,615,668,717,177,184,186,192,468,469,477,481,486,504,519,520,528,532,537,555,927,928,936,940,945,963,1131,1132,1140,1144,1149,1167,1227,1386,1387,1395,1399,1404,1422,1584,1686,1992,2304,2305,2313,2317,2322,2340,173,1023,170,187,189,264,265,273,277,282,300,464,515,870,923,1127,1382,1737,1839,2300,164,260,564,168,201,768,2451,157,166,207,666,162,163,171,175,180,198,462,513,921,1125,1380,2298,158,258,156};
#include <type_traits>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using h2=__half2;
template<int T,int LDW,int F,int Occ>
__global__ void __launch_bounds__(T*7,Occ) work655(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m,int start){
    int g=perm655[start+blockIdx.y],tid=threadIdx.x,row=tid%T,outer=tid/T,base=blockIdx.x*T;
    constexpr int H=T*7,D=4*H,L=7*D;
    extern __shared__ __align__(16) h2 cache417[];
    X+=g*m*112;
    Y+=g*m*112;
    W+=g*4802;
    B+=g*196;
    float2 *cw=(float2*)(cache417+L);


    #pragma unroll 4
    for(int i=tid;i<4802;i+=H){
        auto f=__half22float2(W[i]);
        if constexpr(LDW==0)cw[i]=f;
        if constexpr(LDW==1)cw[(i/7)*8+i%7]=f;
        if constexpr(LDW==2)cw[i%7<6?i/7*6+i%7:4116+i/7]=f;
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        auto a=X+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        h2 u=a[0],b=a[14],c=a[56*m],d=a[56*m+14],h=__hsub2(c,u);
        auto v=cache417+j*H+tid;
        v[0]=u;v[D]=b;v[2*D]=__hsub2(b,h);v[3*D]=d;v[4*D]=c;v[5*D]=h;v[6*D]=__hsub2(d,h);
    }
    
    __syncthreads();
    auto w=cw+outer*(LDW==2?588:(LDW==1?784:686));
    auto a=cache417+outer*D+row*7;
    using R=typename std::conditional<F,float2,h2>::type;
    R out[4][7];
    #pragma unroll
    for(int i=0;i<2;i++)for(int j=0;j<7;j++){
        auto e=reinterpret_cast<const float2*>(B)[outer*14+i*7+j];
        if constexpr(F)out[i*2][j]=e;else out[i*2][j]=__float22half2_rn(e);
    }
    auto dot=[&](int z,int k,h2 x,int p){
        #pragma unroll
        for(int l=0;l<2;l++){
            auto d=l?x.y:x.x;

            int col=((z*7+k)*2+l);
            auto add=[&](int n,float2 v){
                out[p][n].x=__fmaf_rn(__half2float(d),v.x,out[p][n].x);
                out[p][n].y=__fmaf_rn(__half2float(d),v.y,out[p][n].y);
            };
            if constexpr(LDW==0){
                #pragma unroll
                for(int n=0;n<7;n++)add(n,w[col*7+n]);
            }else{
                #pragma unroll
                for(int n=0;n<3;n++){
                    float4 f=((float4*)w)[col*(LDW==2?3:4)+n];
                    add(2*n,make_float2(f.x,f.y));
                    add(2*n+1,make_float2(f.z,f.w));
                }
                add(6,LDW==2?cw[4116+outer*98+col]:w[col*8+6]);
            }
        }
    };
    h2 t[7],s[7];
    #pragma unroll
    for(int k=0;k<7;k++){
        h2 u=a[k],c=a[2*H+k];
        t[k]=__hsub2(c,u);
        dot(0,k,u,0);dot(4,k,c,2);
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        if constexpr(F)out[1][j]=make_float2(out[0][j].x+out[2][j].x,out[0][j].y+out[2][j].y);
        else out[1][j]=__hadd2(out[0][j],out[2][j]);
    }
    #pragma unroll
    for(int k=0;k<7;k++){
        auto u=a[H+k],v=a[3*H+k],q=t[k];
        dot(1,k,u,0);dot(3,k,v,2);dot(5,k,q,1);
        t[k]=__hsub2(u,q);s[k]=__hsub2(v,q);
    }
    #pragma unroll
    for(int j=0;j<7;j++)out[3][j]=out[1][j];
    #pragma unroll
    for(int k=0;k<7;k++){dot(2,k,t[k],1);dot(6,k,s[k],3);}
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++)for(int j=0;j<7;j++){
        if constexpr(F)a[i*H+j]=__float22half2_rn(out[i][j]);
        else a[i*H+j]=out[i][j];
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++){
        auto dst=Y+((j/2*m+base+tid/7)*4+j%2)*7+tid%7;
        auto v=cache417+j*H+tid;
        h2 z=__hadd2(__hadd2(v[0],v[4*D]),v[5*D]);
        dst[0]=__hadd2(v[0],v[D]);dst[14]=__hadd2(v[2*D],z);
        dst[56*m]=__hadd2(v[3*D],v[4*D]);dst[56*m+14]=__hadd2(z,v[6*D]);
    }
}
template<int T,int L,int F,int Occ>
int launch655(h2*x,h2*w,float*b,h2*y,int m,int start,int size,cudaStream_t st){
    constexpr int sz=4*(T*196+2*(L==1?5488:4802));
    if(m%T)return -1;
    static int rc=cudaFuncSetAttribute(work655<T,L,F,Occ>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return 100+rc;
    work655<T,L,F,Occ><<<dim3(m/T,size),T*7,sz,st>>>(x,w,b,y,m,start);
    return cudaGetLastError();
}

template<int T,int LDW,int F,int ALIGN,int XY>
__global__ void faster(const h2* __restrict__ X,const h2* __restrict__ W,const float* __restrict__ B,h2* __restrict__ Y,int m,int start){
    int g=perm655[start+blockIdx.y],tid=threadIdx.x,row=tid%T,outer=tid/T,base=blockIdx.x*T;
    constexpr int H=T*7,D=4*H,L=7*D;
    extern __shared__ __align__(16) h2 cache417[];
    X+=g*m*112;
    Y+=g*m*112;
    W+=g*(ALIGN?5488:4802);
    B+=g*196;
    h2 *cw=cache417+L;
    if constexpr(LDW){
        for(int i=tid;i<(ALIGN?1372:2401);i+=H){
            if constexpr(ALIGN){
                unsigned q=__cvta_generic_to_shared(cw+4*i);
                asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(q),"l"(W+4*i):"memory");
            }else{
                unsigned a=__cvta_generic_to_shared(cw+2*i);
            asm volatile("cp.async.ca.shared.global [%0],[%1],8;"::"r"(a),"l"(W+2*i):"memory");}
        }
        asm volatile("cp.async.commit_group;");
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        auto a=X+(XY?((j/2*m+base+(j%2)*(T/2)+tid/14)*28+tid%14):((j/2*m+base+tid/7)*4+j%2)*7+tid%7);
        h2 u=a[0],b=a[14],c=a[56*m],d=a[56*m+14],h=__hsub2(c,u);
        auto v=cache417+(XY?((j/2*2+tid%14/7)*H+(j%2*T/2+tid/14)*7+tid%7):j*H+tid);
        v[0]=u;v[D]=b;v[2*D]=__hsub2(b,h);v[3*D]=d;v[4*D]=c;v[5*D]=h;v[6*D]=__hsub2(d,h);
    }
    if constexpr(LDW)asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    auto w=(LDW?cw:W)+outer*(ALIGN?784:686);
    auto a=cache417+outer*D+row*7;
    using R=typename std::conditional<F,float2,h2>::type;
    R out[4][7];
    #pragma unroll
    for(int i=0;i<2;i++)for(int j=0;j<7;j++){
        auto e=reinterpret_cast<const float2*>(B)[outer*14+i*7+j];
        if constexpr(F)out[i*2][j]=e;else out[i*2][j]=__float22half2_rn(e);
    }
    auto dot=[&](int z,int k,h2 x,int p){
        #pragma unroll
        for(int l=0;l<2;l++){
            auto d=l?x.y:x.x;
            #pragma unroll
            for(int n=0;n<7;n++){
                h2 v;
                if constexpr(ALIGN){
                    auto U=((const uint4*)w)[((z*7+k)*2+l)*2+n/4];
                    v=((h2*)&U)[n%4];
                }else v=w[((z*7+k)*2+l)*7+n];
                if constexpr(F){
                    auto vv=__half22float2(v);
                    out[p][n].x=__fmaf_rn(__half2float(d),vv.x,out[p][n].x);
                    out[p][n].y=__fmaf_rn(__half2float(d),vv.y,out[p][n].y);
                }else out[p][n]=__hfma2(__half2half2(d),v,out[p][n]);
            }
        }
    };
    h2 t[7],s[7];
    #pragma unroll
    for(int k=0;k<7;k++){
        h2 u=a[k],c=a[2*H+k];
        t[k]=__hsub2(c,u);
        dot(0,k,u,0);dot(4,k,c,2);
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        if constexpr(F)out[1][j]=make_float2(out[0][j].x+out[2][j].x,out[0][j].y+out[2][j].y);
        else out[1][j]=__hadd2(out[0][j],out[2][j]);
    }
    #pragma unroll
    for(int k=0;k<7;k++){
        auto u=a[H+k],v=a[3*H+k],q=t[k];
        dot(1,k,u,0);dot(3,k,v,2);dot(5,k,q,1);
        t[k]=__hsub2(u,q);s[k]=__hsub2(v,q);
    }
    #pragma unroll
    for(int j=0;j<7;j++)out[3][j]=out[1][j];
    #pragma unroll
    for(int k=0;k<7;k++){dot(2,k,t[k],1);dot(6,k,s[k],3);}
    #pragma unroll
    for(int i=0;i<4;i++)for(int j=0;j<7;j++){
        if constexpr(F)a[i*H+j]=__float22half2_rn(out[i][j]);
        else a[i*H+j]=out[i][j];
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++){
        auto dst=Y+(XY?((j/2*m+base+(j%2)*(T/2)+tid/14)*28+tid%14):((j/2*m+base+tid/7)*4+j%2)*7+tid%7);
        auto v=cache417+(XY?((j/2*2+tid%14/7)*H+(j%2*T/2+tid/14)*7+tid%7):j*H+tid);
        h2 z=__hadd2(__hadd2(v[0],v[4*D]),v[5*D]);
        dst[0]=__hadd2(v[0],v[D]);dst[14]=__hadd2(v[2*D],z);
        dst[56*m]=__hadd2(v[3*D],v[4*D]);dst[56*m+14]=__hadd2(z,v[6*D]);
    }
}
template<int T,int L,int F,int ALIGN,int XY>
int choose(h2*x,h2*w,float*b,h2*y,int m,int start,int size,cudaStream_t st){
    constexpr int sz=4*(T*196+L*(ALIGN?5488:4802));
    if(m%T)return -1;
    static int rc=cudaFuncSetAttribute(faster<T,L,F,ALIGN,XY>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
    if(rc)return 200+rc;
    faster<T,L,F,ALIGN,XY><<<dim3(m/T,size),T*7,sz,st>>>(x,w,b,y,m,start);
    return cudaGetLastError();
}


extern "C" int prod655(h2*x,h2*w,float*b,h2*y,int m,int top,cudaStream_t st){
    if(int code=cudaGetLastError())return 400+code;
    if(top<0||top>2601||m%16)return -1;
    if(top>0){
        int rc=m%32?launch655<16,0,1,4>(x,w,b,y,m,0,top,st):launch655<32,0,1,3>(x,w,b,y,m,0,top,st);
        if(rc)return 300+rc;
    }
    if(top==2601)return 0;
    return m%32?choose<16,1,0,0,0>(x,w,b,y,m,top,2601-top,st):choose<32,1,0,0,1>(x,w,b,y,m,top,2601-top,st);
}
""",
    'libgf95.so': r"""#include <cuda_runtime.h>
#include <stdint.h>

template<int V,int T>
__global__ void fuse95_0(const float*__restrict__ X,float*__restrict__ Y,int m,int n){
    constexpr int A=10,B=8,C=4,D=4,R=115,S=51,L=A*C;
    extern __shared__ float shared[];
    int span=m*n,tid=threadIdx.x,tx=tid%V,i=blockIdx.x*V+tx;
    for(int y=tid/V;y<S;y+=T/V){
        const float *x=X+y*span+i;
        auto u=shared+(y*(L+1))*V+tx;

float t1=x[0LL*S*span];
float t2=x[1LL*S*span];
float t3=x[2LL*S*span];
float t4=x[3LL*S*span];
float t5=x[4LL*S*span];
float t6=x[5LL*S*span];
float t7=x[6LL*S*span];
float t8=x[7LL*S*span];
float t9=x[8LL*S*span];
float t10=x[9LL*S*span];
float t11=x[10LL*S*span];
float t12=x[11LL*S*span];
float t13=x[12LL*S*span];
float t14=x[13LL*S*span];
float t15=x[14LL*S*span];
float t16=x[15LL*S*span];
float t17=x[16LL*S*span];
float t18=x[17LL*S*span];
float t19=x[18LL*S*span];
float t20=x[19LL*S*span];
float t21=x[20LL*S*span];
float t22=x[21LL*S*span];
float t23=x[22LL*S*span];
float t24=x[23LL*S*span];
float t25=x[24LL*S*span];
float t26=x[25LL*S*span];
float t27=x[26LL*S*span];
float t28=x[27LL*S*span];
float t29=x[28LL*S*span];
float t30=x[29LL*S*span];
float t31=x[30LL*S*span];
float t32=x[31LL*S*span];
float t33=x[32LL*S*span];
float t34=x[33LL*S*span];
float t35=x[34LL*S*span];
float t36=x[35LL*S*span];
float t37=x[36LL*S*span];
float t38=x[37LL*S*span];
float t39=x[38LL*S*span];
float t40=x[39LL*S*span];
float t41=x[40LL*S*span];
float t42=x[41LL*S*span];
float t43=x[42LL*S*span];
float t44=x[43LL*S*span];
float t45=x[44LL*S*span];
float t46=x[45LL*S*span];
float t47=x[46LL*S*span];
float t48=x[47LL*S*span];
float t49=x[48LL*S*span];
float t50=x[49LL*S*span];
float t51=x[50LL*S*span];
float t52=x[51LL*S*span];
float t53=x[52LL*S*span];
float t54=x[53LL*S*span];
float t55=x[54LL*S*span];
float t56=x[55LL*S*span];
float t57=x[56LL*S*span];
float t58=x[57LL*S*span];
float t59=x[58LL*S*span];
float t60=x[59LL*S*span];
float t61=x[60LL*S*span];
float t62=x[61LL*S*span];
float t63=x[62LL*S*span];
float t64=x[63LL*S*span];
float t65=x[64LL*S*span];
float t66=x[65LL*S*span];
float t67=x[66LL*S*span];
float t68=x[67LL*S*span];
float t69=x[68LL*S*span];
float t70=x[69LL*S*span];
float t71=x[70LL*S*span];
float t72=x[71LL*S*span];
float t73=x[72LL*S*span];
float t74=x[73LL*S*span];
float t75=x[74LL*S*span];
float t76=x[75LL*S*span];
float t77=x[76LL*S*span];
float t78=x[77LL*S*span];
float t79=x[78LL*S*span];
float t80=x[79LL*S*span];
float t81=x[80LL*S*span];
float t82=x[81LL*S*span];
float t83=x[82LL*S*span];
float t84=x[83LL*S*span];
float t85=x[84LL*S*span];
float t86=x[85LL*S*span];
float t87=x[86LL*S*span];
float t88=x[87LL*S*span];
float t89=x[88LL*S*span];
float t90=x[89LL*S*span];
float t91=x[90LL*S*span];
float t92=x[91LL*S*span];
float t93=x[92LL*S*span];
float t94=x[93LL*S*span];
float t95=x[94LL*S*span];
float t96=x[95LL*S*span];
float t97=x[96LL*S*span];
float t98=x[97LL*S*span];
float t99=x[98LL*S*span];
float t100=x[99LL*S*span];
float t101=x[100LL*S*span];
float t102=x[101LL*S*span];
float t103=x[102LL*S*span];
float t104=x[103LL*S*span];
float t105=x[104LL*S*span];
float t106=x[105LL*S*span];
float t107=x[106LL*S*span];
float t108=x[107LL*S*span];
float t109=x[108LL*S*span];
float t110=x[109LL*S*span];
float t111=x[110LL*S*span];
float t112=x[111LL*S*span];
float t113=x[112LL*S*span];
float t114=x[113LL*S*span];
float t115=x[114LL*S*span];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
u[0*V]=t218;
u[1*V]=t221;
u[2*V]=t223;
u[3*V]=t224;
u[4*V]=t229;
u[5*V]=-t215;
u[6*V]=t233;
u[7*V]=t239;
u[8*V]=t244;
u[9*V]=t250;
u[10*V]=t254;
u[11*V]=t203;
u[12*V]=t255;
u[13*V]=t256;
u[14*V]=t258;
u[15*V]=t259;
u[16*V]=t263;
u[17*V]=t267;
u[18*V]=t209;
u[19*V]=t271;
u[20*V]=t273;
u[21*V]=t217;
u[22*V]=t274;
u[23*V]=t276;
u[24*V]=t278;
u[25*V]=t212;
u[26*V]=t279;
u[27*V]=t280;
u[28*V]=t207;
u[29*V]=t284;
u[30*V]=t288;
u[31*V]=t293;
u[32*V]=t295;
u[33*V]=t296;
u[34*V]=t210;
u[35*V]=t298;
u[36*V]=t302;
u[37*V]=t307;
u[38*V]=t312;
u[39*V]=t316;
}
    __syncthreads();
    for(int y=tid/V;y<L;y+=T/V){
        int h=i/n,w=i%n;
        auto u=shared+y*V+tx;
        float *x=Y+((int64_t(y/C)*B*m+h)*C*D+y%C*D)*n+w;

float t1=u[0*V*(L+1)];
float t2=u[1*V*(L+1)];
float t3=u[2*V*(L+1)];
float t4=u[3*V*(L+1)];
float t5=u[4*V*(L+1)];
float t6=u[5*V*(L+1)];
float t7=u[6*V*(L+1)];
float t8=u[7*V*(L+1)];
float t9=u[8*V*(L+1)];
float t10=u[9*V*(L+1)];
float t11=u[10*V*(L+1)];
float t12=u[11*V*(L+1)];
float t13=u[12*V*(L+1)];
float t14=u[13*V*(L+1)];
float t15=u[14*V*(L+1)];
float t16=u[15*V*(L+1)];
float t17=u[16*V*(L+1)];
float t18=u[17*V*(L+1)];
float t19=u[18*V*(L+1)];
float t20=u[19*V*(L+1)];
float t21=u[20*V*(L+1)];
float t22=u[21*V*(L+1)];
float t23=u[22*V*(L+1)];
float t24=u[23*V*(L+1)];
float t25=u[24*V*(L+1)];
float t26=u[25*V*(L+1)];
float t27=u[26*V*(L+1)];
float t28=u[27*V*(L+1)];
float t29=u[28*V*(L+1)];
float t30=u[29*V*(L+1)];
float t31=u[30*V*(L+1)];
float t32=u[31*V*(L+1)];
float t33=u[32*V*(L+1)];
float t34=u[33*V*(L+1)];
float t35=u[34*V*(L+1)];
float t36=u[35*V*(L+1)];
float t37=u[36*V*(L+1)];
float t38=u[37*V*(L+1)];
float t39=u[38*V*(L+1)];
float t40=u[39*V*(L+1)];
float t41=u[40*V*(L+1)];
float t42=u[41*V*(L+1)];
float t43=u[42*V*(L+1)];
float t44=u[43*V*(L+1)];
float t45=u[44*V*(L+1)];
float t46=u[45*V*(L+1)];
float t47=u[46*V*(L+1)];
float t48=u[47*V*(L+1)];
float t49=u[48*V*(L+1)];
float t50=u[49*V*(L+1)];
float t51=u[50*V*(L+1)];
float t52=t31+t19;
float t53=t52+-t9;
float t54=t43+t45;
float t55=-t54+-t15;
float t56=t48+t12;
float t57=t56+t20;
float t58=-t57+-t13;
float t59=-t30+-t22;
float t60=-t50+t59;
float t61=-t2+-t9;
float t62=t60+-t3;
float t63=t62+t61;
float t64=-t47+-t17;
float t65=t64+t59;
float t66=t36+t57;
float t67=t26+t13;
float t68=-t65+t66;
float t69=t68+t67;
float t70=t69+-t25;
float t71=t70+t7;
float t72=t39+-t17;
float t73=t72+t27;
float t74=t51+-t63;
float t75=t74+-t73;
float t76=t75+-t37;
float t77=t42+t1;
float t78=t77+t76;
float t79=-t24+t78;
float t80=-t8+-t37;
float t81=t80+-t32;
float t82=t33+-t81;
float t83=-t41+-t33;
float t84=t83+-t28;
float t85=t27+t79;
float t86=t85+-t84;
float t87=-t29+t7;
float t88=t87+-t34;
float t89=t21+t71;
float t90=t88+-t89;
float t91=t46+t54;
float t92=-t44+t12;
float t93=t40+t58;
float t94=t38+t89;
float t95=t35+t94;
float t96=t16+t92;
float t97=t14+t61;
float t98=-t6+t88;
float t99=-t20+t95;
float t100=t91+t93;
float t101=t100+t94;
float t102=t15+t91;
float t103=t93+t95;
float t104=t58+t71;
float t105=-t22+t96;
float t106=t55+t25;
float t107=t45+t96;
float t108=-t22+-t34;
float t109=t108+t92;
float t110=-t18+t55;
float t111=t110+t67;
float t112=t111+t90;
float t113=-t4+t12;
float t114=t1+t53;
float t115=-t23+t76;
float t116=t115+t82;
float t117=-t32+t97;
float t118=t10+t1;
float t119=t118+t52;
float t120=-t3+t97;
float t121=-t17+t60;
float t122=t73+t78;
float t123=t5+t84;
float t124=t11+t53;
float t125=t79+t82;
float t126=t49+t81;
float t127=t126+-t86;
float t128=t19+t28;
x[0LL*m*C*D*n+0LL*n]=t98;
x[0LL*m*C*D*n+1LL*n]=t90;
x[0LL*m*C*D*n+2LL*n]=t99;
x[0LL*m*C*D*n+3LL*n]=t71;
x[1LL*m*C*D*n+0LL*n]=t101;
x[1LL*m*C*D*n+1LL*n]=t102;
x[1LL*m*C*D*n+2LL*n]=t103;
x[1LL*m*C*D*n+3LL*n]=t104;
x[2LL*m*C*D*n+0LL*n]=t105;
x[2LL*m*C*D*n+1LL*n]=t106;
x[2LL*m*C*D*n+2LL*n]=t107;
x[2LL*m*C*D*n+3LL*n]=t65;
x[3LL*m*C*D*n+0LL*n]=t109;
x[3LL*m*C*D*n+1LL*n]=t112;
x[3LL*m*C*D*n+2LL*n]=t113;
x[3LL*m*C*D*n+3LL*n]=t66;
x[4LL*m*C*D*n+0LL*n]=t114;
x[4LL*m*C*D*n+1LL*n]=t116;
x[4LL*m*C*D*n+2LL*n]=t117;
x[4LL*m*C*D*n+3LL*n]=t119;
x[5LL*m*C*D*n+0LL*n]=t63;
x[5LL*m*C*D*n+1LL*n]=t75;
x[5LL*m*C*D*n+2LL*n]=t120;
x[5LL*m*C*D*n+3LL*n]=t121;
x[6LL*m*C*D*n+0LL*n]=t122;
x[6LL*m*C*D*n+1LL*n]=-t79;
x[6LL*m*C*D*n+2LL*n]=t86;
x[6LL*m*C*D*n+3LL*n]=t123;
x[7LL*m*C*D*n+0LL*n]=t124;
x[7LL*m*C*D*n+1LL*n]=t125;
x[7LL*m*C*D*n+2LL*n]=t127;
x[7LL*m*C*D*n+3LL*n]=t128;
}
}

int launch95_0(float*x,float*y,int m,int n,int opt,cudaStream_t st){
   constexpr int M=2091*4;
#define EXEC95(V,T) do {static int rc=cudaFuncSetAttribute(fuse95_0<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*M); if(rc)return rc; fuse95_0<V,T><<<m*n/V,T,V*M,st>>>(x,y,m,n);} while(0)
   if(opt==0)EXEC95(4,224);
   if(opt==1)EXEC95(4,128);
   if(opt==2)EXEC95(8,256);
   if(opt==3)EXEC95(8,384);
#undef EXEC95
   return cudaGetLastError();
}


template<int V,int T>
__global__ void fuse95_1(const float*__restrict__ X,float*__restrict__ Y,int m,int n){
    constexpr int A=8,B=10,C=2,D=4,R=51,S=115,L=A*C;
    extern __shared__ float shared[];
    int span=m*n,tid=threadIdx.x,tx=tid%V,i=blockIdx.x*V+tx;
    for(int y=tid/V;y<S;y+=T/V){
        const float *x=X+y*span+i;
        auto u=shared+(y*(L+1))*V+tx;

float t1=x[0LL*S*span];
float t2=x[1LL*S*span];
float t3=x[2LL*S*span];
float t4=x[3LL*S*span];
float t5=x[4LL*S*span];
float t6=x[5LL*S*span];
float t7=x[6LL*S*span];
float t8=x[7LL*S*span];
float t9=x[8LL*S*span];
float t10=x[9LL*S*span];
float t11=x[10LL*S*span];
float t12=x[11LL*S*span];
float t13=x[12LL*S*span];
float t14=x[13LL*S*span];
float t15=x[14LL*S*span];
float t16=x[15LL*S*span];
float t17=x[16LL*S*span];
float t18=x[17LL*S*span];
float t19=x[18LL*S*span];
float t20=x[19LL*S*span];
float t21=x[20LL*S*span];
float t22=x[21LL*S*span];
float t23=x[22LL*S*span];
float t24=x[23LL*S*span];
float t25=x[24LL*S*span];
float t26=x[25LL*S*span];
float t27=x[26LL*S*span];
float t28=x[27LL*S*span];
float t29=x[28LL*S*span];
float t30=x[29LL*S*span];
float t31=x[30LL*S*span];
float t32=x[31LL*S*span];
float t33=x[32LL*S*span];
float t34=x[33LL*S*span];
float t35=x[34LL*S*span];
float t36=x[35LL*S*span];
float t37=x[36LL*S*span];
float t38=x[37LL*S*span];
float t39=x[38LL*S*span];
float t40=x[39LL*S*span];
float t41=x[40LL*S*span];
float t42=x[41LL*S*span];
float t43=x[42LL*S*span];
float t44=x[43LL*S*span];
float t45=x[44LL*S*span];
float t46=x[45LL*S*span];
float t47=x[46LL*S*span];
float t48=x[47LL*S*span];
float t49=x[48LL*S*span];
float t50=x[49LL*S*span];
float t51=x[50LL*S*span];
float t52=t36+t26;
float t53=t29+-t18;
float t54=t53+t7;
float t55=t48+-t13;
float t56=t55+t52;
float t57=-t34+-t54;
float t58=t20+-t56;
float t59=t11+t23;
float t60=-t2+t3;
float t61=t51+t37;
float t62=t44+-t57;
float t63=t42+-t37;
float t64=t63+t23;
float t65=-t41+t49;
float t66=-t40+-t13;
float t67=-t39+t61;
float t68=t38+t58;
float t69=t46+-t26;
float t70=-t35+-t68;
float t71=t33+t8;
float t72=-t32+t8;
float t73=t31+-t59;
float t74=-t30+-t50;
float t75=t27+t65;
float t76=t24+t64;
float t77=t76+t67;
float t78=-t22+-t74;
float t79=t16+t18;
float t80=t79+t62;
float t81=-t9+-t60;
float t82=-t1+t64;
float t83=t82+t73;
float t84=-t6+t7;
float t85=t84+t58;
float t86=t21+t54;
float t87=t86+t66;
float t88=t87+t68;
float t89=-t15+t43;
float t90=t89+t25;
float t91=t90+t70;
float t92=-t66+t69;
float t93=t92+t70;
float t94=-t47+t25;
float t95=t94+t78;
float t96=t95+t80;
float t97=t45+-t43;
float t98=t97+t62;
float t99=t98+t69;
float t100=t99+t78;
float t101=-t12+t56;
float t102=t101+-t80;
float t103=t4+t52;
float t104=t103+t57;
float t105=-t10+t73;
float t106=t105+t81;
float t107=t72+t81;
float t108=t107+t83;
float t109=t17+t47;
float t110=t109+t3;
float t111=t110+t74;
float t112=t111+t77;
float t113=-t14+-t50;
float t114=t113+t60;
float t115=t114+t61;
float t116=t115+-t72;
float t117=t71+t75;
float t118=t117+t77;
float t119=-t5+t67;
float t120=t119+t75;
float t121=t28+t59;
float t122=t121+t65;
float t123=t122+t71;
float t124=t19+t49;
float t125=t124+-t83;
u[0*V]=t85;
u[1*V]=t88;
u[2*V]=t91;
u[3*V]=t93;
u[4*V]=t96;
u[5*V]=t100;
u[6*V]=t102;
u[7*V]=t104;
u[8*V]=t106;
u[9*V]=t108;
u[10*V]=t112;
u[11*V]=t116;
u[12*V]=t118;
u[13*V]=t120;
u[14*V]=t123;
u[15*V]=t125;
}
    __syncthreads();
    for(int y=tid/V;y<L;y+=T/V){
        int h=i/n,w=i%n;
        auto u=shared+y*V+tx;
        float *x=Y+((int64_t(y/C)*B*m+h)*C*D+y%C*D)*n+w;

float t1=u[0*V*(L+1)];
float t2=u[1*V*(L+1)];
float t3=u[2*V*(L+1)];
float t4=u[3*V*(L+1)];
float t5=u[4*V*(L+1)];
float t6=u[5*V*(L+1)];
float t7=u[6*V*(L+1)];
float t8=u[7*V*(L+1)];
float t9=u[8*V*(L+1)];
float t10=u[9*V*(L+1)];
float t11=u[10*V*(L+1)];
float t12=u[11*V*(L+1)];
float t13=u[12*V*(L+1)];
float t14=u[13*V*(L+1)];
float t15=u[14*V*(L+1)];
float t16=u[15*V*(L+1)];
float t17=u[16*V*(L+1)];
float t18=u[17*V*(L+1)];
float t19=u[18*V*(L+1)];
float t20=u[19*V*(L+1)];
float t21=u[20*V*(L+1)];
float t22=u[21*V*(L+1)];
float t23=u[22*V*(L+1)];
float t24=u[23*V*(L+1)];
float t25=u[24*V*(L+1)];
float t26=u[25*V*(L+1)];
float t27=u[26*V*(L+1)];
float t28=u[27*V*(L+1)];
float t29=u[28*V*(L+1)];
float t30=u[29*V*(L+1)];
float t31=u[30*V*(L+1)];
float t32=u[31*V*(L+1)];
float t33=u[32*V*(L+1)];
float t34=u[33*V*(L+1)];
float t35=u[34*V*(L+1)];
float t36=u[35*V*(L+1)];
float t37=u[36*V*(L+1)];
float t38=u[37*V*(L+1)];
float t39=u[38*V*(L+1)];
float t40=u[39*V*(L+1)];
float t41=u[40*V*(L+1)];
float t42=u[41*V*(L+1)];
float t43=u[42*V*(L+1)];
float t44=u[43*V*(L+1)];
float t45=u[44*V*(L+1)];
float t46=u[45*V*(L+1)];
float t47=u[46*V*(L+1)];
float t48=u[47*V*(L+1)];
float t49=u[48*V*(L+1)];
float t50=u[49*V*(L+1)];
float t51=u[50*V*(L+1)];
float t52=u[51*V*(L+1)];
float t53=u[52*V*(L+1)];
float t54=u[53*V*(L+1)];
float t55=u[54*V*(L+1)];
float t56=u[55*V*(L+1)];
float t57=u[56*V*(L+1)];
float t58=u[57*V*(L+1)];
float t59=u[58*V*(L+1)];
float t60=u[59*V*(L+1)];
float t61=u[60*V*(L+1)];
float t62=u[61*V*(L+1)];
float t63=u[62*V*(L+1)];
float t64=u[63*V*(L+1)];
float t65=u[64*V*(L+1)];
float t66=u[65*V*(L+1)];
float t67=u[66*V*(L+1)];
float t68=u[67*V*(L+1)];
float t69=u[68*V*(L+1)];
float t70=u[69*V*(L+1)];
float t71=u[70*V*(L+1)];
float t72=u[71*V*(L+1)];
float t73=u[72*V*(L+1)];
float t74=u[73*V*(L+1)];
float t75=u[74*V*(L+1)];
float t76=u[75*V*(L+1)];
float t77=u[76*V*(L+1)];
float t78=u[77*V*(L+1)];
float t79=u[78*V*(L+1)];
float t80=u[79*V*(L+1)];
float t81=u[80*V*(L+1)];
float t82=u[81*V*(L+1)];
float t83=u[82*V*(L+1)];
float t84=u[83*V*(L+1)];
float t85=u[84*V*(L+1)];
float t86=u[85*V*(L+1)];
float t87=u[86*V*(L+1)];
float t88=u[87*V*(L+1)];
float t89=u[88*V*(L+1)];
float t90=u[89*V*(L+1)];
float t91=u[90*V*(L+1)];
float t92=u[91*V*(L+1)];
float t93=u[92*V*(L+1)];
float t94=u[93*V*(L+1)];
float t95=u[94*V*(L+1)];
float t96=u[95*V*(L+1)];
float t97=u[96*V*(L+1)];
float t98=u[97*V*(L+1)];
float t99=u[98*V*(L+1)];
float t100=u[99*V*(L+1)];
float t101=u[100*V*(L+1)];
float t102=u[101*V*(L+1)];
float t103=u[102*V*(L+1)];
float t104=u[103*V*(L+1)];
float t105=u[104*V*(L+1)];
float t106=u[105*V*(L+1)];
float t107=u[106*V*(L+1)];
float t108=u[107*V*(L+1)];
float t109=u[108*V*(L+1)];
float t110=u[109*V*(L+1)];
float t111=u[110*V*(L+1)];
float t112=u[111*V*(L+1)];
float t113=u[112*V*(L+1)];
float t114=u[113*V*(L+1)];
float t115=u[114*V*(L+1)];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
x[0LL*m*C*D*n+0LL*n]=t218;
x[0LL*m*C*D*n+1LL*n]=t221;
x[0LL*m*C*D*n+2LL*n]=t223;
x[0LL*m*C*D*n+3LL*n]=t224;
x[1LL*m*C*D*n+0LL*n]=t229;
x[1LL*m*C*D*n+1LL*n]=-t215;
x[1LL*m*C*D*n+2LL*n]=t233;
x[1LL*m*C*D*n+3LL*n]=t239;
x[2LL*m*C*D*n+0LL*n]=t244;
x[2LL*m*C*D*n+1LL*n]=t250;
x[2LL*m*C*D*n+2LL*n]=t254;
x[2LL*m*C*D*n+3LL*n]=t203;
x[3LL*m*C*D*n+0LL*n]=t255;
x[3LL*m*C*D*n+1LL*n]=t256;
x[3LL*m*C*D*n+2LL*n]=t258;
x[3LL*m*C*D*n+3LL*n]=t259;
x[4LL*m*C*D*n+0LL*n]=t263;
x[4LL*m*C*D*n+1LL*n]=t267;
x[4LL*m*C*D*n+2LL*n]=t209;
x[4LL*m*C*D*n+3LL*n]=t271;
x[5LL*m*C*D*n+0LL*n]=t273;
x[5LL*m*C*D*n+1LL*n]=t217;
x[5LL*m*C*D*n+2LL*n]=t274;
x[5LL*m*C*D*n+3LL*n]=t276;
x[6LL*m*C*D*n+0LL*n]=t278;
x[6LL*m*C*D*n+1LL*n]=t212;
x[6LL*m*C*D*n+2LL*n]=t279;
x[6LL*m*C*D*n+3LL*n]=t280;
x[7LL*m*C*D*n+0LL*n]=t207;
x[7LL*m*C*D*n+1LL*n]=t284;
x[7LL*m*C*D*n+2LL*n]=t288;
x[7LL*m*C*D*n+3LL*n]=t293;
x[8LL*m*C*D*n+0LL*n]=t295;
x[8LL*m*C*D*n+1LL*n]=t296;
x[8LL*m*C*D*n+2LL*n]=t210;
x[8LL*m*C*D*n+3LL*n]=t298;
x[9LL*m*C*D*n+0LL*n]=t302;
x[9LL*m*C*D*n+1LL*n]=t307;
x[9LL*m*C*D*n+2LL*n]=t312;
x[9LL*m*C*D*n+3LL*n]=t316;
}
}

int launch95_1(float*x,float*y,int m,int n,int opt,cudaStream_t st){
   constexpr int M=1955*4;
#define EXEC95(V,T) do {static int rc=cudaFuncSetAttribute(fuse95_1<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*M); if(rc)return rc; fuse95_1<V,T><<<m*n/V,T,V*M,st>>>(x,y,m,n);} while(0)
   if(opt==0)EXEC95(4,224);
   if(opt==1)EXEC95(4,128);
   if(opt==2)EXEC95(8,256);
   if(opt==3)EXEC95(8,384);
#undef EXEC95
   return cudaGetLastError();
}


template<int V,int T>
__global__ void fuse95_2(const float*__restrict__ X,float*__restrict__ Y,int m,int n){
    constexpr int A=10,B=6,C=4,D=5,R=115,S=47,L=A*C;
    extern __shared__ float shared[];
    int span=m*n,tid=threadIdx.x,tx=tid%V,i=blockIdx.x*V+tx;
    for(int y=tid/V;y<S;y+=T/V){
        const float *x=X+y*span+i;
        auto u=shared+(y*(L+1))*V+tx;

float t1=x[0LL*S*span];
float t2=x[1LL*S*span];
float t3=x[2LL*S*span];
float t4=x[3LL*S*span];
float t5=x[4LL*S*span];
float t6=x[5LL*S*span];
float t7=x[6LL*S*span];
float t8=x[7LL*S*span];
float t9=x[8LL*S*span];
float t10=x[9LL*S*span];
float t11=x[10LL*S*span];
float t12=x[11LL*S*span];
float t13=x[12LL*S*span];
float t14=x[13LL*S*span];
float t15=x[14LL*S*span];
float t16=x[15LL*S*span];
float t17=x[16LL*S*span];
float t18=x[17LL*S*span];
float t19=x[18LL*S*span];
float t20=x[19LL*S*span];
float t21=x[20LL*S*span];
float t22=x[21LL*S*span];
float t23=x[22LL*S*span];
float t24=x[23LL*S*span];
float t25=x[24LL*S*span];
float t26=x[25LL*S*span];
float t27=x[26LL*S*span];
float t28=x[27LL*S*span];
float t29=x[28LL*S*span];
float t30=x[29LL*S*span];
float t31=x[30LL*S*span];
float t32=x[31LL*S*span];
float t33=x[32LL*S*span];
float t34=x[33LL*S*span];
float t35=x[34LL*S*span];
float t36=x[35LL*S*span];
float t37=x[36LL*S*span];
float t38=x[37LL*S*span];
float t39=x[38LL*S*span];
float t40=x[39LL*S*span];
float t41=x[40LL*S*span];
float t42=x[41LL*S*span];
float t43=x[42LL*S*span];
float t44=x[43LL*S*span];
float t45=x[44LL*S*span];
float t46=x[45LL*S*span];
float t47=x[46LL*S*span];
float t48=x[47LL*S*span];
float t49=x[48LL*S*span];
float t50=x[49LL*S*span];
float t51=x[50LL*S*span];
float t52=x[51LL*S*span];
float t53=x[52LL*S*span];
float t54=x[53LL*S*span];
float t55=x[54LL*S*span];
float t56=x[55LL*S*span];
float t57=x[56LL*S*span];
float t58=x[57LL*S*span];
float t59=x[58LL*S*span];
float t60=x[59LL*S*span];
float t61=x[60LL*S*span];
float t62=x[61LL*S*span];
float t63=x[62LL*S*span];
float t64=x[63LL*S*span];
float t65=x[64LL*S*span];
float t66=x[65LL*S*span];
float t67=x[66LL*S*span];
float t68=x[67LL*S*span];
float t69=x[68LL*S*span];
float t70=x[69LL*S*span];
float t71=x[70LL*S*span];
float t72=x[71LL*S*span];
float t73=x[72LL*S*span];
float t74=x[73LL*S*span];
float t75=x[74LL*S*span];
float t76=x[75LL*S*span];
float t77=x[76LL*S*span];
float t78=x[77LL*S*span];
float t79=x[78LL*S*span];
float t80=x[79LL*S*span];
float t81=x[80LL*S*span];
float t82=x[81LL*S*span];
float t83=x[82LL*S*span];
float t84=x[83LL*S*span];
float t85=x[84LL*S*span];
float t86=x[85LL*S*span];
float t87=x[86LL*S*span];
float t88=x[87LL*S*span];
float t89=x[88LL*S*span];
float t90=x[89LL*S*span];
float t91=x[90LL*S*span];
float t92=x[91LL*S*span];
float t93=x[92LL*S*span];
float t94=x[93LL*S*span];
float t95=x[94LL*S*span];
float t96=x[95LL*S*span];
float t97=x[96LL*S*span];
float t98=x[97LL*S*span];
float t99=x[98LL*S*span];
float t100=x[99LL*S*span];
float t101=x[100LL*S*span];
float t102=x[101LL*S*span];
float t103=x[102LL*S*span];
float t104=x[103LL*S*span];
float t105=x[104LL*S*span];
float t106=x[105LL*S*span];
float t107=x[106LL*S*span];
float t108=x[107LL*S*span];
float t109=x[108LL*S*span];
float t110=x[109LL*S*span];
float t111=x[110LL*S*span];
float t112=x[111LL*S*span];
float t113=x[112LL*S*span];
float t114=x[113LL*S*span];
float t115=x[114LL*S*span];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
u[0*V]=t218;
u[1*V]=t221;
u[2*V]=t223;
u[3*V]=t224;
u[4*V]=t229;
u[5*V]=-t215;
u[6*V]=t233;
u[7*V]=t239;
u[8*V]=t244;
u[9*V]=t250;
u[10*V]=t254;
u[11*V]=t203;
u[12*V]=t255;
u[13*V]=t256;
u[14*V]=t258;
u[15*V]=t259;
u[16*V]=t263;
u[17*V]=t267;
u[18*V]=t209;
u[19*V]=t271;
u[20*V]=t273;
u[21*V]=t217;
u[22*V]=t274;
u[23*V]=t276;
u[24*V]=t278;
u[25*V]=t212;
u[26*V]=t279;
u[27*V]=t280;
u[28*V]=t207;
u[29*V]=t284;
u[30*V]=t288;
u[31*V]=t293;
u[32*V]=t295;
u[33*V]=t296;
u[34*V]=t210;
u[35*V]=t298;
u[36*V]=t302;
u[37*V]=t307;
u[38*V]=t312;
u[39*V]=t316;
}
    __syncthreads();
    for(int y=tid/V;y<L;y+=T/V){
        int h=i/n,w=i%n;
        auto u=shared+y*V+tx;
        float *x=Y+((int64_t(y/C)*B*m+h)*C*D+y%C*D)*n+w;

float t1=u[0*V*(L+1)];
float t2=u[1*V*(L+1)];
float t3=u[2*V*(L+1)];
float t4=u[3*V*(L+1)];
float t5=u[4*V*(L+1)];
float t6=u[5*V*(L+1)];
float t7=u[6*V*(L+1)];
float t8=u[7*V*(L+1)];
float t9=u[8*V*(L+1)];
float t10=u[9*V*(L+1)];
float t11=u[10*V*(L+1)];
float t12=u[11*V*(L+1)];
float t13=u[12*V*(L+1)];
float t14=u[13*V*(L+1)];
float t15=u[14*V*(L+1)];
float t16=u[15*V*(L+1)];
float t17=u[16*V*(L+1)];
float t18=u[17*V*(L+1)];
float t19=u[18*V*(L+1)];
float t20=u[19*V*(L+1)];
float t21=u[20*V*(L+1)];
float t22=u[21*V*(L+1)];
float t23=u[22*V*(L+1)];
float t24=u[23*V*(L+1)];
float t25=u[24*V*(L+1)];
float t26=u[25*V*(L+1)];
float t27=u[26*V*(L+1)];
float t28=u[27*V*(L+1)];
float t29=u[28*V*(L+1)];
float t30=u[29*V*(L+1)];
float t31=u[30*V*(L+1)];
float t32=u[31*V*(L+1)];
float t33=u[32*V*(L+1)];
float t34=u[33*V*(L+1)];
float t35=u[34*V*(L+1)];
float t36=u[35*V*(L+1)];
float t37=u[36*V*(L+1)];
float t38=u[37*V*(L+1)];
float t39=u[38*V*(L+1)];
float t40=u[39*V*(L+1)];
float t41=u[40*V*(L+1)];
float t42=u[41*V*(L+1)];
float t43=u[42*V*(L+1)];
float t44=u[43*V*(L+1)];
float t45=u[44*V*(L+1)];
float t46=u[45*V*(L+1)];
float t47=u[46*V*(L+1)];
float t48=t16+t28;
float t49=t2+t48;
float t50=t7+t41;
float t51=t1+t46;
float t52=t51+t49;
float t53=t30+t50;
float t54=t53+t52;
float t55=t43+t54;
float t56=t10+t9;
float t57=t56+t3;
float t58=t13+t33;
float t59=t55+t57;
float t60=t47+t5;
float t61=t4+t58;
float t62=t21+-t59;
float t63=t62+t60;
float t64=t27+t38;
float t65=t44+t10;
float t66=t11+t52;
float t67=t38+t49;
float t68=-t5+t50;
float t69=t68+t67;
float t70=t45+-t15;
float t71=t32+t65;
float t72=t30+t69;
float t73=t12+t34;
float t74=t35+-t48;
float t75=t29+-t46;
float t76=t75+t8;
float t77=t40+t73;
float t78=t42+t70;
float t79=t46+-t55;
float t80=-t23+t63;
float t81=t80+-t64;
float t82=t25+t81;
float t83=t19+-t43;
float t84=t83+-t3;
float t85=t22+t15;
float t86=t85+-t8;
float t87=t86+-t57;
float t88=t26+-t60;
float t89=t39+t24;
float t90=t89+t6;
float t91=t90+t76;
float t92=t17+t64;
float t93=t31+t82;
float t94=t23+t92;
float t95=t94+t93;
float t96=t78+-t92;
float t97=t20+-t78;
float t98=t41+t14;
float t99=t98+-t58;
float t100=t99+t66;
float t101=t9+t77;
float t102=t36+t14;
float t103=t102+-t6;
float t104=t103+t84;
float t105=t24+-t77;
float t106=-t28+t71;
float t107=t106+t72;
float t108=-t84+-t77;
float t109=t22+t61;
float t110=t109+t91;
float t111=-t61+-t76;
float t112=t20+t69;
float t113=t112+-t70;
float t114=t14+-t61;
float t115=-t21+t88;
float t116=t18+t82;
float t117=t116+-t87;
float t118=t24+-t73;
float t119=t118+t74;
float t120=t119+-t79;
float t121=t37+t71;
float t122=-t37+-t65;
float t123=t122+-t88;
float t124=t34+t63;
float t125=-t34+-t33;
float t126=t125+-t81;
float t127=t2+-t74;
x[0LL*m*C*D*n+0LL*n]=t59;
x[0LL*m*C*D*n+1LL*n]=t87;
x[0LL*m*C*D*n+2LL*n]=t79;
x[0LL*m*C*D*n+3LL*n]=t72;
x[0LL*m*C*D*n+4LL*n]=-t54;
x[1LL*m*C*D*n+0LL*n]=t95;
x[1LL*m*C*D*n+1LL*n]=-t93;
x[1LL*m*C*D*n+2LL*n]=t96;
x[1LL*m*C*D*n+3LL*n]=t97;
x[1LL*m*C*D*n+4LL*n]=t100;
x[2LL*m*C*D*n+0LL*n]=t101;
x[2LL*m*C*D*n+1LL*n]=t104;
x[2LL*m*C*D*n+2LL*n]=t105;
x[2LL*m*C*D*n+3LL*n]=t107;
x[2LL*m*C*D*n+4LL*n]=t108;
x[3LL*m*C*D*n+0LL*n]=t110;
x[3LL*m*C*D*n+1LL*n]=-t91;
x[3LL*m*C*D*n+2LL*n]=t111;
x[3LL*m*C*D*n+3LL*n]=t113;
x[3LL*m*C*D*n+4LL*n]=t114;
x[4LL*m*C*D*n+0LL*n]=t115;
x[4LL*m*C*D*n+1LL*n]=t117;
x[4LL*m*C*D*n+2LL*n]=t120;
x[4LL*m*C*D*n+3LL*n]=t121;
x[4LL*m*C*D*n+4LL*n]=t123;
x[5LL*m*C*D*n+0LL*n]=t124;
x[5LL*m*C*D*n+1LL*n]=t126;
x[5LL*m*C*D*n+2LL*n]=t127;
x[5LL*m*C*D*n+3LL*n]=-t67;
x[5LL*m*C*D*n+4LL*n]=t66;
}
}

int launch95_2(float*x,float*y,int m,int n,int opt,cudaStream_t st){
   constexpr int M=1927*4;
#define EXEC95(V,T) do {static int rc=cudaFuncSetAttribute(fuse95_2<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*M); if(rc)return rc; fuse95_2<V,T><<<m*n/V,T,V*M,st>>>(x,y,m,n);} while(0)
   if(opt==0)EXEC95(4,224);
   if(opt==1)EXEC95(4,128);
   if(opt==2)EXEC95(8,256);
   if(opt==3)EXEC95(8,384);
#undef EXEC95
   return cudaGetLastError();
}


template<int V,int T>
__global__ void fuse95_3(const float*__restrict__ X,float*__restrict__ Y,int m,int n){
    constexpr int A=6,B=10,C=2,D=4,R=47,S=115,L=A*C;
    extern __shared__ float shared[];
    int span=m*n,tid=threadIdx.x,tx=tid%V,i=blockIdx.x*V+tx;
    for(int y=tid/V;y<S;y+=T/V){
        const float *x=X+y*span+i;
        auto u=shared+(y*(L+1))*V+tx;

float t1=x[0LL*S*span];
float t2=x[1LL*S*span];
float t3=x[2LL*S*span];
float t4=x[3LL*S*span];
float t5=x[4LL*S*span];
float t6=x[5LL*S*span];
float t7=x[6LL*S*span];
float t8=x[7LL*S*span];
float t9=x[8LL*S*span];
float t10=x[9LL*S*span];
float t11=x[10LL*S*span];
float t12=x[11LL*S*span];
float t13=x[12LL*S*span];
float t14=x[13LL*S*span];
float t15=x[14LL*S*span];
float t16=x[15LL*S*span];
float t17=x[16LL*S*span];
float t18=x[17LL*S*span];
float t19=x[18LL*S*span];
float t20=x[19LL*S*span];
float t21=x[20LL*S*span];
float t22=x[21LL*S*span];
float t23=x[22LL*S*span];
float t24=x[23LL*S*span];
float t25=x[24LL*S*span];
float t26=x[25LL*S*span];
float t27=x[26LL*S*span];
float t28=x[27LL*S*span];
float t29=x[28LL*S*span];
float t30=x[29LL*S*span];
float t31=x[30LL*S*span];
float t32=x[31LL*S*span];
float t33=x[32LL*S*span];
float t34=x[33LL*S*span];
float t35=x[34LL*S*span];
float t36=x[35LL*S*span];
float t37=x[36LL*S*span];
float t38=x[37LL*S*span];
float t39=x[38LL*S*span];
float t40=x[39LL*S*span];
float t41=x[40LL*S*span];
float t42=x[41LL*S*span];
float t43=x[42LL*S*span];
float t44=x[43LL*S*span];
float t45=x[44LL*S*span];
float t46=x[45LL*S*span];
float t47=x[46LL*S*span];
float t48=-t7+t41;
float t49=t26+t18;
float t50=-t17+t31;
float t51=t25+-t31;
float t52=t51+-t18;
float t53=-t28+t16;
float t54=t53+t2;
float t55=-t34+-t40;
float t56=t55+t12;
float t57=t56+-t52;
float t58=t27+t50;
float t59=t30+t48;
float t60=t45+-t42;
float t61=t60+t59;
float t62=t29+t59;
float t63=-t47+-t49;
float t64=t63+t57;
float t65=t5+t41;
float t66=t65+t64;
float t67=t1+-t66;
float t68=t15+t61;
float t69=t8+t68;
float t70=-t44+t37;
float t71=t70+t54;
float t72=t10+t71;
float t73=t3+t72;
float t74=t33+-t13;
float t75=t74+-t4;
float t76=t75+t52;
float t77=t76+t58;
float t78=-t11+t48;
float t79=t78+t57;
float t80=t79+t67;
float t81=t22+-t69;
float t82=t19+-t54;
float t83=t82+t73;
float t84=-t43+-t66;
float t85=t84+t68;
float t86=t85+t83;
float t87=t46+-t62;
float t88=t87+t69;
float t89=t88+t72;
float t90=t89+t80;
float t91=t20+-t50;
float t92=t91+t61;
float t93=t23+-t42;
float t94=t93+-t77;
float t95=-t40+t36;
float t96=t95+t9;
float t97=t96+-t83;
float t98=-t24+t39;
float t99=t98+-t12;
float t100=t99+t9;
float t101=t100+t6;
float t102=t101+-t73;
float t103=t14+-t36;
float t104=t103+t13;
float t105=t104+t6;
float t106=t105+t81;
float t107=-t39+-t4;
float t108=t107+t62;
float t109=t108+t81;
float t110=-t21+t37;
float t111=t110+-t64;
float t112=t32+t49;
float t113=t112+t71;
float t114=-t35+-t38;
float t115=t114+-t16;
float t116=t115+t58;
float t117=t116+t67;
float t118=-t38+t2;
float t119=t118+t77;
float t120=t119+t80;
u[0*V]=t86;
u[1*V]=t90;
u[2*V]=t92;
u[3*V]=t94;
u[4*V]=t97;
u[5*V]=t102;
u[6*V]=t106;
u[7*V]=t109;
u[8*V]=t111;
u[9*V]=t113;
u[10*V]=t117;
u[11*V]=t120;
}
    __syncthreads();
    for(int y=tid/V;y<L;y+=T/V){
        int h=i/n,w=i%n;
        auto u=shared+y*V+tx;
        float *x=Y+((int64_t(y/C)*B*m+h)*C*D+y%C*D)*n+w;

float t1=u[0*V*(L+1)];
float t2=u[1*V*(L+1)];
float t3=u[2*V*(L+1)];
float t4=u[3*V*(L+1)];
float t5=u[4*V*(L+1)];
float t6=u[5*V*(L+1)];
float t7=u[6*V*(L+1)];
float t8=u[7*V*(L+1)];
float t9=u[8*V*(L+1)];
float t10=u[9*V*(L+1)];
float t11=u[10*V*(L+1)];
float t12=u[11*V*(L+1)];
float t13=u[12*V*(L+1)];
float t14=u[13*V*(L+1)];
float t15=u[14*V*(L+1)];
float t16=u[15*V*(L+1)];
float t17=u[16*V*(L+1)];
float t18=u[17*V*(L+1)];
float t19=u[18*V*(L+1)];
float t20=u[19*V*(L+1)];
float t21=u[20*V*(L+1)];
float t22=u[21*V*(L+1)];
float t23=u[22*V*(L+1)];
float t24=u[23*V*(L+1)];
float t25=u[24*V*(L+1)];
float t26=u[25*V*(L+1)];
float t27=u[26*V*(L+1)];
float t28=u[27*V*(L+1)];
float t29=u[28*V*(L+1)];
float t30=u[29*V*(L+1)];
float t31=u[30*V*(L+1)];
float t32=u[31*V*(L+1)];
float t33=u[32*V*(L+1)];
float t34=u[33*V*(L+1)];
float t35=u[34*V*(L+1)];
float t36=u[35*V*(L+1)];
float t37=u[36*V*(L+1)];
float t38=u[37*V*(L+1)];
float t39=u[38*V*(L+1)];
float t40=u[39*V*(L+1)];
float t41=u[40*V*(L+1)];
float t42=u[41*V*(L+1)];
float t43=u[42*V*(L+1)];
float t44=u[43*V*(L+1)];
float t45=u[44*V*(L+1)];
float t46=u[45*V*(L+1)];
float t47=u[46*V*(L+1)];
float t48=u[47*V*(L+1)];
float t49=u[48*V*(L+1)];
float t50=u[49*V*(L+1)];
float t51=u[50*V*(L+1)];
float t52=u[51*V*(L+1)];
float t53=u[52*V*(L+1)];
float t54=u[53*V*(L+1)];
float t55=u[54*V*(L+1)];
float t56=u[55*V*(L+1)];
float t57=u[56*V*(L+1)];
float t58=u[57*V*(L+1)];
float t59=u[58*V*(L+1)];
float t60=u[59*V*(L+1)];
float t61=u[60*V*(L+1)];
float t62=u[61*V*(L+1)];
float t63=u[62*V*(L+1)];
float t64=u[63*V*(L+1)];
float t65=u[64*V*(L+1)];
float t66=u[65*V*(L+1)];
float t67=u[66*V*(L+1)];
float t68=u[67*V*(L+1)];
float t69=u[68*V*(L+1)];
float t70=u[69*V*(L+1)];
float t71=u[70*V*(L+1)];
float t72=u[71*V*(L+1)];
float t73=u[72*V*(L+1)];
float t74=u[73*V*(L+1)];
float t75=u[74*V*(L+1)];
float t76=u[75*V*(L+1)];
float t77=u[76*V*(L+1)];
float t78=u[77*V*(L+1)];
float t79=u[78*V*(L+1)];
float t80=u[79*V*(L+1)];
float t81=u[80*V*(L+1)];
float t82=u[81*V*(L+1)];
float t83=u[82*V*(L+1)];
float t84=u[83*V*(L+1)];
float t85=u[84*V*(L+1)];
float t86=u[85*V*(L+1)];
float t87=u[86*V*(L+1)];
float t88=u[87*V*(L+1)];
float t89=u[88*V*(L+1)];
float t90=u[89*V*(L+1)];
float t91=u[90*V*(L+1)];
float t92=u[91*V*(L+1)];
float t93=u[92*V*(L+1)];
float t94=u[93*V*(L+1)];
float t95=u[94*V*(L+1)];
float t96=u[95*V*(L+1)];
float t97=u[96*V*(L+1)];
float t98=u[97*V*(L+1)];
float t99=u[98*V*(L+1)];
float t100=u[99*V*(L+1)];
float t101=u[100*V*(L+1)];
float t102=u[101*V*(L+1)];
float t103=u[102*V*(L+1)];
float t104=u[103*V*(L+1)];
float t105=u[104*V*(L+1)];
float t106=u[105*V*(L+1)];
float t107=u[106*V*(L+1)];
float t108=u[107*V*(L+1)];
float t109=u[108*V*(L+1)];
float t110=u[109*V*(L+1)];
float t111=u[110*V*(L+1)];
float t112=u[111*V*(L+1)];
float t113=u[112*V*(L+1)];
float t114=u[113*V*(L+1)];
float t115=u[114*V*(L+1)];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
x[0LL*m*C*D*n+0LL*n]=t218;
x[0LL*m*C*D*n+1LL*n]=t221;
x[0LL*m*C*D*n+2LL*n]=t223;
x[0LL*m*C*D*n+3LL*n]=t224;
x[1LL*m*C*D*n+0LL*n]=t229;
x[1LL*m*C*D*n+1LL*n]=-t215;
x[1LL*m*C*D*n+2LL*n]=t233;
x[1LL*m*C*D*n+3LL*n]=t239;
x[2LL*m*C*D*n+0LL*n]=t244;
x[2LL*m*C*D*n+1LL*n]=t250;
x[2LL*m*C*D*n+2LL*n]=t254;
x[2LL*m*C*D*n+3LL*n]=t203;
x[3LL*m*C*D*n+0LL*n]=t255;
x[3LL*m*C*D*n+1LL*n]=t256;
x[3LL*m*C*D*n+2LL*n]=t258;
x[3LL*m*C*D*n+3LL*n]=t259;
x[4LL*m*C*D*n+0LL*n]=t263;
x[4LL*m*C*D*n+1LL*n]=t267;
x[4LL*m*C*D*n+2LL*n]=t209;
x[4LL*m*C*D*n+3LL*n]=t271;
x[5LL*m*C*D*n+0LL*n]=t273;
x[5LL*m*C*D*n+1LL*n]=t217;
x[5LL*m*C*D*n+2LL*n]=t274;
x[5LL*m*C*D*n+3LL*n]=t276;
x[6LL*m*C*D*n+0LL*n]=t278;
x[6LL*m*C*D*n+1LL*n]=t212;
x[6LL*m*C*D*n+2LL*n]=t279;
x[6LL*m*C*D*n+3LL*n]=t280;
x[7LL*m*C*D*n+0LL*n]=t207;
x[7LL*m*C*D*n+1LL*n]=t284;
x[7LL*m*C*D*n+2LL*n]=t288;
x[7LL*m*C*D*n+3LL*n]=t293;
x[8LL*m*C*D*n+0LL*n]=t295;
x[8LL*m*C*D*n+1LL*n]=t296;
x[8LL*m*C*D*n+2LL*n]=t210;
x[8LL*m*C*D*n+3LL*n]=t298;
x[9LL*m*C*D*n+0LL*n]=t302;
x[9LL*m*C*D*n+1LL*n]=t307;
x[9LL*m*C*D*n+2LL*n]=t312;
x[9LL*m*C*D*n+3LL*n]=t316;
}
}

int launch95_3(float*x,float*y,int m,int n,int opt,cudaStream_t st){
   constexpr int M=1495*4;
#define EXEC95(V,T) do {static int rc=cudaFuncSetAttribute(fuse95_3<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*M); if(rc)return rc; fuse95_3<V,T><<<m*n/V,T,V*M,st>>>(x,y,m,n);} while(0)
   if(opt==0)EXEC95(4,224);
   if(opt==1)EXEC95(4,128);
   if(opt==2)EXEC95(8,256);
   if(opt==3)EXEC95(8,384);
#undef EXEC95
   return cudaGetLastError();
}


template<int V,int T>
__global__ void fuse95_4(const float*__restrict__ X,float*__restrict__ Y,int m,int n){
    constexpr int A=10,B=4,C=4,D=4,R=115,S=26,L=A*C;
    extern __shared__ float shared[];
    int span=m*n,tid=threadIdx.x,tx=tid%V,i=blockIdx.x*V+tx;
    for(int y=tid/V;y<S;y+=T/V){
        const float *x=X+y*span+i;
        auto u=shared+(y*(L+1))*V+tx;

float t1=x[0LL*S*span];
float t2=x[1LL*S*span];
float t3=x[2LL*S*span];
float t4=x[3LL*S*span];
float t5=x[4LL*S*span];
float t6=x[5LL*S*span];
float t7=x[6LL*S*span];
float t8=x[7LL*S*span];
float t9=x[8LL*S*span];
float t10=x[9LL*S*span];
float t11=x[10LL*S*span];
float t12=x[11LL*S*span];
float t13=x[12LL*S*span];
float t14=x[13LL*S*span];
float t15=x[14LL*S*span];
float t16=x[15LL*S*span];
float t17=x[16LL*S*span];
float t18=x[17LL*S*span];
float t19=x[18LL*S*span];
float t20=x[19LL*S*span];
float t21=x[20LL*S*span];
float t22=x[21LL*S*span];
float t23=x[22LL*S*span];
float t24=x[23LL*S*span];
float t25=x[24LL*S*span];
float t26=x[25LL*S*span];
float t27=x[26LL*S*span];
float t28=x[27LL*S*span];
float t29=x[28LL*S*span];
float t30=x[29LL*S*span];
float t31=x[30LL*S*span];
float t32=x[31LL*S*span];
float t33=x[32LL*S*span];
float t34=x[33LL*S*span];
float t35=x[34LL*S*span];
float t36=x[35LL*S*span];
float t37=x[36LL*S*span];
float t38=x[37LL*S*span];
float t39=x[38LL*S*span];
float t40=x[39LL*S*span];
float t41=x[40LL*S*span];
float t42=x[41LL*S*span];
float t43=x[42LL*S*span];
float t44=x[43LL*S*span];
float t45=x[44LL*S*span];
float t46=x[45LL*S*span];
float t47=x[46LL*S*span];
float t48=x[47LL*S*span];
float t49=x[48LL*S*span];
float t50=x[49LL*S*span];
float t51=x[50LL*S*span];
float t52=x[51LL*S*span];
float t53=x[52LL*S*span];
float t54=x[53LL*S*span];
float t55=x[54LL*S*span];
float t56=x[55LL*S*span];
float t57=x[56LL*S*span];
float t58=x[57LL*S*span];
float t59=x[58LL*S*span];
float t60=x[59LL*S*span];
float t61=x[60LL*S*span];
float t62=x[61LL*S*span];
float t63=x[62LL*S*span];
float t64=x[63LL*S*span];
float t65=x[64LL*S*span];
float t66=x[65LL*S*span];
float t67=x[66LL*S*span];
float t68=x[67LL*S*span];
float t69=x[68LL*S*span];
float t70=x[69LL*S*span];
float t71=x[70LL*S*span];
float t72=x[71LL*S*span];
float t73=x[72LL*S*span];
float t74=x[73LL*S*span];
float t75=x[74LL*S*span];
float t76=x[75LL*S*span];
float t77=x[76LL*S*span];
float t78=x[77LL*S*span];
float t79=x[78LL*S*span];
float t80=x[79LL*S*span];
float t81=x[80LL*S*span];
float t82=x[81LL*S*span];
float t83=x[82LL*S*span];
float t84=x[83LL*S*span];
float t85=x[84LL*S*span];
float t86=x[85LL*S*span];
float t87=x[86LL*S*span];
float t88=x[87LL*S*span];
float t89=x[88LL*S*span];
float t90=x[89LL*S*span];
float t91=x[90LL*S*span];
float t92=x[91LL*S*span];
float t93=x[92LL*S*span];
float t94=x[93LL*S*span];
float t95=x[94LL*S*span];
float t96=x[95LL*S*span];
float t97=x[96LL*S*span];
float t98=x[97LL*S*span];
float t99=x[98LL*S*span];
float t100=x[99LL*S*span];
float t101=x[100LL*S*span];
float t102=x[101LL*S*span];
float t103=x[102LL*S*span];
float t104=x[103LL*S*span];
float t105=x[104LL*S*span];
float t106=x[105LL*S*span];
float t107=x[106LL*S*span];
float t108=x[107LL*S*span];
float t109=x[108LL*S*span];
float t110=x[109LL*S*span];
float t111=x[110LL*S*span];
float t112=x[111LL*S*span];
float t113=x[112LL*S*span];
float t114=x[113LL*S*span];
float t115=x[114LL*S*span];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
u[0*V]=t218;
u[1*V]=t221;
u[2*V]=t223;
u[3*V]=t224;
u[4*V]=t229;
u[5*V]=-t215;
u[6*V]=t233;
u[7*V]=t239;
u[8*V]=t244;
u[9*V]=t250;
u[10*V]=t254;
u[11*V]=t203;
u[12*V]=t255;
u[13*V]=t256;
u[14*V]=t258;
u[15*V]=t259;
u[16*V]=t263;
u[17*V]=t267;
u[18*V]=t209;
u[19*V]=t271;
u[20*V]=t273;
u[21*V]=t217;
u[22*V]=t274;
u[23*V]=t276;
u[24*V]=t278;
u[25*V]=t212;
u[26*V]=t279;
u[27*V]=t280;
u[28*V]=t207;
u[29*V]=t284;
u[30*V]=t288;
u[31*V]=t293;
u[32*V]=t295;
u[33*V]=t296;
u[34*V]=t210;
u[35*V]=t298;
u[36*V]=t302;
u[37*V]=t307;
u[38*V]=t312;
u[39*V]=t316;
}
    __syncthreads();
    for(int y=tid/V;y<L;y+=T/V){
        int h=i/n,w=i%n;
        auto u=shared+y*V+tx;
        float *x=Y+((int64_t(y/C)*B*m+h)*C*D+y%C*D)*n+w;

float t1=u[0*V*(L+1)];
float t2=u[1*V*(L+1)];
float t3=u[2*V*(L+1)];
float t4=u[3*V*(L+1)];
float t5=u[4*V*(L+1)];
float t6=u[5*V*(L+1)];
float t7=u[6*V*(L+1)];
float t8=u[7*V*(L+1)];
float t9=u[8*V*(L+1)];
float t10=u[9*V*(L+1)];
float t11=u[10*V*(L+1)];
float t12=u[11*V*(L+1)];
float t13=u[12*V*(L+1)];
float t14=u[13*V*(L+1)];
float t15=u[14*V*(L+1)];
float t16=u[15*V*(L+1)];
float t17=u[16*V*(L+1)];
float t18=u[17*V*(L+1)];
float t19=u[18*V*(L+1)];
float t20=u[19*V*(L+1)];
float t21=u[20*V*(L+1)];
float t22=u[21*V*(L+1)];
float t23=u[22*V*(L+1)];
float t24=u[23*V*(L+1)];
float t25=u[24*V*(L+1)];
float t26=u[25*V*(L+1)];
float t27=t4+t13;
float t28=t15+t13;
float t29=t23+-t24;
float t30=t29+t1;
float t31=-t28+-t30;
float t32=t3+t18;
float t33=t32+t28;
float t34=t5+t33;
float t35=t8+-t12;
float t36=t35+-t5;
float t37=t16+t36;
float t38=t20+-t21;
float t39=t11+t38;
float t40=t10+-t11;
float t41=t26+t40;
float t42=t14+-t16;
float t43=t7+t31;
float t44=t43+-t42;
float t45=t21+t12;
float t46=t25+t39;
float t47=t9+-t33;
float t48=t47+t37;
float t49=t19+-t36;
float t50=t6+t1;
float t51=t50+t27;
float t52=t51+t42;
float t53=-t27+t37;
float t54=t17+t24;
float t55=t54+-t38;
float t56=-t24+t39;
float t57=t2+t30;
float t58=t57+t34;
float t59=-t18+t41;
float t60=t22+-t40;
float t61=t60+t44;
float t62=t6+-t44;
float t63=-t22+t41;
x[0LL*m*C*D*n+0LL*n]=t45;
x[0LL*m*C*D*n+1LL*n]=t46;
x[0LL*m*C*D*n+2LL*n]=t34;
x[0LL*m*C*D*n+3LL*n]=t48;
x[1LL*m*C*D*n+0LL*n]=t49;
x[1LL*m*C*D*n+1LL*n]=t52;
x[1LL*m*C*D*n+2LL*n]=t27;
x[1LL*m*C*D*n+3LL*n]=t53;
x[2LL*m*C*D*n+0LL*n]=t55;
x[2LL*m*C*D*n+1LL*n]=t56;
x[2LL*m*C*D*n+2LL*n]=t58;
x[2LL*m*C*D*n+3LL*n]=t59;
x[3LL*m*C*D*n+0LL*n]=t61;
x[3LL*m*C*D*n+1LL*n]=t62;
x[3LL*m*C*D*n+2LL*n]=-t31;
x[3LL*m*C*D*n+3LL*n]=t63;
}
}

int launch95_4(float*x,float*y,int m,int n,int opt,cudaStream_t st){
   constexpr int M=1066*4;
#define EXEC95(V,T) do {static int rc=cudaFuncSetAttribute(fuse95_4<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*M); if(rc)return rc; fuse95_4<V,T><<<m*n/V,T,V*M,st>>>(x,y,m,n);} while(0)
   if(opt==0)EXEC95(4,224);
   if(opt==1)EXEC95(4,128);
   if(opt==2)EXEC95(8,256);
   if(opt==3)EXEC95(8,384);
#undef EXEC95
   return cudaGetLastError();
}


template<int V,int T>
__global__ void fuse95_5(const float*__restrict__ X,float*__restrict__ Y,int m,int n){
    constexpr int A=4,B=10,C=2,D=4,R=26,S=115,L=A*C;
    extern __shared__ float shared[];
    int span=m*n,tid=threadIdx.x,tx=tid%V,i=blockIdx.x*V+tx;
    for(int y=tid/V;y<S;y+=T/V){
        const float *x=X+y*span+i;
        auto u=shared+(y*(L+1))*V+tx;

float t1=x[0LL*S*span];
float t2=x[1LL*S*span];
float t3=x[2LL*S*span];
float t4=x[3LL*S*span];
float t5=x[4LL*S*span];
float t6=x[5LL*S*span];
float t7=x[6LL*S*span];
float t8=x[7LL*S*span];
float t9=x[8LL*S*span];
float t10=x[9LL*S*span];
float t11=x[10LL*S*span];
float t12=x[11LL*S*span];
float t13=x[12LL*S*span];
float t14=x[13LL*S*span];
float t15=x[14LL*S*span];
float t16=x[15LL*S*span];
float t17=x[16LL*S*span];
float t18=x[17LL*S*span];
float t19=x[18LL*S*span];
float t20=x[19LL*S*span];
float t21=x[20LL*S*span];
float t22=x[21LL*S*span];
float t23=x[22LL*S*span];
float t24=x[23LL*S*span];
float t25=x[24LL*S*span];
float t26=x[25LL*S*span];
float t27=t22+t2;
float t28=t3+-t2;
float t29=t10+t27;
float t30=t14+t7;
float t31=t5+-t28;
float t32=t20+t25;
float t33=t8+-t9;
float t34=t1+-t23;
float t35=t18+t28;
float t36=t35+t29;
float t37=t16+t30;
float t38=t37+t33;
float t39=t24+t23;
float t40=t39+t15;
float t41=t40+t32;
float t42=t21+t9;
float t43=t42+t41;
float t44=t12+-t25;
float t45=t44+t31;
float t46=t45+t33;
float t47=t4+t19;
float t48=t47+t38;
float t49=t13+-t31;
float t50=t49+t34;
float t51=t50+-t38;
float t52=t11+t36;
float t53=t52+-t41;
float t54=t17+-t11;
float t55=t54+-t29;
float t56=t55+t32;
float t57=t26+t15;
float t58=t57+-t7;
float t59=t58+-t36;
float t60=t6+t27;
float t61=t60+t30;
float t62=t61+-t34;
u[0*V]=t43;
u[1*V]=t46;
u[2*V]=t48;
u[3*V]=t51;
u[4*V]=t53;
u[5*V]=t56;
u[6*V]=t59;
u[7*V]=t62;
}
    __syncthreads();
    for(int y=tid/V;y<L;y+=T/V){
        int h=i/n,w=i%n;
        auto u=shared+y*V+tx;
        float *x=Y+((int64_t(y/C)*B*m+h)*C*D+y%C*D)*n+w;

float t1=u[0*V*(L+1)];
float t2=u[1*V*(L+1)];
float t3=u[2*V*(L+1)];
float t4=u[3*V*(L+1)];
float t5=u[4*V*(L+1)];
float t6=u[5*V*(L+1)];
float t7=u[6*V*(L+1)];
float t8=u[7*V*(L+1)];
float t9=u[8*V*(L+1)];
float t10=u[9*V*(L+1)];
float t11=u[10*V*(L+1)];
float t12=u[11*V*(L+1)];
float t13=u[12*V*(L+1)];
float t14=u[13*V*(L+1)];
float t15=u[14*V*(L+1)];
float t16=u[15*V*(L+1)];
float t17=u[16*V*(L+1)];
float t18=u[17*V*(L+1)];
float t19=u[18*V*(L+1)];
float t20=u[19*V*(L+1)];
float t21=u[20*V*(L+1)];
float t22=u[21*V*(L+1)];
float t23=u[22*V*(L+1)];
float t24=u[23*V*(L+1)];
float t25=u[24*V*(L+1)];
float t26=u[25*V*(L+1)];
float t27=u[26*V*(L+1)];
float t28=u[27*V*(L+1)];
float t29=u[28*V*(L+1)];
float t30=u[29*V*(L+1)];
float t31=u[30*V*(L+1)];
float t32=u[31*V*(L+1)];
float t33=u[32*V*(L+1)];
float t34=u[33*V*(L+1)];
float t35=u[34*V*(L+1)];
float t36=u[35*V*(L+1)];
float t37=u[36*V*(L+1)];
float t38=u[37*V*(L+1)];
float t39=u[38*V*(L+1)];
float t40=u[39*V*(L+1)];
float t41=u[40*V*(L+1)];
float t42=u[41*V*(L+1)];
float t43=u[42*V*(L+1)];
float t44=u[43*V*(L+1)];
float t45=u[44*V*(L+1)];
float t46=u[45*V*(L+1)];
float t47=u[46*V*(L+1)];
float t48=u[47*V*(L+1)];
float t49=u[48*V*(L+1)];
float t50=u[49*V*(L+1)];
float t51=u[50*V*(L+1)];
float t52=u[51*V*(L+1)];
float t53=u[52*V*(L+1)];
float t54=u[53*V*(L+1)];
float t55=u[54*V*(L+1)];
float t56=u[55*V*(L+1)];
float t57=u[56*V*(L+1)];
float t58=u[57*V*(L+1)];
float t59=u[58*V*(L+1)];
float t60=u[59*V*(L+1)];
float t61=u[60*V*(L+1)];
float t62=u[61*V*(L+1)];
float t63=u[62*V*(L+1)];
float t64=u[63*V*(L+1)];
float t65=u[64*V*(L+1)];
float t66=u[65*V*(L+1)];
float t67=u[66*V*(L+1)];
float t68=u[67*V*(L+1)];
float t69=u[68*V*(L+1)];
float t70=u[69*V*(L+1)];
float t71=u[70*V*(L+1)];
float t72=u[71*V*(L+1)];
float t73=u[72*V*(L+1)];
float t74=u[73*V*(L+1)];
float t75=u[74*V*(L+1)];
float t76=u[75*V*(L+1)];
float t77=u[76*V*(L+1)];
float t78=u[77*V*(L+1)];
float t79=u[78*V*(L+1)];
float t80=u[79*V*(L+1)];
float t81=u[80*V*(L+1)];
float t82=u[81*V*(L+1)];
float t83=u[82*V*(L+1)];
float t84=u[83*V*(L+1)];
float t85=u[84*V*(L+1)];
float t86=u[85*V*(L+1)];
float t87=u[86*V*(L+1)];
float t88=u[87*V*(L+1)];
float t89=u[88*V*(L+1)];
float t90=u[89*V*(L+1)];
float t91=u[90*V*(L+1)];
float t92=u[91*V*(L+1)];
float t93=u[92*V*(L+1)];
float t94=u[93*V*(L+1)];
float t95=u[94*V*(L+1)];
float t96=u[95*V*(L+1)];
float t97=u[96*V*(L+1)];
float t98=u[97*V*(L+1)];
float t99=u[98*V*(L+1)];
float t100=u[99*V*(L+1)];
float t101=u[100*V*(L+1)];
float t102=u[101*V*(L+1)];
float t103=u[102*V*(L+1)];
float t104=u[103*V*(L+1)];
float t105=u[104*V*(L+1)];
float t106=u[105*V*(L+1)];
float t107=u[106*V*(L+1)];
float t108=u[107*V*(L+1)];
float t109=u[108*V*(L+1)];
float t110=u[109*V*(L+1)];
float t111=u[110*V*(L+1)];
float t112=u[111*V*(L+1)];
float t113=u[112*V*(L+1)];
float t114=u[113*V*(L+1)];
float t115=u[114*V*(L+1)];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
x[0LL*m*C*D*n+0LL*n]=t218;
x[0LL*m*C*D*n+1LL*n]=t221;
x[0LL*m*C*D*n+2LL*n]=t223;
x[0LL*m*C*D*n+3LL*n]=t224;
x[1LL*m*C*D*n+0LL*n]=t229;
x[1LL*m*C*D*n+1LL*n]=-t215;
x[1LL*m*C*D*n+2LL*n]=t233;
x[1LL*m*C*D*n+3LL*n]=t239;
x[2LL*m*C*D*n+0LL*n]=t244;
x[2LL*m*C*D*n+1LL*n]=t250;
x[2LL*m*C*D*n+2LL*n]=t254;
x[2LL*m*C*D*n+3LL*n]=t203;
x[3LL*m*C*D*n+0LL*n]=t255;
x[3LL*m*C*D*n+1LL*n]=t256;
x[3LL*m*C*D*n+2LL*n]=t258;
x[3LL*m*C*D*n+3LL*n]=t259;
x[4LL*m*C*D*n+0LL*n]=t263;
x[4LL*m*C*D*n+1LL*n]=t267;
x[4LL*m*C*D*n+2LL*n]=t209;
x[4LL*m*C*D*n+3LL*n]=t271;
x[5LL*m*C*D*n+0LL*n]=t273;
x[5LL*m*C*D*n+1LL*n]=t217;
x[5LL*m*C*D*n+2LL*n]=t274;
x[5LL*m*C*D*n+3LL*n]=t276;
x[6LL*m*C*D*n+0LL*n]=t278;
x[6LL*m*C*D*n+1LL*n]=t212;
x[6LL*m*C*D*n+2LL*n]=t279;
x[6LL*m*C*D*n+3LL*n]=t280;
x[7LL*m*C*D*n+0LL*n]=t207;
x[7LL*m*C*D*n+1LL*n]=t284;
x[7LL*m*C*D*n+2LL*n]=t288;
x[7LL*m*C*D*n+3LL*n]=t293;
x[8LL*m*C*D*n+0LL*n]=t295;
x[8LL*m*C*D*n+1LL*n]=t296;
x[8LL*m*C*D*n+2LL*n]=t210;
x[8LL*m*C*D*n+3LL*n]=t298;
x[9LL*m*C*D*n+0LL*n]=t302;
x[9LL*m*C*D*n+1LL*n]=t307;
x[9LL*m*C*D*n+2LL*n]=t312;
x[9LL*m*C*D*n+3LL*n]=t316;
}
}

int launch95_5(float*x,float*y,int m,int n,int opt,cudaStream_t st){
   constexpr int M=1035*4;
#define EXEC95(V,T) do {static int rc=cudaFuncSetAttribute(fuse95_5<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*M); if(rc)return rc; fuse95_5<V,T><<<m*n/V,T,V*M,st>>>(x,y,m,n);} while(0)
   if(opt==0)EXEC95(4,224);
   if(opt==1)EXEC95(4,128);
   if(opt==2)EXEC95(8,256);
   if(opt==3)EXEC95(8,384);
#undef EXEC95
   return cudaGetLastError();
}


template<int V,int T>
__global__ void fuse95_6(const float*__restrict__ X,float*__restrict__ Y,int m,int n){
    constexpr int A=10,B=6,C=4,D=4,R=115,S=39,L=A*C;
    extern __shared__ float shared[];
    int span=m*n,tid=threadIdx.x,tx=tid%V,i=blockIdx.x*V+tx;
    for(int y=tid/V;y<S;y+=T/V){
        const float *x=X+y*span+i;
        auto u=shared+(y*(L+1))*V+tx;

float t1=x[0LL*S*span];
float t2=x[1LL*S*span];
float t3=x[2LL*S*span];
float t4=x[3LL*S*span];
float t5=x[4LL*S*span];
float t6=x[5LL*S*span];
float t7=x[6LL*S*span];
float t8=x[7LL*S*span];
float t9=x[8LL*S*span];
float t10=x[9LL*S*span];
float t11=x[10LL*S*span];
float t12=x[11LL*S*span];
float t13=x[12LL*S*span];
float t14=x[13LL*S*span];
float t15=x[14LL*S*span];
float t16=x[15LL*S*span];
float t17=x[16LL*S*span];
float t18=x[17LL*S*span];
float t19=x[18LL*S*span];
float t20=x[19LL*S*span];
float t21=x[20LL*S*span];
float t22=x[21LL*S*span];
float t23=x[22LL*S*span];
float t24=x[23LL*S*span];
float t25=x[24LL*S*span];
float t26=x[25LL*S*span];
float t27=x[26LL*S*span];
float t28=x[27LL*S*span];
float t29=x[28LL*S*span];
float t30=x[29LL*S*span];
float t31=x[30LL*S*span];
float t32=x[31LL*S*span];
float t33=x[32LL*S*span];
float t34=x[33LL*S*span];
float t35=x[34LL*S*span];
float t36=x[35LL*S*span];
float t37=x[36LL*S*span];
float t38=x[37LL*S*span];
float t39=x[38LL*S*span];
float t40=x[39LL*S*span];
float t41=x[40LL*S*span];
float t42=x[41LL*S*span];
float t43=x[42LL*S*span];
float t44=x[43LL*S*span];
float t45=x[44LL*S*span];
float t46=x[45LL*S*span];
float t47=x[46LL*S*span];
float t48=x[47LL*S*span];
float t49=x[48LL*S*span];
float t50=x[49LL*S*span];
float t51=x[50LL*S*span];
float t52=x[51LL*S*span];
float t53=x[52LL*S*span];
float t54=x[53LL*S*span];
float t55=x[54LL*S*span];
float t56=x[55LL*S*span];
float t57=x[56LL*S*span];
float t58=x[57LL*S*span];
float t59=x[58LL*S*span];
float t60=x[59LL*S*span];
float t61=x[60LL*S*span];
float t62=x[61LL*S*span];
float t63=x[62LL*S*span];
float t64=x[63LL*S*span];
float t65=x[64LL*S*span];
float t66=x[65LL*S*span];
float t67=x[66LL*S*span];
float t68=x[67LL*S*span];
float t69=x[68LL*S*span];
float t70=x[69LL*S*span];
float t71=x[70LL*S*span];
float t72=x[71LL*S*span];
float t73=x[72LL*S*span];
float t74=x[73LL*S*span];
float t75=x[74LL*S*span];
float t76=x[75LL*S*span];
float t77=x[76LL*S*span];
float t78=x[77LL*S*span];
float t79=x[78LL*S*span];
float t80=x[79LL*S*span];
float t81=x[80LL*S*span];
float t82=x[81LL*S*span];
float t83=x[82LL*S*span];
float t84=x[83LL*S*span];
float t85=x[84LL*S*span];
float t86=x[85LL*S*span];
float t87=x[86LL*S*span];
float t88=x[87LL*S*span];
float t89=x[88LL*S*span];
float t90=x[89LL*S*span];
float t91=x[90LL*S*span];
float t92=x[91LL*S*span];
float t93=x[92LL*S*span];
float t94=x[93LL*S*span];
float t95=x[94LL*S*span];
float t96=x[95LL*S*span];
float t97=x[96LL*S*span];
float t98=x[97LL*S*span];
float t99=x[98LL*S*span];
float t100=x[99LL*S*span];
float t101=x[100LL*S*span];
float t102=x[101LL*S*span];
float t103=x[102LL*S*span];
float t104=x[103LL*S*span];
float t105=x[104LL*S*span];
float t106=x[105LL*S*span];
float t107=x[106LL*S*span];
float t108=x[107LL*S*span];
float t109=x[108LL*S*span];
float t110=x[109LL*S*span];
float t111=x[110LL*S*span];
float t112=x[111LL*S*span];
float t113=x[112LL*S*span];
float t114=x[113LL*S*span];
float t115=x[114LL*S*span];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
u[0*V]=t218;
u[1*V]=t221;
u[2*V]=t223;
u[3*V]=t224;
u[4*V]=t229;
u[5*V]=-t215;
u[6*V]=t233;
u[7*V]=t239;
u[8*V]=t244;
u[9*V]=t250;
u[10*V]=t254;
u[11*V]=t203;
u[12*V]=t255;
u[13*V]=t256;
u[14*V]=t258;
u[15*V]=t259;
u[16*V]=t263;
u[17*V]=t267;
u[18*V]=t209;
u[19*V]=t271;
u[20*V]=t273;
u[21*V]=t217;
u[22*V]=t274;
u[23*V]=t276;
u[24*V]=t278;
u[25*V]=t212;
u[26*V]=t279;
u[27*V]=t280;
u[28*V]=t207;
u[29*V]=t284;
u[30*V]=t288;
u[31*V]=t293;
u[32*V]=t295;
u[33*V]=t296;
u[34*V]=t210;
u[35*V]=t298;
u[36*V]=t302;
u[37*V]=t307;
u[38*V]=t312;
u[39*V]=t316;
}
    __syncthreads();
    for(int y=tid/V;y<L;y+=T/V){
        int h=i/n,w=i%n;
        auto u=shared+y*V+tx;
        float *x=Y+((int64_t(y/C)*B*m+h)*C*D+y%C*D)*n+w;

float t1=u[0*V*(L+1)];
float t2=u[1*V*(L+1)];
float t3=u[2*V*(L+1)];
float t4=u[3*V*(L+1)];
float t5=u[4*V*(L+1)];
float t6=u[5*V*(L+1)];
float t7=u[6*V*(L+1)];
float t8=u[7*V*(L+1)];
float t9=u[8*V*(L+1)];
float t10=u[9*V*(L+1)];
float t11=u[10*V*(L+1)];
float t12=u[11*V*(L+1)];
float t13=u[12*V*(L+1)];
float t14=u[13*V*(L+1)];
float t15=u[14*V*(L+1)];
float t16=u[15*V*(L+1)];
float t17=u[16*V*(L+1)];
float t18=u[17*V*(L+1)];
float t19=u[18*V*(L+1)];
float t20=u[19*V*(L+1)];
float t21=u[20*V*(L+1)];
float t22=u[21*V*(L+1)];
float t23=u[22*V*(L+1)];
float t24=u[23*V*(L+1)];
float t25=u[24*V*(L+1)];
float t26=u[25*V*(L+1)];
float t27=u[26*V*(L+1)];
float t28=u[27*V*(L+1)];
float t29=u[28*V*(L+1)];
float t30=u[29*V*(L+1)];
float t31=u[30*V*(L+1)];
float t32=u[31*V*(L+1)];
float t33=u[32*V*(L+1)];
float t34=u[33*V*(L+1)];
float t35=u[34*V*(L+1)];
float t36=u[35*V*(L+1)];
float t37=u[36*V*(L+1)];
float t38=u[37*V*(L+1)];
float t39=u[38*V*(L+1)];
float t40=-t18+t26;
float t41=-t17+-t40;
float t42=-t11+-t41;
float t43=-t12+-t30;
float t44=t43+t21;
float t45=t5+t44;
float t46=-t29+t26;
float t47=-t10+-t46;
float t48=t6+-t47;
float t49=t38+-t1;
float t50=-t33+-t38;
float t51=t4+-t50;
float t52=t51+t37;
float t53=t8+-t15;
float t54=t53+-t6;
float t55=-t35+t11;
float t56=t22+t45;
float t57=t9+t1;
float t58=t16+-t30;
float t59=t58+t4;
float t60=-t3+t55;
float t61=-t24+-t54;
float t62=t25+-t48;
float t63=t62+-t59;
float t64=-t23+t2;
float t65=t64+-t56;
float t66=t36+t59;
float t67=-t32+t65;
float t68=t30+t56;
float t69=-t14+t15;
float t70=t69+t55;
float t71=t41+t2;
float t72=t39+-t42;
float t73=t72+t45;
float t74=t73+t65;
float t75=t13+t52;
float t76=t75+t57;
float t77=t76+-t31;
float t78=t49+-t52;
float t79=t78+-t63;
float t80=t15+t60;
float t81=-t31+-t60;
float t82=t81+-t61;
float t83=t7+t15;
float t84=t83+-t57;
float t85=-t28+t6;
float t86=t85+t46;
float t87=t34+-t11;
float t88=t87+t40;
float t89=-t26+t21;
float t90=t20+t44;
float t91=-t27+t54;
float t92=t47+t37;
float t93=-t19+t6;
float t94=t93+t50;
x[0LL*m*C*D*n+0LL*n]=t66;
x[0LL*m*C*D*n+1LL*n]=t67;
x[0LL*m*C*D*n+2LL*n]=t68;
x[0LL*m*C*D*n+3LL*n]=t45;
x[1LL*m*C*D*n+0LL*n]=t70;
x[1LL*m*C*D*n+1LL*n]=t42;
x[1LL*m*C*D*n+2LL*n]=t71;
x[1LL*m*C*D*n+3LL*n]=t74;
x[2LL*m*C*D*n+0LL*n]=t63;
x[2LL*m*C*D*n+1LL*n]=t77;
x[2LL*m*C*D*n+2LL*n]=t79;
x[2LL*m*C*D*n+3LL*n]=t49;
x[3LL*m*C*D*n+0LL*n]=t80;
x[3LL*m*C*D*n+1LL*n]=t61;
x[3LL*m*C*D*n+2LL*n]=t82;
x[3LL*m*C*D*n+3LL*n]=t84;
x[4LL*m*C*D*n+0LL*n]=t86;
x[4LL*m*C*D*n+1LL*n]=t88;
x[4LL*m*C*D*n+2LL*n]=t89;
x[4LL*m*C*D*n+3LL*n]=t90;
x[5LL*m*C*D*n+0LL*n]=t48;
x[5LL*m*C*D*n+1LL*n]=t91;
x[5LL*m*C*D*n+2LL*n]=t92;
x[5LL*m*C*D*n+3LL*n]=t94;
}
}

int launch95_6(float*x,float*y,int m,int n,int opt,cudaStream_t st){
   constexpr int M=1599*4;
#define EXEC95(V,T) do {static int rc=cudaFuncSetAttribute(fuse95_6<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*M); if(rc)return rc; fuse95_6<V,T><<<m*n/V,T,V*M,st>>>(x,y,m,n);} while(0)
   if(opt==0)EXEC95(4,224);
   if(opt==1)EXEC95(4,128);
   if(opt==2)EXEC95(8,256);
   if(opt==3)EXEC95(8,384);
#undef EXEC95
   return cudaGetLastError();
}


template<int V,int T>
__global__ void fuse95_7(const float*__restrict__ X,float*__restrict__ Y,int m,int n){
    constexpr int A=6,B=10,C=2,D=4,R=39,S=115,L=A*C;
    extern __shared__ float shared[];
    int span=m*n,tid=threadIdx.x,tx=tid%V,i=blockIdx.x*V+tx;
    for(int y=tid/V;y<S;y+=T/V){
        const float *x=X+y*span+i;
        auto u=shared+(y*(L+1))*V+tx;

float t1=x[0LL*S*span];
float t2=x[1LL*S*span];
float t3=x[2LL*S*span];
float t4=x[3LL*S*span];
float t5=x[4LL*S*span];
float t6=x[5LL*S*span];
float t7=x[6LL*S*span];
float t8=x[7LL*S*span];
float t9=x[8LL*S*span];
float t10=x[9LL*S*span];
float t11=x[10LL*S*span];
float t12=x[11LL*S*span];
float t13=x[12LL*S*span];
float t14=x[13LL*S*span];
float t15=x[14LL*S*span];
float t16=x[15LL*S*span];
float t17=x[16LL*S*span];
float t18=x[17LL*S*span];
float t19=x[18LL*S*span];
float t20=x[19LL*S*span];
float t21=x[20LL*S*span];
float t22=x[21LL*S*span];
float t23=x[22LL*S*span];
float t24=x[23LL*S*span];
float t25=x[24LL*S*span];
float t26=x[25LL*S*span];
float t27=x[26LL*S*span];
float t28=x[27LL*S*span];
float t29=x[28LL*S*span];
float t30=x[29LL*S*span];
float t31=x[30LL*S*span];
float t32=x[31LL*S*span];
float t33=x[32LL*S*span];
float t34=x[33LL*S*span];
float t35=x[34LL*S*span];
float t36=x[35LL*S*span];
float t37=x[36LL*S*span];
float t38=x[37LL*S*span];
float t39=x[38LL*S*span];
float t40=t16+t25;
float t41=t29+t28;
float t42=t36+-t40;
float t43=t9+t7;
float t44=-t35+t3;
float t45=t12+t20;
float t46=t8+t24;
float t47=t18+t34;
float t48=t5+t45;
float t49=t17+t47;
float t50=t19+t25;
float t51=t11+-t44;
float t52=-t6+t41;
float t53=t52+t46;
float t54=t4+t42;
float t55=t13+-t43;
float t56=t32+t30;
float t57=t56+t42;
float t58=t57+t48;
float t59=t22+t39;
float t60=t59+-t30;
float t61=t60+t23;
float t62=t61+t40;
float t63=t62+-t45;
float t64=-t2+-t32;
float t65=t64+-t23;
float t66=t65+t47;
float t67=t66+-t51;
float t68=-t39+t14;
float t69=t68+-t49;
float t70=t69+t51;
float t71=-t1+t54;
float t72=t71+t55;
float t73=t38+t33;
float t74=t73+t1;
float t75=t74+t43;
float t76=t75+t50;
float t77=t31+t24;
float t78=t77+-t3;
float t79=t78+-t55;
float t80=t15+t27;
float t81=t80+-t14;
float t82=t81+-t7;
float t83=t82+t44;
float t84=t83+-t46;
float t85=t21+-t34;
float t86=t85+-t28;
float t87=t86+-t48;
float t88=t26+t20;
float t89=t88+t10;
float t90=t89+t41;
float t91=t90+t49;
float t92=t37+t33;
float t93=t92+t53;
float t94=t93+t54;
float t95=t27+-t10;
float t96=t95+t50;
float t97=t96+-t53;
u[0*V]=t58;
u[1*V]=t63;
u[2*V]=t67;
u[3*V]=t70;
u[4*V]=t72;
u[5*V]=t76;
u[6*V]=t79;
u[7*V]=t84;
u[8*V]=t87;
u[9*V]=t91;
u[10*V]=t94;
u[11*V]=t97;
}
    __syncthreads();
    for(int y=tid/V;y<L;y+=T/V){
        int h=i/n,w=i%n;
        auto u=shared+y*V+tx;
        float *x=Y+((int64_t(y/C)*B*m+h)*C*D+y%C*D)*n+w;

float t1=u[0*V*(L+1)];
float t2=u[1*V*(L+1)];
float t3=u[2*V*(L+1)];
float t4=u[3*V*(L+1)];
float t5=u[4*V*(L+1)];
float t6=u[5*V*(L+1)];
float t7=u[6*V*(L+1)];
float t8=u[7*V*(L+1)];
float t9=u[8*V*(L+1)];
float t10=u[9*V*(L+1)];
float t11=u[10*V*(L+1)];
float t12=u[11*V*(L+1)];
float t13=u[12*V*(L+1)];
float t14=u[13*V*(L+1)];
float t15=u[14*V*(L+1)];
float t16=u[15*V*(L+1)];
float t17=u[16*V*(L+1)];
float t18=u[17*V*(L+1)];
float t19=u[18*V*(L+1)];
float t20=u[19*V*(L+1)];
float t21=u[20*V*(L+1)];
float t22=u[21*V*(L+1)];
float t23=u[22*V*(L+1)];
float t24=u[23*V*(L+1)];
float t25=u[24*V*(L+1)];
float t26=u[25*V*(L+1)];
float t27=u[26*V*(L+1)];
float t28=u[27*V*(L+1)];
float t29=u[28*V*(L+1)];
float t30=u[29*V*(L+1)];
float t31=u[30*V*(L+1)];
float t32=u[31*V*(L+1)];
float t33=u[32*V*(L+1)];
float t34=u[33*V*(L+1)];
float t35=u[34*V*(L+1)];
float t36=u[35*V*(L+1)];
float t37=u[36*V*(L+1)];
float t38=u[37*V*(L+1)];
float t39=u[38*V*(L+1)];
float t40=u[39*V*(L+1)];
float t41=u[40*V*(L+1)];
float t42=u[41*V*(L+1)];
float t43=u[42*V*(L+1)];
float t44=u[43*V*(L+1)];
float t45=u[44*V*(L+1)];
float t46=u[45*V*(L+1)];
float t47=u[46*V*(L+1)];
float t48=u[47*V*(L+1)];
float t49=u[48*V*(L+1)];
float t50=u[49*V*(L+1)];
float t51=u[50*V*(L+1)];
float t52=u[51*V*(L+1)];
float t53=u[52*V*(L+1)];
float t54=u[53*V*(L+1)];
float t55=u[54*V*(L+1)];
float t56=u[55*V*(L+1)];
float t57=u[56*V*(L+1)];
float t58=u[57*V*(L+1)];
float t59=u[58*V*(L+1)];
float t60=u[59*V*(L+1)];
float t61=u[60*V*(L+1)];
float t62=u[61*V*(L+1)];
float t63=u[62*V*(L+1)];
float t64=u[63*V*(L+1)];
float t65=u[64*V*(L+1)];
float t66=u[65*V*(L+1)];
float t67=u[66*V*(L+1)];
float t68=u[67*V*(L+1)];
float t69=u[68*V*(L+1)];
float t70=u[69*V*(L+1)];
float t71=u[70*V*(L+1)];
float t72=u[71*V*(L+1)];
float t73=u[72*V*(L+1)];
float t74=u[73*V*(L+1)];
float t75=u[74*V*(L+1)];
float t76=u[75*V*(L+1)];
float t77=u[76*V*(L+1)];
float t78=u[77*V*(L+1)];
float t79=u[78*V*(L+1)];
float t80=u[79*V*(L+1)];
float t81=u[80*V*(L+1)];
float t82=u[81*V*(L+1)];
float t83=u[82*V*(L+1)];
float t84=u[83*V*(L+1)];
float t85=u[84*V*(L+1)];
float t86=u[85*V*(L+1)];
float t87=u[86*V*(L+1)];
float t88=u[87*V*(L+1)];
float t89=u[88*V*(L+1)];
float t90=u[89*V*(L+1)];
float t91=u[90*V*(L+1)];
float t92=u[91*V*(L+1)];
float t93=u[92*V*(L+1)];
float t94=u[93*V*(L+1)];
float t95=u[94*V*(L+1)];
float t96=u[95*V*(L+1)];
float t97=u[96*V*(L+1)];
float t98=u[97*V*(L+1)];
float t99=u[98*V*(L+1)];
float t100=u[99*V*(L+1)];
float t101=u[100*V*(L+1)];
float t102=u[101*V*(L+1)];
float t103=u[102*V*(L+1)];
float t104=u[103*V*(L+1)];
float t105=u[104*V*(L+1)];
float t106=u[105*V*(L+1)];
float t107=u[106*V*(L+1)];
float t108=u[107*V*(L+1)];
float t109=u[108*V*(L+1)];
float t110=u[109*V*(L+1)];
float t111=u[110*V*(L+1)];
float t112=u[111*V*(L+1)];
float t113=u[112*V*(L+1)];
float t114=u[113*V*(L+1)];
float t115=u[114*V*(L+1)];
float t116=t88+t13;
float t117=t116+t98;
float t118=t33+t16;
float t119=t118+t68;
float t120=t41+t53;
float t121=t2+t119;
float t122=t121+t75;
float t123=t106+t51;
float t124=t123+t71;
float t125=-t95+-t76;
float t126=t125+t117;
float t127=t92+t97;
float t128=t85+t120;
float t129=t128+t1;
float t130=-t79+-t63;
float t131=t130+-t67;
float t132=t77+-t114;
float t133=t72+t90;
float t134=t57+t132;
float t135=t134+t133;
float t136=t55+t122;
float t137=-t36+t126;
float t138=-t34+-t99;
float t139=t138+-t113;
float t140=t31+t127;
float t141=t140+t44;
float t142=t18+-t71;
float t143=t142+t96;
float t144=-t6+-t86;
float t145=t111+t30;
float t146=t145+t143;
float t147=-t99+t129;
float t148=t131+-t42;
float t149=t148+-t17;
float t150=t107+t124;
float t151=-t103+t117;
float t152=-t100+t149;
float t153=t91+t27;
float t154=-t89+t119;
float t155=-t83+t67;
float t156=t155+-t8;
float t157=t82+t124;
float t158=t157+t136;
float t159=t80+t146;
float t160=t69+-t139;
float t161=t160+t147;
float t162=t66+t158;
float t163=-t59+t137;
float t164=t163+t156;
float t165=t52+t141;
float t166=t165+t153;
float t167=-t50+t78;
float t168=-t43+t164;
float t169=-t40+-t135;
float t170=t169+t167;
float t171=t32+-t111;
float t172=t22+-t143;
float t173=-t20+t141;
float t174=t173+t168;
float t175=t15+-t17;
float t176=-t12+-t156;
float t177=-t11+t144;
float t178=t177+t135;
float t179=t9+t129;
float t180=t179+t162;
float t181=-t4+t174;
float t182=t151+t166;
float t183=t81+t176;
float t184=-t14+t5;
float t185=t154+t161;
float t186=t99+-t109;
float t187=t110+t152;
float t188=t105+-t119;
float t189=t188+t159;
float t190=t104+t180;
float t191=t102+t71;
float t192=t191+-t149;
float t193=t94+t23;
float t194=-t93+-t193;
float t195=-t87+t42;
float t196=t84+-t67;
float t197=t196+t146;
float t198=-t74+t141;
float t199=t198+-t171;
float t200=t73+-t30;
float t201=t70+t141;
float t202=t201+t195;
float t203=-t65+-t197;
float t204=t64+-t129;
float t205=t204+t200;
float t206=t60+t46;
float t207=t54+t190;
float t208=t38+-t172;
float t209=t37+t181;
float t210=t29+t178;
float t211=t25+t147;
float t212=t211+t175;
float t213=t21+t131;
float t214=t19+t206;
float t215=t10+t192;
float t216=t3+t119;
float t217=t216+t213;
float t218=t150+t151;
float t219=t39+t117;
float t220=t219+t187;
float t221=t220+t215;
float t222=t49+t71;
float t223=t222+t137;
float t224=-t117+t208;
float t225=t63+t152;
float t226=t225+-t78;
float t227=t226+-t150;
float t228=t227+t47;
float t229=t228+t195;
float t230=-t56+-t175;
float t231=t230+t183;
float t232=t231+-t192;
float t233=t232+-t213;
float t234=t26+t167;
float t235=t234+t5;
float t236=t235+-t187;
float t237=t236+t199;
float t238=t237+-t202;
float t239=t238+-t208;
float t240=t7+-t47;
float t241=t240+t171;
float t242=t241+t172;
float t243=t242+-t150;
float t244=t243+t197;
float t245=t62+t186;
float t246=t245+t189;
float t247=t246+t193;
float t248=t247+t205;
float t249=t248+t212;
float t250=t249+t217;
float t251=-t96+t159;
float t252=t251+t23;
float t253=t252+t183;
float t254=t253+t200;
float t255=t166+-t47;
float t256=t35+t202;
float t257=-t48+-t164;
float t258=t257+t209;
float t259=-t14+-t199;
float t260=-t126+-t86;
float t261=t260+t8;
float t262=t261+t168;
float t263=t262+t182;
float t264=-t61+t139;
float t265=t264+t178;
float t266=t265+t181;
float t267=t266+t170;
float t268=-t76+t113;
float t269=t268+-t144;
float t270=t269+-t174;
float t271=t270+t184;
float t272=t28+-t67;
float t273=t272+t136;
float t274=t154+t176;
float t275=t24+t189;
float t276=t275+t203;
float t277=t112+-t158;
float t278=t277+t207;
float t279=t81+t161;
float t280=t108+t205;
float t281=-t75+t27;
float t282=t281+t180;
float t283=t282+-t186;
float t284=t283+-t206;
float t285=-t51+-t122;
float t286=t285+t162;
float t287=t286+-t46;
float t288=t287+t185;
float t289=-t58+t14;
float t290=t289+-t153;
float t291=t290+-t190;
float t292=t291+t194;
float t293=t292+t214;
float t294=t45+t135;
float t295=t294+t214;
float t296=t109+-t170;
float t297=-t135+-t5;
float t298=t297+t194;
float t299=-t101+t98;
float t300=t299+t90;
float t301=t300+t44;
float t302=t301+-t182;
float t303=t68+t120;
float t304=t303+-t99;
float t305=t304+-t97;
float t306=t305+-t132;
float t307=t306+-t170;
float t308=-t115+-t16;
float t309=t308+-t1;
float t310=t309+t114;
float t311=t310+t185;
float t312=t311+t210;
float t313=t13+-t53;
float t314=t313+t127;
float t315=t314+-t133;
float t316=t315+-t184;
x[0LL*m*C*D*n+0LL*n]=t218;
x[0LL*m*C*D*n+1LL*n]=t221;
x[0LL*m*C*D*n+2LL*n]=t223;
x[0LL*m*C*D*n+3LL*n]=t224;
x[1LL*m*C*D*n+0LL*n]=t229;
x[1LL*m*C*D*n+1LL*n]=-t215;
x[1LL*m*C*D*n+2LL*n]=t233;
x[1LL*m*C*D*n+3LL*n]=t239;
x[2LL*m*C*D*n+0LL*n]=t244;
x[2LL*m*C*D*n+1LL*n]=t250;
x[2LL*m*C*D*n+2LL*n]=t254;
x[2LL*m*C*D*n+3LL*n]=t203;
x[3LL*m*C*D*n+0LL*n]=t255;
x[3LL*m*C*D*n+1LL*n]=t256;
x[3LL*m*C*D*n+2LL*n]=t258;
x[3LL*m*C*D*n+3LL*n]=t259;
x[4LL*m*C*D*n+0LL*n]=t263;
x[4LL*m*C*D*n+1LL*n]=t267;
x[4LL*m*C*D*n+2LL*n]=t209;
x[4LL*m*C*D*n+3LL*n]=t271;
x[5LL*m*C*D*n+0LL*n]=t273;
x[5LL*m*C*D*n+1LL*n]=t217;
x[5LL*m*C*D*n+2LL*n]=t274;
x[5LL*m*C*D*n+3LL*n]=t276;
x[6LL*m*C*D*n+0LL*n]=t278;
x[6LL*m*C*D*n+1LL*n]=t212;
x[6LL*m*C*D*n+2LL*n]=t279;
x[6LL*m*C*D*n+3LL*n]=t280;
x[7LL*m*C*D*n+0LL*n]=t207;
x[7LL*m*C*D*n+1LL*n]=t284;
x[7LL*m*C*D*n+2LL*n]=t288;
x[7LL*m*C*D*n+3LL*n]=t293;
x[8LL*m*C*D*n+0LL*n]=t295;
x[8LL*m*C*D*n+1LL*n]=t296;
x[8LL*m*C*D*n+2LL*n]=t210;
x[8LL*m*C*D*n+3LL*n]=t298;
x[9LL*m*C*D*n+0LL*n]=t302;
x[9LL*m*C*D*n+1LL*n]=t307;
x[9LL*m*C*D*n+2LL*n]=t312;
x[9LL*m*C*D*n+3LL*n]=t316;
}
}

int launch95_7(float*x,float*y,int m,int n,int opt,cudaStream_t st){
   constexpr int M=1495*4;
#define EXEC95(V,T) do {static int rc=cudaFuncSetAttribute(fuse95_7<V,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,V*M); if(rc)return rc; fuse95_7<V,T><<<m*n/V,T,V*M,st>>>(x,y,m,n);} while(0)
   if(opt==0)EXEC95(4,224);
   if(opt==1)EXEC95(4,128);
   if(opt==2)EXEC95(8,256);
   if(opt==3)EXEC95(8,384);
#undef EXEC95
   return cudaGetLastError();
}

extern "C" int run95(float*x,float*y,int m,int n,int pair,int opt,cudaStream_t st){if((m*n)%8)return -1;switch(pair){
case 0: return launch95_0(x,y,m,n,opt,st);
case 1: return launch95_1(x,y,m,n,opt,st);
case 2: return launch95_2(x,y,m,n,opt,st);
case 3: return launch95_3(x,y,m,n,opt,st);
case 4: return launch95_4(x,y,m,n,opt,st);
case 5: return launch95_5(x,y,m,n,opt,st);
case 6: return launch95_6(x,y,m,n,opt,st);
case 7: return launch95_7(x,y,m,n,opt,st);
default:return -1;}}""",
}
