// FP32/BF16/FP16 input -> same-dtype fake quant, not packed FP4.
// Retains verified whole-block nonfinite handling and overflow protection.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cfloat>
#include <cmath>
#include <type_traits>
namespace {
constexpr int LANES=4, ELEMENTS=8, THREADS=256;
template<typename T> __device__ float read(T a){return (float)a;}
template<typename T> __device__ T write(float a){return (T)a;}
__device__ __forceinline__ float native_code(float z){
  float a=fabsf(z);float step=a<2.f?.5f:(a<4.f?1.f:2.f);
  float n=floorf(__fadd_rn(__fdiv_rn(a,step),.5f));
  float v=fminf(6.f,n*step);
  return z==0.f?0.f:copysignf(v,z);
}
__device__ __forceinline__ double score(float z){
 double u=(double)fabsf(z);
 double d=fmax(0.,.25-fabs(u-.5))+fmax(0.,.25-fabs(u-1.5))-4.*fmax(0.,u-7.);
 // Native FP32 (+0.5).floor rounds these immediate lower neighbors up.
 // Correct the analytic cost, without encoding/decoding two candidate tensors.
 if (__float_as_uint(fabsf(z))==0x3e7fffffu)d=u-.25;
 if (__float_as_uint(fabsf(z))==0x3effffffu)d=.75-u;
 return d;
}
template<typename T,int MODE>
__global__ void quantize_fp(const T* __restrict__ x,T* __restrict__ y,int64_t n,
                             int* scales){
 int64_t vector=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
 int64_t first=vector*ELEMENTS;if(first>=n)return;
 unsigned mask=((1u<<LANES)-1)<<(threadIdx.x&(32-LANES));
 float v[ELEMENTS],peak=0.f;unsigned nonfinite=0;
 #pragma unroll
 for(int j=0;j<ELEMENTS;++j){v[j]=read(x[first+j]);float a=fabsf(v[j]);peak=fmaxf(peak,a);nonfinite|=!isfinite(v[j]);}
 #pragma unroll
 for(int d=LANES/2;d;d>>=1){peak=fmaxf(peak,__shfl_xor_sync(mask,peak,d,LANES));nonfinite|=__shfl_xor_sync(mask,nonfinite,d,LANES);}
 int64_t block=vector/LANES;
 if(nonfinite){
  #pragma unroll
  for(int j=0;j<ELEMENTS;++j)y[first+j]=write<T>(NAN);
  if(!(threadIdx.x&(LANES-1))){if(scales)scales[block]=128;}return;
 }
 // Use the actual FP32 log2 rather than bit-floor: project log2 may round at
 // immediate neighbors of powers of two. This is part of native semantics.
 int e=max(-127,(int)floorf(log2f(fmaxf(peak,FLT_MIN)))-2);
 float s=exp2f((float)e),z[ELEMENTS];
 #pragma unroll
 for(int j=0;j<ELEMENTS;++j)z[j]=__fdiv_rn(v[j],s);
 bool coarse=false;
 if constexpr(MODE==1){
  double diff=0.;
  #pragma unroll
  for(int j=0;j<ELEMENTS;++j){
    if(e<=-126){
      // Native exp2f can be one subnormal ulp from an exact power of two.
      // Exceptional range: evaluate cell cost in original units; no extra
      // launch, tensor, host synchronization, or second output encoding.
      float f=__fmul_rn(native_code(z[j]),s);
      float c=__fmul_rn(native_code(__fdiv_rn(v[j],2.f*s)),2.f*s);
      double ef=(double)v[j]-(double)read(write<T>(f)),ec=(double)v[j]-(double)read(write<T>(c));
      diff+=(ec*ec-ef*ef);
    }else diff+=score(z[j]);
  }
  #pragma unroll
  for(int d=LANES/2;d;d>>=1)diff+=__shfl_xor_sync(mask,diff,d,LANES);
  coarse=diff<0.;
  if(e>125 || (e==125 && __fdiv_rn(peak,s)>=7.f))coarse=false;
  if constexpr(std::is_same<T,__half>::value){if(e>=13 && __fdiv_rn(peak,s)>=7.f)coarse=false;}
 }
 float selected=coarse?2.f*s:s;
 #pragma unroll
 for(int j=0;j<ELEMENTS;++j){
  // One final encoding. Use the original normalization when coarsening.
  float code=native_code(coarse?z[j]*.5f:z[j]);
  y[first+j]=write<T>(__fmul_rn(code,selected));
 }
 if(!(threadIdx.x&(LANES-1))){if(scales)scales[block]=peak==0.f?0:e+(int)coarse;}
}
template<typename T>int invoke(const void*x,void*y,int64_t n,int mode,cudaStream_t stream,int*scales){
 int grid=(n/ELEMENTS+THREADS-1)/THREADS;
 if(mode==0)quantize_fp<T,0><<<grid,THREADS,0,stream>>>((const T*)x,(T*)y,n,scales);
 else if(mode==1)quantize_fp<T,1><<<grid,THREADS,0,stream>>>((const T*)x,(T*)y,n,scales);
 else return cudaErrorInvalidValue;
 return cudaGetLastError();
}
}
extern "C" int mxfp4_fp_qdq(const void*x,void*y,int64_t n,int mode,int dtype,cudaStream_t stream,int*scales){
 if(n==0)return cudaSuccess;
 if(n<0||n%32||!x||!y)return cudaErrorInvalidValue;
 if(dtype==0)return invoke<float>(x,y,n,mode,stream,scales);
 if(dtype==1)return invoke<__nv_bfloat16>(x,y,n,mode,stream,scales);
 if(dtype==2)return invoke<__half>(x,y,n,mode,stream,scales);
 return cudaErrorInvalidValue;
}
