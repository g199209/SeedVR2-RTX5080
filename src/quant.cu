#include "quant.cuh"
#include <cub/block/block_reduce.cuh>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_bf16.h>
using Reduce=cub::BlockReduce<float,256>;

__global__ void rotate(const Brain* x,float* rotated){
    int idx=threadIdx.x,start=blockIdx.x*256;
    __shared__ float group[256];
    group[idx]=float(x[start+idx]);__syncthreads();
    for(int stride=1;stride<=64;stride*=4){
        int lane=(idx/stride)%4,base=idx-lane*stride;
        float value=0;for(int j=0;j<4;++j)value+=(j==3-lane?-1.f:1.f)*group[base+j*stride];
        __syncthreads();group[idx]=value;__syncthreads();
    }
    rotated[start+idx]=group[idx]*(1.f/16.f);
}
__global__ void to_int8(const float* rotated,int8_t* out,float* scales,int k){
    size_t row=size_t(blockIdx.x)*k;float m=0;
    for(int i=threadIdx.x;i<k;i+=256)m=fmaxf(m,fabsf(float(rotated[row+i])));
    __shared__ Reduce::TempStorage scratch;__shared__ float scale;
    float mx=Reduce(scratch).Reduce(m,cuda::maximum<>{});
    if(!threadIdx.x)scales[blockIdx.x]=scale=fmaxf(mx,1e-12f)/127.f;__syncthreads();
    for(int i=threadIdx.x;i<k;i+=256)out[row+i]=min(127,max(-128,__float2int_rn(float(Brain(float(Brain(rotated[row+i]))/float(Brain(scale)))))));
}
__global__ void scale_i32(const int* x,Brain* out,const float* a,const float* b,const Brain* bias,int n,int count){
    int i=blockIdx.x*256+threadIdx.x;if(i<count)out[i]=float(x[i])*a[i/n]*b[i%n]+(bias?float(bias[i%n]):0);
}
static Tensor int8_linear(Compute& g,DeviceWeights& weights,const Tensor& x,const std::string& key){
    const auto& w=weights.file[key+".weight"];int m=x.rows(),n=w.shape.at(0),k=x.c;
    if(k%256||w.shape.at(1)!=k||weights.file[key+".weight_scale"].bytes.size()!=size_t(n)*4)
        throw std::runtime_error("invalid INT8 ConvRot shape: "+key);
    Tensor y(x.t,x.h,x.w,n);
    // Bound the lifetime of the INT32 accumulator and keep odd text sequence lengths supported.
    for(int start=0;start<m;start+=8192){
        int count=std::min(8192,m-start),pad=(count+3)/4*4;
        Buffer rotated(size_t(count)*k*4),qx(size_t(pad)*k),scales(size_t(count)*4),acc(size_t(pad)*n*4);
        rotate<<<count*(k/256),256>>>(x.bf()+size_t(start)*k,rotated.as<float>());
        to_int8<<<count,256>>>(rotated.as<float>(),qx.as<int8_t>(),scales.as<float>(),k);
        if(pad>count)GPU(cudaMemsetAsync(qx.as<int8_t>()+size_t(count)*k,0,size_t(pad-count)*k));
        int one=1,zero=0;
        GPU(cublasGemmEx(g.blas,CUBLAS_OP_T,CUBLAS_OP_N,n,pad,k,&one,weights.get(key+".weight").storage.get(),
            CUDA_R_8I,k,qx.storage.get(),CUDA_R_8I,k,&zero,acc.storage.get(),CUDA_R_32I,n,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT));
        const Brain* bias=weights.file.contains(key+".bias")?weights.get(key+".bias").as<Brain>():nullptr;
        scale_i32<<<grid(size_t(count)*n),256>>>(acc.as<int>(),y.bf()+size_t(start)*n,scales.as<float>(),weights.get(key+".weight_scale").as<float>(),bias,n,count*n);
    }
    return y;
}
__global__ void amax(const Brain* x,int n,int* maximum){
    float mx=0;for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256)mx=fmaxf(mx,fabsf(float(x[i])));
    __shared__ Reduce::TempStorage scratch;
    float block=Reduce(scratch).Reduce(mx,cuda::maximum<>{});if(!threadIdx.x)atomicMax(maximum,__float_as_int(block));
}
__global__ void pack_fp4(const Brain* x,uint8_t* packed,uint8_t* scales,const float* maximum,int rows,int pad,int k){
    int block=blockIdx.x*256+threadIdx.x,blocks=k/16;
    if(block>=pad*blocks)return;
    int row=block/blocks,b=block%blocks;
    float values[16],mx=0;
    for(int i=0;i<16;++i){values[i]=row<rows?float(x[block*16+i]):0;mx=fmaxf(mx,fabsf(values[i]));}
    float global=fmaxf(float(Brain(*maximum/(448.f*6.f))),1e-12f);
    __nv_fp8_e4m3 sf(fminf(448.f,mx/(6.f*global)));
    int sw=((row/128)*((blocks+3)/4)+b/4)*512+(row%32)*16+((row%128)/32)*4+b%4;
    scales[sw]=sf.__x;float divisor=float(sf)*global;
    for(int i=0;i<8;++i){
        auto hi=__nv_cvt_float_to_fp4(divisor?values[2*i]/divisor:0,__NV_E2M1,cudaRoundNearest);
        auto lo=__nv_cvt_float_to_fp4(divisor?values[2*i+1]/divisor:0,__NV_E2M1,cudaRoundNearest);
        packed[block*8+i]=(hi<<4)|lo;
    }
}
__global__ void scale_fp4(const __nv_bfloat16* acc,Brain* y,const Brain* bias,int n,int count){
    int i=blockIdx.x*256+threadIdx.x;if(i<count)y[i]=__bfloat162float(acc[i])+(bias?float(bias[i%n]):0);
}
struct LtCall {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{},b{},c{};
    cublasLtMatmulPreference_t pref{};
    ~LtCall(){cublasLtMatmulPreferenceDestroy(pref);cublasLtMatrixLayoutDestroy(c);cublasLtMatrixLayoutDestroy(b);cublasLtMatrixLayoutDestroy(a);cublasLtMatmulDescDestroy(op);}
};
static Tensor fp4_linear(Compute& g,DeviceWeights& weights,const Tensor& x,const std::string& key){
    auto& w=weights.file[key+".weight"];int rows=x.rows(),pad=(rows+15)/16*16,k=x.c,n=w.shape.at(0);
    if(w.shape.at(1)*2!=k||k%64||n%16)throw std::runtime_error("invalid NVFP4 shape: "+key);
    Buffer maximum(sizeof(float));GPU(cudaMemsetAsync(maximum.storage.get(),0,4));amax<<<std::min(1024,grid(x.size())),256>>>(x.bf(),x.size(),maximum.as<int>());
    Buffer packed(size_t(pad)*k/2),sf(size_t((pad+127)/128*128)*(k/16)),acc(size_t(n)*pad*2);
    pack_fp4<<<grid(size_t(pad)*k/16),256>>>(x.bf(),packed.as<uint8_t>(),sf.as<uint8_t>(),maximum.as<float>(),rows,pad,k);
    LtCall call;
    GPU(cublasLtMatmulDescCreate(&call.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t transpose=CUBLAS_OP_T;
    GPU(cublasLtMatmulDescSetAttribute(call.op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose)));
    cublasLtMatmulMatrixScale_t mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    for(auto attr:{CUBLASLT_MATMUL_DESC_A_SCALE_MODE,CUBLASLT_MATMUL_DESC_B_SCALE_MODE})GPU(cublasLtMatmulDescSetAttribute(call.op,attr,&mode,sizeof(mode)));
    void* as=weights.get(key+".weight_scale").storage.get();void* bs=sf.storage.get();
    GPU(cublasLtMatmulDescSetAttribute(call.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&as,sizeof(as)));
    GPU(cublasLtMatmulDescSetAttribute(call.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&bs,sizeof(bs)));
    GPU(cublasLtMatrixLayoutCreate(&call.a,CUDA_R_4F_E2M1,k,n,k));
    GPU(cublasLtMatrixLayoutCreate(&call.b,CUDA_R_4F_E2M1,k,pad,k));
    GPU(cublasLtMatrixLayoutCreate(&call.c,CUDA_R_16BF,n,pad,n));
    GPU(cublasLtMatmulPreferenceCreate(&call.pref));
    GPU(cublasLtMatmulPreferenceSetAttribute(call.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&g.scratch,sizeof(g.scratch)));
    int count=0;cublasLtMatmulHeuristicResult_t result{};
    GPU(cublasLtMatmulAlgoGetHeuristic(g.lt,call.op,call.a,call.b,call.c,call.c,call.pref,1,&result,&count));
    if(!count)throw std::runtime_error("no NVFP4 cuBLASLt algorithm: "+key);
    float max_value,sw,zero=0;
    GPU(cudaMemcpy(&max_value,maximum.storage.get(),4,cudaMemcpyDeviceToHost));
    std::memcpy(&sw,weights.file[key+".weight_scale_2"].bytes.data(),4);
    float alpha=float(Brain(max_value/(448.f*6.f)))*sw;
    GPU(cublasLtMatmul(g.lt,call.op,&alpha,weights.get(key+".weight").storage.get(),call.a,packed.storage.get(),call.b,&zero,
        acc.storage.get(),call.c,acc.storage.get(),call.c,&result.algo,g.work.storage.get(),g.scratch,0));
    Tensor y(x.t,x.h,x.w,n);
    const Brain* bias=weights.file.contains(key+".bias")?weights.get(key+".bias").as<Brain>():nullptr;
    scale_fp4<<<grid(y.size()),256>>>(acc.as<__nv_bfloat16>(),y.bf(),bias,n,y.size());
    return y;
}
Tensor projection(Compute& g,DeviceWeights& weights,const Tensor& x,const std::string& key){
    auto& type=weights.file[key+".weight"].dtype;
    if(type=="I8")return int8_linear(g,weights,x,key);
    if(type=="U8")return fp4_linear(g,weights,x,key);
    return linear(g,weights,x,key);
}
