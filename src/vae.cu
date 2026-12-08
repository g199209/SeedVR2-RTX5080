#include "vae.cuh"
#include <algorithm>

struct ConvPlan {
    cudnnTensorDescriptor_t input{},output{};
    cudnnConvolutionDescriptor_t conv{};
    cudnnFilterDescriptor_t filter{};
    cudnnConvolutionFwdAlgoPerf_t perf{};
    ConvPlan(Compute& g,const std::array<int,10>& p){
        auto [t,h,w,c,k,kt,ks,st,ss,pad]=p;
        GPU(cudnnCreateTensorDescriptor(&input));GPU(cudnnCreateTensorDescriptor(&output));
        GPU(cudnnCreateConvolutionDescriptor(&conv));GPU(cudnnCreateFilterDescriptor(&filter));
        int dims[]={1,c,t,h,w},wdims[]={k,c,kt,ks,ks};
        GPU(cudnnSetTensorNdDescriptorEx(input,CUDNN_TENSOR_NHWC,CUDNN_DATA_HALF,5,dims));
        GPU(cudnnSetFilterNdDescriptor(filter,CUDNN_DATA_HALF,CUDNN_TENSOR_NHWC,5,wdims));
        int padding[]={0,pad,pad},stride[]={st,ss,ss},dilation[]={1,1,1};
        GPU(cudnnSetConvolutionNdDescriptor(conv,3,padding,stride,dilation,CUDNN_CROSS_CORRELATION,CUDNN_DATA_FLOAT));
        GPU(cudnnSetConvolutionMathType(conv,CUDNN_TENSOR_OP_MATH));
        int outdims[5];
        GPU(cudnnGetConvolutionNdForwardOutputDim(conv,input,filter,5,outdims));
        GPU(cudnnSetTensorNdDescriptorEx(output,CUDNN_TENSOR_NHWC,CUDNN_DATA_HALF,5,outdims));
        cudnnConvolutionFwdAlgoPerf_t candidates[8];int count=0;
        GPU(cudnnGetConvolutionForwardAlgorithm_v7(g.dnn,input,filter,conv,output,8,&count,candidates));
        for(int i=0;i<count;++i)if(candidates[i].status==CUDNN_STATUS_SUCCESS && candidates[i].memory<=g.scratch){
            perf=candidates[i];GPU(cudnnSetConvolutionMathType(conv,perf.mathType));return;
        }
        throw std::runtime_error("no cuDNN forward plan within workspace");
    }
    ~ConvPlan(){cudnnDestroyTensorDescriptor(input);cudnnDestroyTensorDescriptor(output);cudnnDestroyFilterDescriptor(filter);cudnnDestroyConvolutionDescriptor(conv);}
};
Vae::Vae(Compute& g,const Weights& f):gpu(g),weights(f){}
Vae::~Vae()=default;
__global__ void pad_input(half* dst,const half* x,const half* tail,int halo,int t,int h,int w,int c,int extra){
    size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    int ph=h+extra,pw=w+extra;
    if(i>=size_t(t+halo)*ph*pw*c)return;
    int ch=i%c,xx=i/c%pw,yy=i/(size_t(c)*pw)%ph,tt=i/(size_t(c)*pw*ph);
    if(xx==w||yy==h){dst[i]=half(0.f);return;}
    const half* src=tt<halo&&tail?tail:x;
    int frame=tt<halo?(tail?tt:0):tt-halo;
    dst[i]=src[((size_t(frame)*h+yy)*w+xx)*c+ch];
}
Tensor Vae::conv(const Tensor& x,const std::string& key,int st,int ss){
    const auto& dims=weights.file[key+".weight"].shape;
    int out=dims.at(0),kt=dims.at(2),ks=dims.at(3);
    if(x.c!=dims[1])throw std::runtime_error("convolution channel mismatch: "+key);
    bool prev=tails.contains(key);
    int halo=prev?kt-st:kt-1, extra=ss==2, pad=extra?0:ks/2;
    Tensor padded=x;
    if(halo||extra){
        padded=Tensor(x.t+halo,x.h+extra,x.w+extra,x.c);
        pad_input<<<grid(padded.size()),256>>>(padded.data(),x.data(),prev?tails.at(key).data():nullptr,halo,x.t,x.h,x.w,x.c,extra);
    }
    if(kt>st){
        int keep=kt-st;
        // First slice can be a single frame. Replicate its first sample to fill the history.
        Tensor newtail(keep,x.h,x.w,x.c);
        size_t pitch=size_t(x.w)*x.c*2,srcpitch=size_t(padded.w)*x.c*2;
        for(int i=0;i<keep;++i){
            int frame=padded.t-keep+i;
            GPU(cudaMemcpy2DAsync(newtail.data()+size_t(i)*x.h*x.w*x.c,pitch,
                padded.data()+size_t(frame)*padded.h*padded.w*x.c,srcpitch,pitch,x.h,cudaMemcpyDeviceToDevice));
        }
        tails[key]=newtail;
    }
    std::array<int,10> cfg{padded.t,padded.h,padded.w,x.c,out,kt,ks,st,ss,pad};
    auto& plan=plans[cfg]; if(!plan)plan=std::make_unique<ConvPlan>(gpu,cfg);
    Tensor y((padded.t-kt)/st+1,(padded.h+2*pad-ks)/ss+1,(padded.w+2*pad-ks)/ss+1,out);
    const float one=1,zero=0;
    GPU(cudnnConvolutionForward(gpu.dnn,&one,plan->input,padded.data(),plan->filter,weights.filter(key+".weight").storage.get(),
        plan->conv,plan->perf.algo,gpu.work.storage.get(),plan->perf.memory,&zero,plan->output,y.data()));
    bias_add(y,weights.get(key+".bias").as<half>());return y;
}
Tensor Vae::resnet(const Tensor& x,const std::string& key){
    auto a=conv(group_norm(weights,x,key+".norm1",true),key+".conv1");
    auto b=group_norm(weights,a,key+".norm2",true);a={};
    auto y=conv(b,key+".conv2");b={};
    add(y,weights.file.contains(key+".conv_shortcut.weight")?conv(x,key+".conv_shortcut"):x);
    return y;
}
Tensor Vae::mid(const Tensor& x,const std::string& key){
    auto a=resnet(x,key+".resnets.0");auto k=key+".attentions.0";
    auto n=group_norm(weights,a,k+".group_norm",false);
    auto q=linear(gpu,weights,n,k+".to_q"),kv=linear(gpu,weights,n,k+".to_k"),v=linear(gpu,weights,n,k+".to_v");
    Tensor merged(a.t,a.h,a.w,a.c);
    size_t length=size_t(a.h)*a.w*a.c;
    auto frame=[&](const Tensor& s,int i){Tensor view=s;view.t=1;view.buf.storage=std::shared_ptr<void>(s.buf.storage,s.data()+i*length);return view;};
    for(int i=0;i<a.t;++i){
        auto o=attention(gpu,frame(q,i),frame(kv,i),frame(v,i),1);
        GPU(cudaMemcpyAsync(merged.data()+i*length,o.data(),length*2,cudaMemcpyDeviceToDevice));
    }
    add(a,linear(gpu,weights,merged,k+".to_out.0"));return resnet(a,key+".resnets.1");
}
__global__ void slice_channels(half* out,const half* in,int c,int n,float scale){
    int i=blockIdx.x*256+threadIdx.x;if(i<n)out[i]=float(in[(i/16)*c+i%16])*scale;
}
Tensor Vae::encode(const Tensor& pixels,bool first){
    if(first)reset();
    if(pixels.c!=3||pixels.h%8||pixels.w%8||pixels.t%4!=(first?1:0))throw std::runtime_error("invalid encoder slice");
    auto a=conv(pixels,"encoder.conv_in");
    for(int i=0;i<4;++i){
        auto key="encoder.down_blocks."+std::to_string(i);
        for(int j=0;j<2;++j)a=resnet(a,key+".resnets."+std::to_string(j));
        if(i<3)a=conv(a,key+".downsamplers.0.conv",i?2:1,2);
    }
    a=mid(a,"encoder.mid_block");a=group_norm(weights,a,"encoder.conv_norm_out",true);a=conv(a,"encoder.conv_out");
    Tensor out(a.t,a.h,a.w,16);
    slice_channels<<<grid(out.size()),256>>>(out.data(),a.data(),a.c,out.size(),0.9152f);return out;
}
__global__ void shuffle_up(half* out,const half* in,int t,int h,int w,int c,int ratio,bool first){
    size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    if(i>=size_t(t)*h*w*c)return;
    int ch=i%c,x=i/c%w,y=i/(size_t(c)*w)%h,ft=i/(size_t(c)*w*h);
    int adj=ft+(first&&ft>0?ratio-1:0);
    int phase=((y%2)*2+x%2)*ratio+adj%ratio;
    out[i]=in[(((size_t(adj/ratio)*(h/2)+y/2)*(w/2)+x/2)*4*ratio+phase)*c+ch];
}
Tensor Vae::expand(const Tensor& x,const std::string& key,int ratio,bool first){
    Tensor wide=conv(x,key+".upscale_conv");
    Tensor up(x.t*ratio-(first?ratio-1:0),2*x.h,2*x.w,x.c);
    shuffle_up<<<grid(up.size()),256>>>(up.data(),wide.data(),up.t,up.h,up.w,up.c,ratio,first);
    wide={};return conv(up,key+".conv");
}
Tensor Vae::decode(const Tensor& z,bool first){
    if(first)reset();
    if(z.c!=16)throw std::runtime_error("invalid latent channels");
    Tensor a(z.t,z.h,z.w,z.c);
    slice_channels<<<grid(z.size()),256>>>(a.data(),z.data(),16,z.size(),1.f/0.9152f);
    a=conv(a,"decoder.conv_in");a=mid(a,"decoder.mid_block");
    for(int i=0;i<4;++i){
        auto key="decoder.up_blocks."+std::to_string(i);
        for(int j=0;j<3;++j)a=resnet(a,key+".resnets."+std::to_string(j));
        if(i<3)a=expand(a,key+".upsamplers.0",i<2?2:1,first);
    }
    a=group_norm(weights,a,"decoder.conv_norm_out",true);return conv(a,"decoder.conv_out");
}
