#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>
#include <cstring>
#include <algorithm>

struct Plan {
    cublasLtHandle_t h=nullptr;
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
    cublasLtMatmulPreference_t pref=nullptr;
    std::vector<cublasLtMatmulAlgo_t> algos;
    size_t budget=0;
    ~Plan(){if(pref)cublasLtMatmulPreferenceDestroy(pref);if(c)cublasLtMatrixLayoutDestroy(c);if(b)cublasLtMatrixLayoutDestroy(b);if(a)cublasLtMatrixLayoutDestroy(a);if(op)cublasLtMatmulDescDestroy(op);if(h)cublasLtDestroy(h);}
};
static thread_local std::string err;
static void ck(cublasStatus_t s){if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLASLt status "+std::to_string(int(s)));}
extern "C" {
const char* hs_error(){return err.c_str();}
size_t hs_version(){return cublasLtGetVersion();}
void* hs_create(int m,int n,int k,size_t budget,int count,int bf16){
    try {
        auto p=std::make_unique<Plan>();p->budget=budget;
        ck(cublasLtCreate(&p->h));
        ck(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t t=CUBLAS_OP_T,nn=CUBLAS_OP_N;
        ck(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
        ck(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSB,&nn,sizeof(nn)));
        // Row-major W[n,k], X[m,k], Y[m,n] viewed as column-major W^T, X^T, Y^T.
        auto dtype=bf16 ? CUDA_R_16BF : CUDA_R_16F;
        ck(cublasLtMatrixLayoutCreate(&p->a,dtype,k,n,k));
        ck(cublasLtMatrixLayoutCreate(&p->b,dtype,k,m,k));
        ck(cublasLtMatrixLayoutCreate(&p->c,dtype,n,m,n));
        ck(cublasLtMatmulPreferenceCreate(&p->pref));
        ck(cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&budget,sizeof(budget)));
        if(count>0){
            std::vector<cublasLtMatmulHeuristicResult_t> r(count);int got=0;
            ck(cublasLtMatmulAlgoGetHeuristic(p->h,p->op,p->a,p->b,p->c,p->c,p->pref,count,r.data(),&got));
            for(int i=0;i<got;i++)if(r[i].state==CUBLAS_STATUS_SUCCESS)p->algos.push_back(r[i].algo);
        }
        return p.release();
    }catch(const std::exception& e){err=e.what();return nullptr;}
}
void hs_destroy(Plan* p){delete p;}
int hs_count(Plan* p){return int(p->algos.size());}
size_t hs_blob_size(){return sizeof(cublasLtMatmulAlgo_t);}
int hs_blob(Plan* p,int i,void* out,size_t size){
    if(i<0||i>=hs_count(p)||size!=sizeof(cublasLtMatmulAlgo_t))return -1;
    std::memcpy(out,&p->algos[i],size);return 0;
}
// cuBLASLt documents serializing the complete opaque algo for reuse with
// the same cuBLAS version. Do not depend on heuristic result ordering.
int hs_import_blob(Plan* p,const void* data,size_t size,size_t version){
    if(!p||!data||size!=sizeof(cublasLtMatmulAlgo_t)||version!=cublasLtGetVersion())return -1;
    try {
        cublasLtMatmulAlgo_t algo{};
        std::memcpy(&algo,data,size);
        cublasLtMatmulHeuristicResult_t r{};
        auto s=cublasLtMatmulAlgoCheck(p->h,p->op,p->a,p->b,p->c,p->c,&algo,&r);
        if(s!=CUBLAS_STATUS_SUCCESS||r.state!=CUBLAS_STATUS_SUCCESS||r.workspaceSize>p->budget)return -2;
        p->algos.push_back(algo);
        return int(p->algos.size())-1;
    }catch(const std::exception& e){err=e.what();return -3;}
}
int hs_attr(Plan* p,int i,int attr){
    if(i<0||i>=hs_count(p))return -1;
    cublasLtMatmulAlgoConfigAttributes_t at[] = {CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
    if(attr<0||attr>=7)return -1;
    int32_t val=-1;size_t written=0;
    if(cublasLtMatmulAlgoConfigGetAttribute(&p->algos[i],at[attr],&val,sizeof(val),&written)!=CUBLAS_STATUS_SUCCESS||written!=sizeof(val))return -1;
    return val;
}
// Exact opaque descriptor reuse, no reconstruction from algorithm ID.
int hs_check(Plan* dst,Plan* src,int i,size_t* needed){
    if(i<0||i>=hs_count(src))return -1;
    cublasLtMatmulHeuristicResult_t r{};
    auto s=cublasLtMatmulAlgoCheck(dst->h,dst->op,dst->a,dst->b,dst->c,dst->c,&src->algos[i],&r);
    if(s!=CUBLAS_STATUS_SUCCESS)return int(s);
    if(r.state!=CUBLAS_STATUS_SUCCESS)return int(r.state);
    *needed=r.workspaceSize;
    return r.workspaceSize>dst->budget?-2:0;
}
int hs_run(Plan* dst,Plan* src,int i,const void* w,const void* x,void* y,void* work,size_t bytes,void* stream){
    if(i<0||i>=hs_count(src))return -1;
    float alpha=1.f,beta=0.f;
    return int(cublasLtMatmul(dst->h,dst->op,&alpha,w,dst->a,x,dst->b,&beta,y,dst->c,y,dst->c,&src->algos[i],work,bytes,reinterpret_cast<cudaStream_t>(stream)));
}
}
