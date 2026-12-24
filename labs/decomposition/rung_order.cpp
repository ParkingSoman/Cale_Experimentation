// Specialization of tree_single.cpp. The regularized prediction loss on the
// live family is 1 / H[j,j] - lambda. H = inverse(X'X + lambda I).
// Store only the upper triangle for each symmetric update.
#include <cmath>
#include <algorithm>
#include <numeric>
#include <vector>
#include <thread>
#include <atomic>
#include <limits>

static int order(int n, double* h, double* w, double lambda, const double* value,
                 int* ids, double* prices) {
    std::vector<int> live(n);
    std::iota(live.begin(),live.end(),0);
    std::vector<double> f(n), t(n);
    for (int m=n;m>0;--m) {
        int pick=-1;
        double best=std::numeric_limits<double>::infinity();
        for(int a=0;a<m;++a){
            int i=a;
            double d=h[i*n+i];
            if (!(d>0) || !(value[live[i]]>=1)) return 1;
            double res=1/d-lambda;
            if(res < -1e-7*lambda) return 2;
            double loss=std::max(0.,res)*std::max(0.,w[i*n+i])*value[live[i]];
            if(!std::isfinite(loss)) return 3;
            if(loss<best || (loss==best && pick>=0 && live[i]<live[pick])){best=loss;pick=i;}
        }
        ids[n-m]=live[pick];prices[n-m]=best;
        if(m==1) break;
        // Swap the pivot with the trailing row/column in upper storage.
        std::swap(live[pick],live[m-1]);
        if (pick!=m-1) {
            for (double* a:{h,w}) {
                for(int i=0;i<pick;++i)std::swap(a[i*n+pick],a[i*n+m-1]);
                for(int i=pick+1;i<m-1;++i)std::swap(a[pick*n+i],a[i*n+m-1]);
                std::swap(a[pick*n+pick],a[(m-1)*n+m-1]);
            }
        }
        pick=m-1;
        double scale=1/h[pick*n+pick],norm=w[pick*n+pick];
        for(int i=0;i<pick;++i){
            int k=std::min(i,pick)*n+std::max(i,pick);
            f[i]=-h[k]*scale;
            t[i]=w[k]+0.5*norm*f[i];
        }
        for(int a=0;a<m-1;++a){
            int i=a;
            double c=f[i]/scale;
            #pragma clang loop vectorize(enable)
            for(int j=a;j<m-1;++j){
                h[i*n+j]-=c*f[j];
                w[i*n+j]+=f[i]*t[j]+t[i]*f[j];
            }
        }
    }
    return 0;
}
extern "C" int rung_order(int n,int count,double* h,double* w,const double* lambda,
                          const double* v,int* ids,double* costs){
    std::atomic<int> next(0),error(0);
    auto work=[&](){
        while(!error){
            int i=next++;
            if(i>=count) break;
            int p=i*n;
            int ret=order(n,h+p*n,w+p*n,lambda[i],v+p,ids+p,costs+p);
            if(ret) error=ret;
        }
    };
    std::vector<std::thread> pool;
    for(int j=1;j<std::min(count,5);j++)pool.emplace_back(work);
    work();
    for(auto& thread:pool)thread.join();
    return error;
}
