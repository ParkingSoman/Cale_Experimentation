// One removal, one new inverse, one updated set of inherited writes.
// Rows of U and B are target columns transposed for contiguous access.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <thread>
#include <vector>
#include <atomic>
#include <cstdint>

static void path(int n, float *h, float *u, float *b, float *w, const float *r,
                 int *order, float *cost, float *initial, float *steps) {
    std::vector<int> id(n);
    std::iota(id.begin(), id.end(), 0);
    std::vector<float> scratch(4*n);
    float *f=scratch.data(), *v=f+n, *t=v+n, *y=t+n;
    for(int s=0;s<n;s++) {
        int m=n-s, k=m-1, pick=0;
        float best=3.4e38f;
        for(int j=0;j<m;j++){
            const int row=j*n;
            float scale=b[row+j]/h[row+j];
            float paid=0;
            #pragma clang loop vectorize(enable)
            for(int i=0;i<m;i++) {
                float q=b[row+i]-scale*h[row+i];
                paid += q*(u[row+i]+0.15f*q);
            }
            float score=std::max(0.f,r[id[j]]-paid)*std::max(0.f,w[row+j]);
            if(s==0) initial[j]=score;
            if(score<best || (score==best && id[j]<id[pick])) {best=score;pick=j;}
        }
        cost[s]=best;
        order[s]=id[pick];
        if(!k) break;
        if(pick!=k){
            for(float *a:{h,u,b,w}){
                for(int i=0;i<m;i++) std::swap(a[pick*n+i],a[k*n+i]);
                for(int i=0;i<m;i++) std::swap(a[i*n+pick],a[i*n+k]);
            }
            std::swap(id[pick],id[k]);
        }
        float inv=1.f/h[k*n+k], ratio=b[k*n+k]*inv;
        for(int i=0;i<k;i++){
            f[i]=b[k*n+i]-ratio*h[k*n+i];
            steps[s*n+id[i]]=f[i];
            v[i]=h[k*n+i]*inv;
            t[i]=w[k*n+i];
            y[i]=t[i]+w[k*n+k]*f[i];
        }
        for(int j=0;j<k;j++){
            const int row=j*n;
            const float a=h[row+k], c=b[row+k], p=f[j], q=t[j];
            #pragma clang loop vectorize(enable)
            for(int i=0;i<k;i++){
                h[row+i] -= a*v[i];
                b[row+i] -= c*v[i];
                w[row+i] += p*y[i]+q*f[i];
            }
        }
    }
}

extern "C" void eliminate(int n,int count,int threads,float *h,float *u,float *b,
    float *w,float *r,int *order,float *cost,float *initial,float *steps) {
    std::atomic<int> counter(0);
    auto work=[&](){
        for(;;) {
            int j=counter++;
            if(j>=count) return;
            int a=j*n,d=a*n;
            path(n,h+d,u+d,b+d,w+d,r+a,order+a,cost+a,initial+a,steps+d);
        }
    };
    std::vector<std::thread> group;
    for(int i=1;i<std::min(count,threads);i++) group.emplace_back(work);
    work();
    for(auto &t:group)t.join();
}
