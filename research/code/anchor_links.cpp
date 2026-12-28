// Counterfactual connectivity between fixed foreground anchors, independent of labels.
// The output for bits A describes only observed components, not true crack paths.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <unordered_map>
#include <set>
namespace py=pybind11;
using namespace std;
using u8=uint8_t;
template<class T> using Arr=py::array_t<T,py::array::c_style|py::array::forcecast>;
struct DSU {
    vector<int> p;
    DSU(int n):p(n){iota(p.begin(),p.end(),0);}
    int get(int a){while(p[a]!=a){p[a]=p[p[a]];a=p[a];}return a;}
    void link(int a,int b){p[get(a)]=get(b);}
};
struct Part {
    vector<int> lab;
    int components=0,clusters=0,largest=0;
    double energy=0.,sq=0.,con=0.;
};
struct Mass {
    double m=0.,num=0.;
    void add(double w){m+=w;num+=1.;}
};
void test(bool ok){if(!ok)throw runtime_error("invalid component input");}
Arr<float> signatures(Arr<u8> before,Arr<int> regions,Arr<int> acts,int n){
    test(n>=0&&n<=14&&before.ndim()==2&&regions.ndim()==2&&acts.ndim()==1&&acts.size()>0);
    int H=before.shape(0),W=before.shape(1),N=H*W;
    test(H>1&&W>1&&regions.shape(0)==H&&regions.shape(1)==W&&acts.data()[0]==0);
    const int *R=regions.data();
    const u8 *A=before.data();
    cv::Mat stable(H,W,CV_8U),cc;
    int init=0;
    vector<int> counts(n),kinds(n,-1);
    for(int i=0;i<N;i++){
        test(A[i]<2&&R[i]>=0&&R[i]<=n);
        stable.data[i]=(R[i]==0&&A[i]);
        if(R[i]){
            int k=R[i]-1;
            test(kinds[k]==-1||kinds[k]==A[i]);
            counts[k]++;kinds[k]=A[i];
            if(A[i])init|=1<<k;
        }
    }
    for(int v:counts)test(v>0);
    int K=cv::connectedComponents(stable,cc,8,CV_32S)-1;
    const int *C=cc.ptr<int>();
    counts.resize(n+K);
    set<pair<int,int>> adj;
    for(int i=0;i<N;i++){
        if(C[i])++counts[n+C[i]-1];
        if(!R[i])continue;
        int v=R[i]-1,x=i%W,y=i/W;
        for(int r=max(0,y-1);r<=min(H-1,y+1);r++){
            for(int s=max(0,x-1);s<=min(W-1,x+1);s++){
                int j=r*W+s;
                if(!R[j]&&!C[j])continue;
                int u=C[j]?n+C[j]-1:R[j]-1;
                if(u!=v)adj.emplace(min(u,v),max(u,v));
            }
        }
    }
    vector<int> anchors;
    double mass=0.;
    for(int i=n;i<n+K;++i)if(counts[i]>=4){anchors.push_back(i);mass+=counts[i];}
    auto partition=[&](int active){
        DSU d(n+K);
        auto on=[&](int v){return v>=n||bool(active&(1<<v));};
        for(auto [i,j]:adj)if(on(i)&&on(j))d.link(i,j);
        vector<int> sizes(n+K);
        Part out;
        vector<Mass> m(n+K);
        for(int j=0;j<n+K;++j)if(on(j))sizes[d.get(j)]+=counts[j];
        for(int c:sizes)if(c){
            out.components++;out.largest=max(out.largest,c);
            out.energy+=double(c)*c;
        }
        for(int j:anchors){
            int k=d.get(j);
            out.lab.push_back(k);m[k].add(counts[j]);
        }
        for(auto c:m)if(c.num){
            out.clusters++;out.sq+=c.m*c.m;out.con+=c.num*c.num;
        }
        return out;
    };
    Part base=partition(init);
    int nrows=acts.size();
    Arr<float> result({nrows,12});
    auto z=result.mutable_unchecked<2>();
    for(int i=0;i<nrows;i++){
        int bit=acts.data()[i];
        test(bit>=0&&bit<(1<<n));
        auto here=partition(init^bit);
        unordered_map<int64_t,Mass> cells;
        for(size_t k=0;k<anchors.size();k++){
            int64_t key=int64_t(base.lab[k])*(n+K+1)+here.lab[k];
            cells[key].add(counts[anchors[k]]);
        }
        double sq=0.,con=0.;
        for(auto &kv:cells){
            auto c=kv.second;
            sq+=c.m*c.m;con+=c.num*c.num;
        }
        // Counts of ordered pairs of pixels are symmetric, use unordered pairs.
        double gain=max(0.,.5*(here.sq-sq)),loss=max(0.,.5*(base.sq-sq));
        z(i,0)=log1p(gain);z(i,1)=log1p(loss);
        z(i,2)=log1p(.5*(here.con-con));z(i,3)=log1p(.5*(base.con-con));
        z(i,4)=sqrt(gain)/max(1.,mass);z(i,5)=sqrt(loss)/max(1.,mass);
        z(i,6)=int(cells.size())-here.clusters;
        z(i,7)=int(cells.size())-base.clusters;
        z(i,8)=here.components-base.components;
        z(i,9)=asinh((here.largest-base.largest)/30.);
        z(i,10)=asinh((here.energy-base.energy)/3000.);
        z(i,11)=asinh((here.energy-base.energy)/max(100.,base.energy));
    }
    return result;
}
PYBIND11_MODULE(_anchor_links,m){m.def("signatures",&signatures);}
