// Exact threshold integrals of discrete route decisions on a finite image.
// Track changes in nearest matches as well as component mergers. Eligibility
// for positive routes is a monotone order statistic, unlike endpoint agreement.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
using namespace std;
using Grid=py::array_t<float,py::array::c_style|py::array::forcecast>;
using Points=vector<vector<int>>;
using Event=array<int,3>;   // route, row-major pixel, change in correctness of link indicator
using U=uint64_t;
void require(bool ok,const char* why){if(!ok)throw invalid_argument(why);}
struct DSU {
    vector<int> up,size;
    vector<U> live;
    DSU(int n):up(n,-1),size(n,1),live(n,0){}
    inline int root(int p){
        while(p!=up[p]){up[p]=up[up[p]];p=up[p];}
        return p;
    }
    inline bool merge(int p,int q){
        if(up[q]<0)return false;
        p=root(p);q=root(q);
        if(p==q)return false;
        if(size[p]<size[q])swap(p,q);
        bool touch=live[p]&&live[q];
        up[q]=p;size[p]+=size[q];live[p]|=live[q];live[q]=0;
        return touch;
    }
};
vector<int> descending(const float* f,int n){
    // Stable radix sort of nonnegative IEEE-754 scores. Ties keep row-major order.
    static_assert(sizeof(float)==4&&numeric_limits<float>::is_iec559);
    vector<int> rank(n),temp(n),pos(65536);
    vector<uint32_t> key(n);
    for(int i=0;i<n;++i){
        float x=f[i];
        require(isfinite(x)&&x>=0.f,"expected finite nonnegative scores");
        if(x==0.f)x=0.f;
        memcpy(&key[i],&x,sizeof(x));
        key[i]=~key[i];rank[i]=i;
    }
    for(int shift:{0,16}){
        fill(pos.begin(),pos.end(),0);
        for(auto a:key)++pos[(a>>shift)&65535];
        int s=0;
        for(int& x:pos){int c=x;x=s;s+=c;}
        for(int i:rank)temp[pos[(key[i]>>shift)&65535]++]=i;
        rank.swap(temp);
    }
    return rank;
}
vector<Event> sweep(Grid score,const Points& paths,int positive,int radius){
    require(score.ndim()==2&&score.size()>0&&score.size()<=16777216,"bad image size");
    require(radius==0||radius==4,"expected radius 0 or 4");
    int h=score.shape(0),w=score.shape(1),n=h*w,m=paths.size();
    require(positive>=0&&positive<=m&&m<=64,"bad path counts");
    vector<Event> out;
    if(m==0)return out;
    py::gil_scoped_release release;
    vector<int> order=descending(score.data(),n),rank(n);
    for(int i=0;i<n;++i)rank[order[i]]=i;
    vector<int> point;
    auto add=[&](int v){
        auto it=find(point.begin(),point.end(),v);
        if(it==point.end()){point.push_back(v);return int(point.size())-1;}
        return int(it-point.begin());
    };
    auto ellipse=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
    vector<pair<int,int>> kernel;
    for(int r=-2;r<=2;++r)for(int c=-2;c<=2;++c)if(ellipse.at<unsigned char>(r+2,c+2))kernel.emplace_back(r,c);
    vector<int> left(m),right(m),coverage(m,0);
    vector<unsigned char> active(n,0);
    int horizon=0;
    for(int j=0;j<m;j++){
        const auto& seq=paths[j];int size=seq.size();
        require(size>=2&&seq.front()!=seq.back(),"each route must have distinct anchors");
        for(int v:seq)require(v>=0&&v<n,"invalid location");
        left[j]=add(seq.front());right[j]=add(seq.back());
        if(j>=positive)continue;
        vector<int> reach(size);
        for(int u=0;u<size;u++){
            int y=seq[u]/w,x=seq[u]%w,best=n;
            for(auto [dy,dx]:kernel){
                int i=y+dy,k=x+dx;
                if(unsigned(i)<unsigned(h)&&unsigned(k)<unsigned(w))best=min(best,rank[i*w+k]);
            }
            reach[u]=best;
        }
        int count=1;
        // Match the deployed test, including floating-point treatment of exact 70% ties.
        while(1.-double(size-count)/double(size)<.70)++count;
        nth_element(reach.begin(),reach.begin()+count-1,reach.end());
        coverage[j]=reach[count-1];active[coverage[j]]=1;
        horizon=max(horizon,coverage[j]);
    }
    int k=point.size();require(k<=64,"too many distinct anchors");
    vector<pair<int,int>> updates;
    for(int j=0;j<k;j++){
        int y=point[j]/w,x=point[j]%w,first=n;
        horizon=max(horizon,rank[point[j]]);
        vector<array<int,2>> near;
        for(int i=max(0,y-radius);i<min(h,y+radius+1);i++){
            for(int c=max(0,x-radius);c<min(w,x+radius+1);c++){
                int d=(i-y)*(i-y)+(c-x)*(c-x);
                if(d<=radius*radius)near.push_back({d,i*w+c});
            }
        }
        sort(near.begin(),near.end());
        // A site ever wins iff it appears before every point preferred to it.
        for(auto item:near)if(rank[item[1]]<first){
            first=rank[item[1]];updates.emplace_back(first,j);
        }
    }
    sort(updates.begin(),updates.end());
    vector<int> site(k,-1),state(m,0),labels(k);
    int connected=0;size_t next=0;
    DSU ds(n);
    for(int t=0;t<n;++t){
        int p=order[t],x=p%w;
        bool touched=active[t];
        ds.up[p]=p;
        int begin=x? -1:0,end=x+1<w?1:0;
        if(x)touched|=ds.merge(p,p-1);
        if(x+1<w)touched|=ds.merge(p,p+1);
        for(int c=begin;c<=end;c++){
            if(p>=w)touched|=ds.merge(p,p-w+c);
            if(p<n-w)touched|=ds.merge(p,p+w+c);
        }
        while(next<updates.size()&&updates[next].first==t){
            int j=updates[next++].second;
            U b=U(1)<<j;
            if(site[j]>=0)ds.live[ds.root(site[j])]&=~b;
            ds.live[ds.root(p)]|=b;
            site[j]=p;touched=true;
        }
        if(touched){
            for(int j=0;j<k;++j)labels[j]=site[j]<0?-1:ds.root(site[j]);
            for(int j=0;j<m;++j){
                int a=labels[left[j]],b=labels[right[j]];
                int good=t>=coverage[j]&&a>=0&&a==b;
                if(state[j]!=good){
                    out.push_back({j,p,good-state[j]});
                    connected+=good-state[j];state[j]=good;
                }
            }
        }
        // After every exact anchor is active and all coverage requirements pass,
        // simultaneous linkage cannot be lost during subsequent insertions.
        if(t>=horizon&&connected==m)break;
    }
    if(connected!=m)throw runtime_error("an all-positive grid must link every pair");
    return out;
}
PYBIND11_MODULE(_integral,m){
    m.def("sweep",&sweep,py::arg("scores"),py::arg("routes"),py::arg("n_positive"),py::arg("radius")=4);
}
