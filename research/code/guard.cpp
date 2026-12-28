// Discrete additive extension with component and nearest-match invariants.
// A forced owner is an identity constraint. It is never an edge in the pixel graph.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <limits>
#include <stdexcept>
namespace py=pybind11;
namespace {
using namespace std;
using byte_t=uint8_t;
using Image=py::array_t<byte_t,py::array::c_style|py::array::forcecast>;
constexpr int R=4;
void require(bool good,const char* message){if(!good)throw invalid_argument(message);}
struct Rectangle{
    int h,w,n;
    explicit Rectangle(const Image& a){
        require(a.ndim()==2 && a.size()>0 && a.size()<numeric_limits<int>::max()/3,"invalid dimensions");
        h=a.shape(0);w=a.shape(1);n=h*w;
    }
    void check(const Image& a)const{
        require(a.ndim()==2 && a.shape(0)==h && a.shape(1)==w,"mismatched images");
    }
    template<class F> void disk(int i,F&& visit)const{
        int y=i/w,x=i%w;
        for(int yy=max(y-R,0);yy<=min(h-1,y+R);++yy)
          for(int xx=max(x-R,0);xx<=min(w-1,x+R);++xx){
            int d=(yy-y)*(yy-y)+(xx-x)*(xx-x);
            if(d<=R*R)visit(yy*w+xx,d);
          }
    }
    template<class F> void neighbors(int i,F&& visit)const{
        int y=i/w,x=i%w;
        for(int yy=max(y-1,0);yy<=min(h-1,y+1);++yy)
          for(int xx=max(x-1,0);xx<=min(w-1,x+1);++xx){
            int j=yy*w+xx;
            if(i!=j)visit(j);
          }
    }
    int label(const byte_t *mask,cv::Mat& cc)const{
        cv::Mat m(h,w,CV_8U,const_cast<byte_t*>(mask));
        return cv::connectedComponents(m,cc,8,CV_32S);
    }
};
struct UnionFind{
    vector<int> p,owner;
    vector<byte_t> attached;
    UnionFind(int labels,int candidates):p(labels+candidates),owner(p.size(),0),attached(p.size(),0){
        iota(p.begin(),p.end(),0);
        for(int i=1;i<labels;++i){owner[i]=i;attached[i]=1;}
    }
    int find(int a){while(p[a]!=a){p[a]=p[p[a]];a=p[a];}return a;}
    // Links may only be made between compatible nonzero owners.
    void link(int a,int b){
        a=find(a);b=find(b);if(a==b)return;
        if(owner[a] && owner[b] && owner[a]!=owner[b])throw logic_error("owner mismatch");
        p[b]=a;owner[a]=max(owner[a],owner[b]);attached[a]|=attached[b];
    }
};
// Mark all extensions touching at least two earlier output components for removal.
void remove_connectors(const Rectangle& dim,const int* labels,byte_t* output,const vector<int>& extra){
    vector<byte_t> m(dim.n,0);for(int v:extra)m[v]=1;
    cv::Mat labs;
    int count=dim.label(m.data(),labs);
    vector<int> owners(count,0);const int* index=labs.ptr<int>();
    for(int v:extra)dim.neighbors(v,[&](int site){
        int k=labels[site];int& a=owners[index[v]];
        if(k && a!=k)a=(a==0?k:-1);
    });
    for(int v:extra)if(owners[index[v]]>=0)output[v]=1;
}
int rule_id(const string& mode){
    if(mode=="drop")return 0;
    if(mode=="forest")return 1;
    if(mode=="guard")return 2;
    if(mode=="fixed")return 3;
    throw invalid_argument("mode must be drop, forest, guard or fixed");
}
void solve(const Rectangle& dim,const byte_t* base,const byte_t* proposed,const byte_t* p,const byte_t* q,int rule,byte_t* output){
    vector<int> extra;
    for(int i=0;i<dim.n;i++){
        require(base[i]<=proposed[i] && proposed[i]<=1,"expected two nested binary masks");
        output[i]=base[i];
        if(proposed[i] && !base[i])extra.push_back(i);
    }
    if(extra.empty())return;
    cv::Mat cc;
    const int nc=dim.label(base,cc);
    auto labels=cc.ptr<int>();
    if(rule==0){remove_connectors(dim,labels,output,extra);return;}
    sort(extra.begin(),extra.end(),[&](int a,int b){
        return q[a]!=q[b]?q[a]>q[b]:p[a]!=p[b]?p[a]>p[b]:a<b;
    });
    vector<int> nearest;
    vector<byte_t> distance;
    if(rule>=2){
        nearest.assign(dim.n,-1);
        distance.assign(dim.n,255);
        for(int v=0;v<dim.n;++v)if(base[v])dim.disk(v,[&](int i,int d){
            // Raster-order traversal chooses the lower linear index for distance ties.
            if(d<distance[i]){distance[i]=d;nearest[i]=v;}
        });
    }
    UnionFind uf(nc,int(extra.size()));
    for(int k=0;k<int(extra.size());k++){
        int v=extra[k],id=nc+k,forced=0;bool ok=true;
        auto require_owner=[&](int c){
            if(c!=0){if(forced!=0 && forced!=c)ok=false;forced=c;}
        };
        if(rule>=2)dim.disk(v,[&](int site,int d){
            int a=nearest[site];
            if(a<0){if(rule==3)ok=false;}
            else if(d<distance[site] || (d==distance[site] && v<a))require_owner(labels[a]);
        });
        if(!ok)continue;
        array<int,8> nearby;int count=0;
        dim.neighbors(v,[&](int j){
            int i=labels[j];
            if(i>0){
                int a=uf.find(i);nearby[count++]=a;require_owner(uf.owner[a]);
            }
        });
        if(!ok)continue;
        uf.owner[id]=forced;
        for(int j=0;j<count;j++)uf.link(id,nearby[j]);
        labels[v]=id;
    }
    for(int v:extra)if(labels[v]){
        int root=uf.find(labels[v]);
        // An identity-constrained island without a real path to its required owner is unsafe.
        if(uf.owner[root]==0 || uf.attached[root])output[v]=1;
    }
}
Image extend_mask(Image base,Image proposal,Image p,Image q,const string& mode){
    Rectangle dim(base);dim.check(proposal);dim.check(p);dim.check(q);
    int rule=rule_id(mode);Image result({dim.h,dim.w});
    auto dst=result.mutable_data();
    {
        py::gil_scoped_release release;
        solve(dim,base.data(),proposal.data(),p.data(),q.data(),rule,dst);
    }
    return result;
}
// Separate verification: label the finished binary image afresh, map actual components back
// to their origins and compare the nearest owner at every affected pixel in the whole grid.
array<int,4> verify(Image base,Image out,const string& mode){
    Rectangle dim(base);dim.check(out);
    int rule=rule_id(mode);
    py::gil_scoped_release release;
    auto a=base.data(),b=out.data();
    cv::Mat src,dst;
    int n0=dim.label(a,src),n1=dim.label(b,dst);
    auto x=src.ptr<int>(),y=dst.ptr<int>();
    vector<int> parent(n1,0);
    vector<byte_t> affected(dim.n,0);
    for(int j=0;j<dim.n;++j){
        require(a[j]<=b[j] && b[j]<=1,"non-additive or non-binary result");
        if(a[j]){
            int& ancestor=parent[y[j]];
            require(!ancestor || ancestor==x[j],"merged input components");ancestor=x[j];
        }else if(b[j] && rule>=2){
            dim.disk(j,[&](int i,int){affected[i]=1;});
        }
    }
    int kept=0,new_reach=0;
    for(int j=0;j<dim.n;j++)if(affected[j]){
        int d0=R*R+1,d1=d0,old=0,now=0;
        dim.disk(j,[&](int v,int d){
            if(x[v] && d<d0){old=x[v];d0=d;}
            if(y[v] && d<d1){now=y[v];d1=d;}
        });
        if(old){
            require(now && parent[now]==old,"matched endpoint changed owner");kept++;
        }else{
            require(now!=0 && rule!=3,"previously unmatched site is now reachable");new_reach++;
        }
    }
    return {n0-1,n1-1,kept,new_reach};
}
}
PYBIND11_MODULE(_guard,m){
    m.def("apply",&extend_mask);
    m.def("verify",&verify);
}
