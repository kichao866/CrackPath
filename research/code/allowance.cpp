// Included after the unchanged Near definition in inspection.cpp by allowance_build.py.
// Partition whole components of A OR M by possible anchors and variable support.
#include <numeric>
#include <tuple>
struct UnionFind {
    vector<int> parent;
    explicit UnionFind(int n):parent(n){iota(parent.begin(),parent.end(),0);}
    int root(int x){while(parent[x]!=x){parent[x]=parent[parent[x]];x=parent[x];}return x;}
    void join(int x,int y){if(x&&y){x=root(x);y=root(y);parent[max(x,y)]=min(x,y);}}
};
struct Neigh {
    int r,c;
    bool support;
};
void combine(UnionFind& uf,const vector<Neigh>& offsets,int h,int w,const int* labs,
             const U8* a,const U8* m,int i,int j) {
    struct Entry{int id,left,right,flags;};
    Entry touched[49];
    int size=0,bound=64,rank=0;
    bool fixed=false;
    for(auto e:offsets){
        ++rank;
        int y=i+e.r,x=j+e.c;
        if(unsigned(y)>=unsigned(h)||unsigned(x)>=unsigned(w))continue;
        int pos=y*w+x,q=labs[pos];
        if(!q)continue;
        int t=0;while(t<size&&touched[t].id!=q)++t;
        if(t==size)touched[size++]={q,64,64,0};
        Entry& f=touched[t];
        if(a[pos])f.left=min(f.left,rank);
        if(m[pos])f.right=min(f.right,rank);
        bound=min(bound,max(f.left,f.right));
        if(e.support){f.flags|=a[pos]|(int(m[pos])<<1);fixed|=f.flags==3;}
    }
    if(size<2)return;
    int leader=0,cover=0;
    for(int j=0;j<size;++j){
        auto e=touched[j];
        if(min(e.left,e.right)<=bound){uf.join(leader,e.id);leader=e.id;}
        if(!fixed&&e.flags){uf.join(cover,e.id);cover=e.id;}
    }
}
// In component v of X, a pair is lost iff it has no common nonzero label under Y.
void conflicts(const Near& x,const Near& y,const int* zone,const vector<U8>& loc,int n,vector<rows>& graph){
    auto a=x.tag.ptr<int>(),b=y.tag.ptr<int>();
    int count=x.components;
    vector<int> group(count),colours(size_t(count)*n,-2);
    rows occupied(count);
    for(size_t p=0;p<loc.size();++p){
        int v=a[p];if(!v)continue;
        if(zone[p])group[v]=zone[p];
        int g=loc[p];
        int& z=colours[size_t(v)*n+g];
        if(z==-2){z=b[p];occupied[v]|=bits(1)<<g;}
        else if(!z||z!=b[p])z=-1;
    }
    for(int v=1;v<count;++v){
        int k=group[v];if(!k)continue;
        auto& out=graph[k-1];
        auto values=colours.data()+size_t(v)*n;
        for(bits l=occupied[v];l;l&=l-1){
            int i=__builtin_ctzll(l);
            if(values[i]==-1)out[i]|=bits(1)<<i;
            for(bits other=l&(l-1);other;other&=other-1){
                int j=__builtin_ctzll(other);
                if(values[i]<=0||values[i]!=values[j]){out[i]|=bits(1)<<j;out[j]|=bits(1)<<i;}
            }
        }
    }
}
py::tuple zones(grid left,grid right,int nr,int nc){
    if(left.ndim()!=2||right.ndim()!=2||left.shape(0)!=right.shape(0)||left.shape(1)!=right.shape(1)
       ||nr<1||nc<1||nr>64||nc>64||nr*nc>64||left.size()<1||left.size()>16777216)
        throw invalid_argument("two equal grids of at most 16,777,216 pixels and 1..64 blocks required");
    int h=left.shape(0),w=left.shape(1),n=nr*nc;
    const auto a=left.data(),b=right.data();
    cv::Mat original(h,w,CV_8U,const_cast<U8*>(a)),target(h,w,CV_8U,const_cast<U8*>(b));
    cv::Mat disc=cv::Mat::zeros(9,9,CV_8U);
    auto el=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
    vector<Neigh> offsets;
    for(int i=-4;i<=4;i++)for(int j=-4;j<=4;j++)if(i*i+j*j<=16){
        disc.at<U8>(i+4,j+4)=1;
        offsets.push_back({i,j,abs(i)<=2&&abs(j)<=2&&el.at<U8>(i+2,j+2)!=0});
    }
    stable_sort(offsets.begin(),offsets.end(),[](Neigh x,Neigh y){return x.r*x.r+x.c*x.c<y.r*y.r+y.c*y.c;});
    Near before(original,disc,el),after(target,disc,el);
    cv::Mat unionMask,label,diff,halo;
    cv::bitwise_or(original,target,unionMask);
    int count=cv::connectedComponents(unionMask,label,8,CV_32S);
    auto labs=label.ptr<int>();
    cv::bitwise_xor(original,target,diff);cv::dilate(diff,halo,disc);
    const U8* active=halo.ptr<U8>();
    UnionFind uf(count);
    for(int p=0;p<h*w;p++)if(active[p]&&!(a[p]&&b[p]))combine(uf,offsets,h,w,labs,a,b,p/w,p%w);
    vector<int> num(count,0),weights;
    for(int p=0;p<h*w;++p)if(a[p]!=b[p]){
        int r=uf.root(labs[p]);if(!num[r]){weights.push_back(0);num[r]=int(weights.size());}
        ++weights[num[r]-1];
    }
    py::array_t<int> info({h,w});auto zone=info.mutable_data();
    vector<U8> loc(h*w);
    for(int p=0;p<h*w;++p){
        zone[p]=num[uf.root(labs[p])];
        loc[p]=(int64_t(p/w)*nr/h)*nc+int64_t(p%w)*nc/w;
    }
    // Component-to-zone lookup uses foreground sites only. Pass the original
    // connected-component label at foreground, never a neighbouring donor.
    // For a site on U that is not in X, its nearest tag may be in another zone.
    vector<rows> graph(weights.size(),rows(n));rows loss(weights.size());
    vector<int> owners(h*w);
    for(int p=0;p<h*w;++p)owners[p]=a[p]?zone[p]:0;
    conflicts(before,after,owners.data(),loc,n,graph);
    for(int p=0;p<h*w;++p)owners[p]=b[p]?zone[p]:0;
    conflicts(after,before,owners.data(),loc,n,graph);
    auto cov=before.covered.ptr<U8>(),next=after.covered.ptr<U8>();
    for(int p=0;p<h*w;++p)if(cov[p]&&!next[p]){
        int group=0;
        for(auto z:offsets)if(z.support){
            int i=p/w+z.r,j=p%w+z.c;
            if(unsigned(i)>=unsigned(h)||unsigned(j)>=unsigned(w))continue;
            int q=i*w+j;
            if(!a[q])continue;
            if(!zone[q]||(group&&zone[q]!=group))throw runtime_error("invalid coverage assignment");
            group=zone[q];
        }
        if(!group)throw runtime_error("no supplier of lost support");
        loss[group-1]|=bits(1)<<loc[p];
    }
    for(int p=0;p<h*w;++p)if(a[p]==b[p])zone[p]=0;
    return py::make_tuple(info,weights,graph,loss);
}
PYBIND11_MODULE(_allowance,m){m.def("zones",&zones);}
