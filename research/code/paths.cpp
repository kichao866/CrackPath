/* Sparse skeleton and path evaluation. Unit is one evaluation pixel.
   Python supplies the same Zhang-Suen skeleton for all models. */
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <algorithm>
#include <queue>
#include <tuple>
#include <set>
#include <numeric>
#include <unordered_map>
namespace py=pybind11;
using namespace std;
using u8=uint8_t;
template<class T>using arr=py::array_t<T,py::array::c_style|py::array::forcecast>;
using bytes2=arr<u8>;
using Row=vector<double>;
using Rows=vector<Row>;
constexpr double INF=1e10;
static double safe(double n,double d,double miss=0){return d>0?n/d:miss;}
static double f1(double a,double b){return safe(2*a*b,a+b);}
struct Route{
 int a,b;
 double len;
 vector<int> pixels;
};
struct Skeleton{
 int h,w;
 vector<int> map,v,degree,component,size,controls;
 vector<vector<pair<int,double>>> nbr;
 vector<Route> routes,negative;
 double length=0;
 int leaves=0,branches=0;
 double distance(int a,int b)const{return hypot(a/w-b/w,a%w-b%w);}
 Skeleton(const cv::Mat &s,int cap,int pairs,bool negatives):h(s.rows),w(s.cols),map(s.total(),-1){
    const auto *p=s.ptr<u8>();
    for(int i=0;i<h*w;i++)if(p[i]){map[i]=v.size();v.push_back(i);}
    int n=v.size();
    nbr.resize(n);degree.resize(n);component.assign(n,-1);
    for(int j=0;j<n;j++){
        int i=v[j],x=i%w,y=i/w;
        for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++){
            if((a==0&&b==0)||x+b<0||x+b>=w||y+a<0||y+a>=h)continue;
            int p=i+a*w+b,k=map[p];
            if(k<=j)continue;
            if(a&&b&&(map[i+a*w]>=0||map[i+b]>=0))continue;
            double d=(a&&b)?sqrt(2.):1.;
            length+=d;
            nbr[j].emplace_back(k,d);nbr[k].emplace_back(j,d);
            degree[j]++;degree[k]++;
        }
    }
    for(int j=0;j<n;j++){
        leaves+=(degree[j]==1);branches+=(degree[j]>2);
        if(component[j]>=0)continue;
        int ci=size.size();
        vector<int>q={j};component[j]=ci;
        for(int f=0;f<int(q.size());f++)for(auto [k,d]:nbr[q[f]])if(component[k]<0){
            component[k]=ci;q.push_back(k);
        }
        size.push_back(q.size());if(q.size()==1)length+=1.;
    }
    if(n==0||cap==0)return;
    // First give each substantial component a pair of maximally separated anchors.
    vector<int> ids(size.size());iota(ids.begin(),ids.end(),0);
    stable_sort(ids.begin(),ids.end(),[&](int a,int b){return size[a]>size[b];});
    vector<int> marked(n);
    for(int ci:ids){
        if(size[ci]<6||int(controls.size()+2)>cap)break;
        int a=-1,b=-1;
        for(int k=0;k<n;k++)if(component[k]==ci&&(a<0||degree[k]==1)){a=k;if(degree[k]==1)break;}
        double far=-1;
        for(int k=0;k<n;k++)if(component[k]==ci&&distance(v[a],v[k])>far){b=k;far=distance(v[a],v[k]);}
        if(a!=b){controls.push_back(a);controls.push_back(b);marked[a]=marked[b]=1;}
    }
    // Prefer branch and terminal pixels, then farthest residual pixels.
    vector<double> near(n,INF);
    int previous=0;
    while(int(controls.size())<cap&&!controls.empty()){
        for(int j=previous;j<int(controls.size());j++){
            int c=controls[j];
            for(int k=0;k<n;k++)if(component[k]==component[c]){
                int dx=v[c]%w-v[k]%w,dy=v[c]/w-v[k]/w;
                near[k]=min(near[k],double(dx*dx+dy*dy));
            }
        }
        previous=controls.size();
        int kbest=-1;double best=0;
        for(int k=0;k<n;k++){
            if(marked[k]||near[k]==INF||near[k]<(degree[k]==2?32.*32:7.*7))continue;
            double score=near[k]*(degree[k]==2?1.:16.);
            if(score>best){best=score;kbest=k;}
        }
        if(kbest<0)break;
        controls.push_back(kbest);marked[kbest]=1;
    }
    // Use deterministic evenly spaced sampling over distance quantiles, including longest route.
    vector<tuple<double,int,int>> pos,neg;
    vector<vector<int>> prevs;
    for(int i=0;i<int(controls.size());i++){
        int j=controls[i];prevs.emplace_back();
        auto d=dijkstra(j,&prevs.back());
        for(int t=i+1;t<int(controls.size());t++){
            int k=controls[t];
            if(component[j]==component[k]){
                if(d[k]>=5&&d[k]<INF)pos.emplace_back(d[k],i,t);
            } else if(negatives){
                double l=distance(v[j],v[k]);
                if(l>=3&&l<=96&&(degree[j]==1||degree[k]==1))neg.emplace_back(l,i,t);
            }
        }
    }
    sort(pos.begin(),pos.end());sort(neg.begin(),neg.end());
    int count=min(pairs,int(pos.size()));
    for(int r=0;r<count;r++){
        int j=count==1?int(pos.size())-1:int(round(r*double(pos.size()-1)/(count-1)));
        auto [len,i,t]=pos[j];int s=controls[i],e=controls[t];
        Route path{v[s],v[e],len,{}};
        for(int k=e;k!=-1;k=prevs[i][k]){path.pixels.push_back(v[k]);if(k==s)break;}
        reverse(path.pixels.begin(),path.pixels.end());
        routes.push_back(move(path));
    }
    set<pair<int,int>> used;
    for(auto [length,i,t]:neg){
        int a=controls[i],b=controls[t],c=component[a],d=component[b];
        if(!used.insert(minmax(c,d)).second)continue;
        negative.push_back({v[a],v[b],length,{}});
        if(negative.size()==12)break;
    }
 }
 vector<double> dijkstra(int s,vector<int>*prev=nullptr)const{
    vector<double> dist(v.size(),INF);
    if(prev)prev->assign(v.size(),-1);
    using Entry=pair<double,int>;
    priority_queue<Entry,vector<Entry>,greater<Entry>> queue;
    dist[s]=0;queue.emplace(0,s);
    while(!queue.empty()){
        auto [d,i]=queue.top();queue.pop();if(d>dist[i])continue;
        for(auto [k,w]:nbr[i]){
            double dd=d+w;if(dd+1e-8>=dist[k])continue;
            dist[k]=dd;if(prev)(*prev)[k]=i;
            queue.emplace(dd,k);
        }
    }
    return dist;
 }
 int nearest(int point,int tol=6)const{
    if(map[point]>=0)return map[point];
    int x=point%w,y=point/w,best=tol*tol+1,idx=-1;
    for(int i=max(0,y-tol);i<=min(h-1,y+tol);i++)for(int j=max(0,x-tol);j<=min(w-1,x+tol);j++){
        int k=map[i*w+j];if(k<0)continue;
        int d=(i-y)*(i-y)+(j-x)*(j-x);
        if(d<best){best=d;idx=k;}
    }
    return idx;
 }
 pair<double,Rows> compare(const Skeleton& other)const{
    Rows records;double score=0;
    unordered_map<int,vector<double>> cache;
    for(auto& r:routes){
        int s=other.nearest(r.a),t=other.nearest(r.b);
        double l=-1,q=0;
        if(s>=0&&t>=0&&other.component[s]==other.component[t]){
            if(!cache.count(s))cache.emplace(s,other.dijkstra(s));
            l=cache.at(s)[t];q=1-min(1.,abs(l-r.len)/r.len);
        }
        score+=q;
        records.push_back({double(r.a),double(r.b),r.len,l,q});
    }
    return {safe(score,routes.size(),-1.),records};
 }
};

static cv::Mat image(bytes2 z){
    if(z.ndim()!=2)throw invalid_argument("2D mask required");
    return cv::Mat(z.shape(0),z.shape(1),CV_8U,z.mutable_data());
}
static cv::Mat expanded(const cv::Mat& m,int r){
    cv::Mat a;cv::dilate(m,a,cv::getStructuringElement(cv::MORPH_ELLIPSE,{2*r+1,2*r+1}));return a;
}
static cv::Mat boundary(const cv::Mat& m){
    cv::Mat e;cv::erode(m,e,cv::Mat(),cv::Point(-1,-1),1,cv::BORDER_CONSTANT,cv::Scalar(0));return m-e;
}
static int overlap(const cv::Mat &a,const cv::Mat &b){
    cv::Mat both;cv::bitwise_and(a,b,both);return cv::countNonZero(both);
}
struct MaskState{
 cv::Mat cls,wide;
 int h,w;
 explicit MaskState(const cv::Mat&m):h(m.rows),w(m.cols){
    cv::connectedComponents(m,cls,8,CV_32S);
    wide=expanded(m,2);
 }
 int snap(int p,int r=4)const{
    if(cls.ptr<int>()[p])return cls.ptr<int>()[p];
    int x=p%w,y=p/w,dist=r*r+1,c=0;
    for(int i=max(0,y-r);i<=min(h-1,y+r);i++)for(int j=max(0,x-r);j<=min(w-1,x+r);j++){
        int l=cls.at<int>(i,j);if(!l)continue;
        int d=(i-y)*(i-y)+(j-x)*(j-x);
        if(d<dist){dist=d;c=l;}
    }
    return c;
 }
 Row test(const Route&r,bool negative)const{
    int a=snap(r.a),b=snap(r.b);
    bool conn=a&&a==b;
    double run=0,gap=0;int count=0,miss=0,pr=-1;
    for(auto p:r.pixels){
        if(wide.ptr<u8>()[p])run=0;
        else{
            if(!run)count++;
            run+=pr<0?1.:hypot(p/w-pr/w,p%w-pr%w);gap=max(gap,run);miss++;
        }
        pr=p;
    }
    double covered=negative?0:1.-safe(miss,r.pixels.size());
    return {double(conn&&(negative||covered>=.70)),covered,gap,double(count),double(conn)};
 }
};
struct Score{
 double iou,dice,connected,wrong,longest,cover,utility;
 int tp,fp,fn,missed;
 Rows results;
};
struct Reference{
 cv::Mat mask,skel,bd,bd2;
 Skeleton graph;
 int nz,cap,routecap;
 explicit Reference(bytes2 gt,bytes2 skeleton,int cap=18,int pairs=24):
   mask(image(gt).clone()),skel(image(skeleton).clone()),bd(boundary(mask)),bd2(expanded(bd,2)),graph(skel,cap,pairs,true),nz(cv::countNonZero(mask)),cap(cap),routecap(pairs){
   if(mask.size()!=skel.size())throw invalid_argument("reference dimensions");
 }
 Rows paths()const{
    Rows out;
    for(auto &r:graph.routes)out.push_back({double(r.a),double(r.b),r.len,0});
    for(auto &r:graph.negative)out.push_back({double(r.a),double(r.b),r.len,1});
    return out;
 }
 vector<vector<int>> coords()const{
    vector<vector<int>> a;
    for(auto &r:graph.routes)a.push_back(r.pixels);
    return a;
 }
 Row details()const{
    return {double(nz),graph.length,double(graph.leaves),double(graph.branches),double(graph.size.size()),double(graph.routes.size()),double(graph.negative.size()),double(graph.v.size())};
 }
 Score calculate(const cv::Mat&m,bool save)const{
    if(m.size()!=mask.size())throw invalid_argument("output dimensions");
    Score a{};a.tp=overlap(mask,m);a.fn=nz-a.tp;a.fp=cv::countNonZero(m)-a.tp;
    a.iou=safe(a.tp,nz+a.fp,1);a.dice=safe(2.*a.tp,nz+a.tp+a.fp,1);
    if(!graph.routes.empty()||!graph.negative.empty()){
        MaskState state(m);
        for(const auto& r:graph.routes){
            auto z=state.test(r,false);a.connected+=z[0];a.cover+=z[1];a.longest=max(a.longest,z[2]);a.missed+=int(z[3]);
            if(save)a.results.push_back(move(z));
        }
        for(const auto& r:graph.negative){
            auto z=state.test(r,true);a.wrong+=z[0];
            if(save)a.results.push_back(move(z));
        }
    }
    a.connected=safe(a.connected,graph.routes.size(),-1);a.cover=safe(a.cover,graph.routes.size(),-1);
    a.wrong=safe(a.wrong,graph.negative.size(),-1);
    a.utility=.45*a.dice+.15*a.iou+.25*max(0.,a.connected)+.15*max(0.,a.cover)-.2*max(0.,a.wrong);
    return a;
 }
 Rows actions(bytes2 base,arr<int> ops,arr<int> subsets)const{
    cv::Mat m=image(base);
    if(ops.ndim()!=2||ops.shape(0)!=m.rows||ops.shape(1)!=m.cols||subsets.ndim()!=1)throw invalid_argument("bad operation shape");
    if(m.size()!=mask.size())throw invalid_argument("bad base dimensions");
    auto *o=ops.data();vector<pair<int,int>> edits;
    for(int i=0;i<m.rows*m.cols;i++){
        if(o[i]<0||o[i]>30)throw invalid_argument("use 1-based components <=30, 0 for no change");
        if(o[i])edits.emplace_back(i,1<<(o[i]-1));
    }
    Rows out;
    py::gil_scoped_release unlock;
    for(int j=0;j<subsets.size();j++){
        int b=subsets.data()[j];cv::Mat z=m.clone();
        for(auto [i,flag]:edits)if(b&flag)z.ptr<u8>()[i]^=1;
        auto a=calculate(z,false);
        out.push_back({a.utility,a.iou,a.dice,a.connected,a.wrong,a.cover,a.longest,double(a.fp),double(a.fn)});
    }
    return out;
 }
 tuple<Row,Rows> quick(bytes2 pred)const{
    auto z=calculate(image(pred),true);
    return {{z.utility,z.iou,z.dice,z.connected,z.wrong,z.cover,z.longest,double(z.fp),double(z.fn)},move(z.results)};
 }
 tuple<Row,Rows,Rows> evaluate(bytes2 pred,bytes2 predskel)const{
    cv::Mat m=image(pred),s=image(predskel);
    if(m.size()!=mask.size()||s.size()!=mask.size())throw invalid_argument("prediction dimensions");
    py::gil_scoped_release unlock;
    Score z=calculate(m,true);
    Skeleton g(s,cap,routecap,false);
    double tprec=safe(overlap(s,mask),g.v.size(),nz==0?1.:0.);
    double tsens=safe(overlap(skel,m),graph.v.size(),(z.tp+z.fp)==0?1.:0.);
    auto b=boundary(m);
    double bp=safe(overlap(b,bd2),cv::countNonZero(b),nz==0?1.:0.);
    double br=safe(overlap(bd,expanded(b,2)),cv::countNonZero(bd),(z.tp+z.fp)==0?1.:0.);
    auto fwd=graph.compare(g),rev=g.compare(graph);
    double apls=fwd.first<0?rev.first:(rev.first<0?fwd.first:f1(fwd.first,rev.first));
    if(nz==0&&z.fp>0)apls=0;
    if(nz>0&&z.tp+z.fp==0)apls=0;
    for(int i=0;i<int(fwd.second.size());i++){
        z.results[i].push_back(fwd.second[i][3]);z.results[i].push_back(fwd.second[i][4]);
    }
    for(int i=fwd.second.size();i<int(z.results.size());i++){z.results[i].push_back(-1);z.results[i].push_back(-1);}
    Row stats={z.iou,z.dice,safe(z.tp,z.tp+z.fp,nz==0?1.:0.),safe(z.tp,nz,z.tp+z.fp==0?1.:0.),f1(tprec,tsens),f1(bp,br),apls,
        z.connected,z.wrong,z.longest,abs(g.length-graph.length),safe(abs(g.length-graph.length),graph.length,-1.),
        double(z.tp),double(z.fp),double(z.fn),double(m.total()-nz-z.fp),z.cover,z.utility,g.length,double(z.missed),fwd.first,rev.first};
    return {move(stats),move(z.results),move(rev.second)};
 }
};
PYBIND11_MODULE(_paths,m){
    cv::setNumThreads(1);
    py::class_<Reference>(m,"Reference")
      .def(py::init<bytes2,bytes2,int,int>(),py::arg("gt"),py::arg("skeleton"),py::arg("anchors")=18,py::arg("pairs")=24)
      .def("paths",&Reference::paths).def("coords",&Reference::coords).def("details",&Reference::details)
      .def("actions",&Reference::actions).def("quick",&Reference::quick).def("evaluate",&Reference::evaluate);
}
