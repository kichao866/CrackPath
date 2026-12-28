// Enumerate the exact U of every subset without relabelling the full raster per plan.
// Contract permanent 8-connected components and each signed (connected) region.
// A disjoint set structure labels only active vertices. Snap ties use raster order.
// The same OpenCV elliptical dilation and connectedness as the locked scorer apply.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <numeric>
#include <map>
#include <stdexcept>
#include <vector>
#include <set>
#include <tuple>
using namespace std;
namespace py=pybind11;
using u8=uint8_t;
using Image=py::array_t<u8,py::array::c_style|py::array::forcecast>;
using PathList=vector<vector<double>>;
static void check(bool ok,const char* why){ if(!ok)throw invalid_argument(why); }
struct UnionSet {
 vector<int> p;
 UnionSet(int n):p(n){}
 void reset(){iota(p.begin(),p.end(),0);}
 int root(int k){
    while(k!=p[k]) {p[k]=p[p[k]]; k=p[k];}
    return k;
 }
 void join(int a,int b){int i=root(a),j=root(b);if(i!=j)p[i]=j;}
};
struct Probe {
 int s,t,len;
 bool negative;
 vector<pair<int,int>> misses;
};
py::array_t<double> utility(Image base,Image region,Image truth,const PathList& routes,const vector<vector<int>>& coords,int n){
 check(n>=0 && n<=14,"maximum of 14 candidate regions");
 check(base.ndim()==2&&truth.ndim()==2&&region.ndim()==2,"expected 2D masks");
 int h=base.shape(0),w=base.shape(1),size=h*w;
 check(truth.shape(0)==h&&region.shape(0)==h&&truth.shape(1)==w&&region.shape(1)==w,"shape mismatch");
 const auto *reg=region.data(),*y=truth.data(),*b=base.data();
 int plans=1<<n;
 auto out=py::array_t<double>({plans,8});
 auto *val=out.mutable_data();
 py::gil_scoped_release release;
 cv::Mat fixed(h,w,CV_8U),labels;
 int nz=0,before=0;
 vector<int> tp(n+1),fg(n+1),initial(n+1,-1),sample(n+1,-1),sizes(n+1);
 for(int i=0;i<size;++i){
    int j=reg[i];
    check(j<=n&&b[i]<=1&&y[i]<=1,"invalid mask value");
    nz+=y[i];
    if(j){
       if(initial[j]==-1){initial[j]=b[i];before|=b[i]<<(j-1);sample[j]=i;}
       check(initial[j]==b[i],"each region has one direction");
       sizes[j]++;
    }
    fixed.ptr<u8>()[i]=b[i]&&!j;
    if(j||b[i]){tp[j]+=y[i];fg[j]++;}
 }
 int classes=cv::connectedComponents(fixed,labels,8,CV_32S);
 auto *ids=labels.ptr<int>();
 for(int i=0;i<size;++i)ids[i]=reg[i]?reg[i]:(ids[i]?ids[i]+n:0);
 set<pair<int,int>> links;
 vector<u8> done(size,0);
 for(int id=1;id<=n;++id){
    int i=sample[id];
    check(i>=0,"missing region id");
    vector<int> queue={i};done[i]=1;
    for(size_t t=0;t<queue.size();t++){
        int j=queue[t],yy=j/w,xx=j%w;
        for(int r=max(yy-1,0);r<=min(h-1,yy+1);r++){
            for(int c=max(xx-1,0);c<=min(w-1,xx+1);c++){
                int k=r*w+c,v=ids[k];
                if(v==id){
                    if(!done[k]){done[k]=1;queue.push_back(k);}
                } else if(v)links.emplace(min(id,v),max(id,v));
            }
        }
    }
    check(sizes[id]==(int)queue.size(),"region not connected");
 }
 vector<pair<int,int>> adj(links.begin(),links.end());
 // For a snap point, the first active object in this list wins.
 map<int,int> points;
 vector<vector<int>> candidates;
 auto point=[&](int p){
    check(p>=0&&p<size,"invalid endpoint");
    if(points.count(p))return points[p];
    int rank=(int)candidates.size();points[p]=rank;
    vector<pair<int,int>> near;
    int y0=p/w,x0=p%w;
    for(int r=max(0,y0-4);r<=min(y0+4,h-1);++r){
      for(int c=max(0,x0-4);c<=min(x0+4,w-1);++c){
         int d=(r-y0)*(r-y0)+(c-x0)*(c-x0);
         if(d<=16&&ids[r*w+c])near.emplace_back(d,r*w+c);
      }
    }
    sort(near.begin(),near.end());
    vector<int> order;
    for(auto [dist,i]:near){
       int item=ids[i];if(find(order.begin(),order.end(),item)==order.end())order.push_back(item);
       if(item>n)break; // every permanent-core vertex is always active
    }
    candidates.push_back(order);
    return rank;
 };
 cv::Mat kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
 vector<pair<int,int>> stencil;
 for(int i=0;i<5;++i)for(int j=0;j<5;++j)if(kernel.at<u8>(i,j))stencil.emplace_back(i-2,j-2);
 vector<Probe> probes;
 int np=0,nn=0;
 for(size_t i=0;i<routes.size();++i){
    auto& path=routes[i];check(path.size()==4,"invalid path data");
    Probe p{point(int(path[0])),point(int(path[1])),0,bool(path[3]),{}};
    if(!p.negative){
       np++;
       check(i<coords.size()&&!coords[i].empty(),"missing positive path coordinates");
       map<int,int> hist;
       p.len=coords[i].size();
       for(int pos:coords[i]){
           check(pos>=0&&pos<size,"invalid route coordinates");
           int yy=pos/w,xx=pos%w,mask=0;
           for(auto [dy,dx]:stencil){
              int y1=yy+dy,x1=xx+dx;
              if(y1<0||y1>=h||x1<0||x1>=w)continue;
              int c=ids[y1*w+x1];
              if(c>n){mask=-1;break;}
              if(c>0)mask|=1<<(c-1);
           }
           if(mask>=0)hist[mask]++;
       }
       p.misses.assign(hist.begin(),hist.end());
    } else nn++;
    probes.push_back(move(p));
 }
 UnionSet uf(n+classes);
 vector<int> snapped(candidates.size());
 for(int toggle=0;toggle<plans;++toggle){
    int active=before^toggle;
    auto on=[&](int id){return id>n||(active&(1<<(id-1)));};
    uf.reset();
    for(auto [a,z]:adj)if(on(a)&&on(z))uf.join(a,z);
    for(size_t j=0;j<candidates.size();++j){
       int l=0;
       for(int obj:candidates[j])if(on(obj)){l=uf.root(obj);break;}
       snapped[j]=l;
    }
    int hit=tp[0],all=fg[0],connected=0,wrong=0;
    for(int rest=active;rest;rest&=rest-1){
       int j=__builtin_ctz(unsigned(rest))+1;
       hit+=tp[j];all+=fg[j];
    }
    int fp=all-hit,fn=nz-hit;
    double iou=(nz+fp)?hit/double(nz+fp):1.;
    double dice=(nz+all)?2.*hit/(nz+all):1.;
    double cover=0.;
    for(auto &p:probes){
       bool linked=snapped[p.s] && snapped[p.s]==snapped[p.t];
       if(p.negative){wrong+=linked;continue;}
       int miss=0;
       for(auto [bits,count]:p.misses)if(!(bits&active))miss+=count;
       double r=1.-miss/double(p.len);
       cover+=r;connected+=linked&&r>=.70;
    }
    double c=np?connected/double(np):-1.;
    double m=nn?wrong/double(nn):-1.;
    double hcov=np?cover/np:-1.;
    double u=.45*dice+.15*iou+.25*max(0.,c)+.15*max(0.,hcov)-.2*max(0.,m);
    array<double,8> row={{u,iou,dice,c,m,hcov,double(fp),double(fn)}};
    copy(row.begin(),row.end(),val+toggle*8);
 }
 return out;
}
PYBIND11_MODULE(_subset_paths,m){
  cv::setNumThreads(1);
  m.def("utility",&utility,"Columns U, IoU, Dice, C, W, coverage, FP and FN. Missing path metrics use -1.");
}
