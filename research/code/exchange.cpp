// For every set of toggles, record whether two surviving base pixels can change
// from linked to separate or the reverse. Only prediction masks are read.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <numeric>
#include <vector>
#include <set>
#include <stdexcept>
namespace py=pybind11;
using namespace std;
using Byte=unsigned char;
using Input=py::array_t<Byte,py::array::c_style|py::array::forcecast>;
static void require(bool b,const char*why){if(!b)throw invalid_argument(why);}
struct Forest{
 vector<int>parent;
 explicit Forest(int n):parent(n){}
 int root(int x){
    while(parent[x]!=x){parent[x]=parent[parent[x]];x=parent[x];}
    return x;
 }
 void merge(int i,int j){i=root(i);j=root(j);if(i!=j)parent[j]=i;}
 void reset(){iota(parent.begin(),parent.end(),0);}
};
py::array_t<Byte> admissible(Input original,Input ops,int n){
 require(original.ndim()==2&&ops.ndim()==2&&n>=0&&n<=14,"invalid arguments");
 int H=original.shape(0),W=original.shape(1);
 require(H>0&&W>0&&H<=8192&&W<=8192&&ops.shape(0)==H&&ops.shape(1)==W,"mask dimensions");
 const Byte *a=original.data(),*o=ops.data();
 const int total=H*W,sets=1<<n;
 auto output=py::array_t<Byte>(sets);
 auto *accept=output.mutable_data();
 py::gil_scoped_release unlock;
 cv::Mat base(H,W,CV_8U,const_cast<Byte*>(a)),permanent(H,W,CV_8U),before,label;
 auto *constant=permanent.ptr<Byte>();
 vector<int> index(n+1,-1),num(n+1,0);
 for(int pos=0;pos<total;pos++){
    int v=o[pos];
    require(v<=n&&a[pos]<=1,"value outside range");
    if(v){
       if(index[v]==-1)index[v]=pos;
       require(a[index[v]]==a[pos],"move has mixed polarity");
       num[v]++;
    }
    constant[pos]=a[pos]&&!v;
 }
 int origins=cv::connectedComponents(base,before,8,CV_32S);
 int points=cv::connectedComponents(permanent,label,8,CV_32S)+n;
 auto *id=label.ptr<int>(),*source=before.ptr<int>();
 vector<int>prior(points,0);
 int first=0;
 for(int i=0;i<total;i++){
    id[i]=o[i]?o[i]:id[i]?n+id[i]:0;
    prior[id[i]]=source[i];
 }
 // Only interfaces with at least one toggle can join distinct vertices.
 vector<Byte>seen(total,0);
 set<pair<int,int>> unique;
 for(int k=1;k<=n;k++){
    int start=index[k];
    require(start>=0,"missing toggle");
    first|=int(a[start])<<(k-1);
    vector<int> todo={start};
    seen[start]=1;
    for(size_t j=0;j<todo.size();j++){
       int x=todo[j]%W,y=todo[j]/W;
       for(int r=max(0,y-1);r<=min(H-1,y+1);r++)
        for(int c=max(0,x-1);c<=min(W-1,x+1);c++){
           int p=r*W+c,l=id[p];
           if(l==k){
               if(!seen[p]){todo.push_back(p);seen[p]=1;}
           }else if(l)unique.emplace(min(l,k),max(l,k));
        }
    }
    require(num[k]==int(todo.size()),"each toggle must be connected");
 }
 const vector<pair<int,int>> edges(unique.begin(),unique.end());
 vector<int> match(origins),owner(points);
 Forest groups(points);
 for(int b=0;b<sets;b++){
    int active=first^b;
    auto on=[&](int i){return i>n||bool(active&(1<<(i-1)));};
    groups.reset();
    for(const auto &[i,j]:edges)if(on(i)&&on(j))groups.merge(i,j);
    fill(match.begin(),match.end(),0);fill(owner.begin(),owner.end(),0);
    bool ok=true;
    for(int v=1;v<points;v++){
       int source_id=prior[v];
       if(!source_id||!on(v))continue;
       int root=groups.root(v);
       // A bijection between old and new component labels only on their common support.
       if((match[source_id]&&match[source_id]!=root)||(owner[root]&&owner[root]!=source_id)){
          ok=false;break;
       }
       match[source_id]=root;owner[root]=source_id;
    }
    accept[b]=Byte(ok);
 }
 require(accept[0],"empty move must preserve the relation");
 return output;
}
PYBIND11_MODULE(_exchange,m){
 cv::setNumThreads(1);
 m.def("admissible",&admissible,"Byte per subset. A true flag preserves the foreground equivalence relation on shared pixels.");
}
