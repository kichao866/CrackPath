// Necessary local test for a global prohibition of new common links.
// For each possible output pixel, check all eligible pairs in its own disc.
// The output is an upper envelope. It is generally not an admissible segmentation.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <vector>
#include <stdexcept>
namespace py=pybind11;
using namespace std;
using Grid=py::array_t<unsigned char,py::array::c_style|py::array::forcecast>;
struct Step{int y,x;};
struct Envelope{
    const int h,w;
    vector<Step> disc;
    vector<int> colour,label;
    int at(int y,int x)const{return y<0||x<0||y>=h||x>=w?-1:y*w+x;}
    Envelope(int hh,int ww,const unsigned char* a):h(hh),w(ww),colour(h*w),label(h*w){
        for(int y=-4;y<=4;y++)for(int x=-4;x<=4;x++)if(x*x+y*y<=16)disc.push_back({y,x});
        cv::Mat mask(h,w,CV_8U,const_cast<unsigned char*>(a)),dest(h,w,CV_32S,label.data());
        cv::connectedComponents(mask,dest,8,CV_32S);
        // 0 = no label, positive = unique, -1 = gather all labels if needed.
        for(int s=0;s<h*w;s++)if(label[s]){
            int y=s/w,x=s%w;
            for(auto d:disc){
                int j=at(y+d.y,x+d.x);
                if(j<0)continue;
                if(!colour[j])colour[j]=label[s];
                else if(colour[j]!=label[s])colour[j]=-1;
            }
        }
    }
    struct Witness{
        int y,x,n;
        array<int,49> lab;
        void add(int id){
            if(id>0 && find(lab.begin(),lab.begin()+n,id)==lab.begin()+n)lab[n++]=id;
        }
        bool meets(const Witness &b)const{
            for(int i=0;i<n;i++)for(int j=0;j<b.n;j++)if(lab[i]==b.lab[j])return true;
            return false;
        }
    };
    bool possible(int p)const{
        if(label[p])return true; // original pixel itself witnesses every pair in its disc
        if(!colour[p]&&(h>=6||w>=6))return false; // some point at distance three exists
        int y=p/w,x=p%w;
        bool constant=colour[p]>0;
        for(auto e:disc){
            int z=at(y+e.y,x+e.x);
            if(z<0)continue;
            if(!colour[z]&&e.y*e.y+e.x*e.x>=9)return false;
            if(colour[z]!=colour[p])constant=false;
        }
        if(constant)return true;
        Witness seen[49];int k=0;
        for(auto e:disc){
            int j=at(y+e.y,x+e.x);
            if(j<0)continue;
            Witness& r=seen[k];
            r.y=y+e.y;r.x=x+e.x;r.n=0;
            if(colour[j]>=0)r.add(colour[j]);
            else for(auto f:disc){
                int b=at(r.y+f.y,r.x+f.x);
                if(b>=0)r.add(label[b]);
            }
            for(int t=0;t<k;t++){
                int dy=r.y-seen[t].y,dx=r.x-seen[t].x;
                if(dy*dy+dx*dx>=9&&!r.meets(seen[t]))return false;
            }
            k++;
        }
        return true;
    }
};
Grid upper(Grid original){
    if(original.ndim()!=2||original.shape(0)<1||original.shape(1)<1||
       original.shape(0)>16384||original.shape(1)>16384)throw invalid_argument("invalid input dimensions");
    int h=original.shape(0),w=original.shape(1);Grid out({h,w});
    auto a=original.data();auto q=out.mutable_data();
    {
        py::gil_scoped_release unlock;
        Envelope f(h,w,a);
        for(int i=0;i<h*w;i++){
            if(a[i]>1)throw invalid_argument("use binary input");
            q[i]=f.possible(i);
        }
    }
    return out;
}
PYBIND11_MODULE(_negative,m){cv::setNumThreads(1);m.def("upper",&upper);}
