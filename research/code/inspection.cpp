// Two masks in, no reference or model. Enumerate conflicts using a contingency
// table of old components, new components and blocks, without forming all pairs.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <stdexcept>
#include <array>
#include <vector>
#include <cstdint>
using namespace std;
namespace py=pybind11;
using bits=uint64_t;
using grid=py::array_t<unsigned char,py::array::c_style|py::array::forcecast>;
using rows=vector<bits>;
using U8=unsigned char;
struct Near{
    int components;
    cv::Mat tag,covered;
    Near(const cv::Mat& a,const cv::Mat& disc,const cv::Mat& el){
        int h=a.rows,w=a.cols;
        cv::Mat label,support;
        components=cv::connectedComponents(a,label,8,CV_32S);
        tag=label.clone();
        cv::dilate(a,support,disc);
        cv::dilate(a,covered,el);
        auto raw=a.ptr<U8>();auto near=support.ptr<U8>();
        auto ids=label.ptr<int>(),dest=tag.ptr<int>();
        for(int k=0;k<h*w;++k){
            if(raw[k]>1)throw invalid_argument("input must be binary");
            if(!near[k]||raw[k])continue;
            int x=k%w,y=k/w,best=17;
            for(int i=max(y-4,0);i<min(y+5,h);++i){
                for(int j=max(x-4,0);j<min(x+5,w);++j){
                    int v=ids[i*w+j];
                    if(!v)continue;
                    int d=(i-y)*(i-y)+(j-x)*(j-x);
                    if(d<best){best=d;dest[k]=v;}
                }
            }
            if(!dest[k])throw runtime_error("disc dilation mismatch");
        }
    }
};
rows changes(const Near& x,const Near& y,const vector<U8>& loc,int n){
    auto a=x.tag.ptr<int>(),b=y.tag.ptr<int>();
    const int count=x.components;
    // Per occupied block: -2 is unset, -1 is heterogeneous, 0 is a
    // singleton with no match, positive is a shared label on the other mask.
    vector<int> colours(size_t(count)*n,-2);
    rows occupied(count),conflict(n);
    for(size_t p=0;p<loc.size();++p){
        int v=a[p];
        if(!v)continue;
        int g=loc[p];
        int& z=colours[size_t(v)*n+g];
        if(z==-2){z=b[p];occupied[v]|=bits(1)<<g;}
        else if(!z||z!=b[p]){z=-1;conflict[g]|=bits(1)<<g;}
    }
    for(int v=1;v<count;++v){
        auto row=colours.data()+size_t(v)*n;
        for(bits l=occupied[v];l;l&=l-1){
            int i=__builtin_ctzll(l);
            for(bits r=l&(l-1);r;r&=r-1){
                int j=__builtin_ctzll(r);
                if(row[i]<=0||row[i]!=row[j]){
                    conflict[i]|=bits(1)<<j;
                    conflict[j]|=bits(1)<<i;
                }
            }
        }
    }
    return conflict;
}
tuple<rows,rows,bits,bits,bits> compare(grid old,grid pred,int nr,int nc){
    if(old.ndim()!=2||pred.ndim()!=2||old.shape(0)!=pred.shape(0)||old.shape(1)!=pred.shape(1)
       ||nr<1||nc<1||nr>64||nc>64||nr*nc>64||old.size()<1||old.size()>100000000)
        throw invalid_argument("expected equal image dimensions and 1..64 blocks");
    int h=old.shape(0),w=old.shape(1),n=nr*nc;
    cv::Mat a(h,w,CV_8U,const_cast<U8*>(old.data())),b(h,w,CV_8U,const_cast<U8*>(pred.data()));
    cv::Mat disc=cv::Mat::zeros(9,9,CV_8U);
    for(int i=-4;i<=4;++i)for(int j=-4;j<=4;++j)if(i*i+j*j<=16)disc.at<U8>(4+i,4+j)=1;
    cv::Mat el=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
    Near x(a,disc,el),y(b,disc,el);
    cv::Mat delta,halo;
    cv::bitwise_xor(a,b,delta);
    cv::dilate(delta,halo,disc);
    vector<U8> loc(h*w);
    bits loss=0,diff=0,margin=0;
    for(int i=0;i<h;++i)for(int j=0;j<w;++j){
        int p=i*w+j;
        unsigned int c=(int64_t(i)*nr/h)*nc+int64_t(j)*nc/w;
        loc[p]=c;
        bits t=bits(1)<<c;
        if(x.covered.ptr<U8>()[p]>y.covered.ptr<U8>()[p])loss|=t;
        if(delta.ptr<U8>()[p])diff|=t;
        if(halo.ptr<U8>()[p])margin|=t;
    }
    return {changes(y,x,loc,n),changes(x,y,loc,n),loss,diff,margin};
}
PYBIND11_MODULE(_inspection,m){
    m.def("compare",&compare);
}
