// Local editing with a sufficient, label-free certificate.
// Grids are finite. Ties are resolved by increasing row, then column.
// The algorithm takes binary predictions only. No reference mask is accepted.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <vector>
#include <numeric>
#include <algorithm>
#include <array>
#include <stdexcept>
namespace py=pybind11;
using namespace std;
using Grid=py::array_t<unsigned char,py::array::c_style|py::array::forcecast>;
struct Offset{
    int y,x,d;
    bool small;
};
struct Problem{
    const int h,w,pixels;
    const unsigned char* base;
    vector<int> original,home,nearest,dist,paint;
    vector<unsigned char> safe;
    vector<Offset> ball,touch;
    vector<int> eligible,permanent;
    inline int locate(int y,int x,const Offset& e)const{
        const int r=y+e.y,c=x+e.x;
        return r>=0&&r<h&&c>=0&&c<w?r*w+c:-1;
    }
    Problem(int height,int width,const unsigned char *a):
      h(height),w(width),pixels(h*w),base(a),original(pixels),home(pixels),nearest(pixels,-1),
      dist(pixels,17),paint(pixels),safe(pixels){
        cv::Mat m(h,w,CV_8U,const_cast<unsigned char*>(base)),lab(h,w,CV_32S,original.data());
        cv::connectedComponents(m,lab,8,CV_32S);
        auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
        for(int y=-4;y<=4;y++)for(int x=-4;x<=4;x++){
            const int d=y*y+x*x;
            if(d>16)continue;
            bool s=abs(y)<=2&&abs(x)<=2&&kernel.at<unsigned char>(2+y,2+x);
            ball.push_back({y,x,d,s});
            if(d>0&&d<=2)touch.push_back({y,x,d,true});
        }
        stable_sort(ball.begin(),ball.end(),[](auto& a,auto& b){return a.d<b.d;});
        // Scatter in raster order; ties keep the earlier foreground pixel.
        for(int j=0;j<pixels;++j){
            if(base[j]>1)throw invalid_argument("non-binary base");
            if(!base[j])continue;
            permanent.push_back(j);
            int y=j/w,x=j%w;
            for(const auto& e:ball){
                int i=locate(y,x,e);
                if(i>=0&&e.d<dist[i]){
                    dist[i]=e.d;home[i]=original[j];nearest[i]=j;
                }
            }
        }
        for(int j=0;j<pixels;++j)
          if(home[j]&&!base[j]&&allowed(j)){
              safe[j]=1;eligible.push_back(j);
          }
    }
    bool allowed(int j)const{
        int label=home[j],y=j/w,x=j%w;
        for(const auto& e:ball){
            int i=locate(y,x,e);
            if(i<0||home[i]==label)continue;
            if(!home[i]||e.d<dist[i]||(e.d==dist[i]&&j<nearest[i]))return false;
            // Even if another component is nearer, its presence alone is
            // insufficient: the proposed owner's disc may not expand.
            bool found=false;
            int r=i/w,c=i%w;
            for(const auto& p:ball){
                int k=locate(r,c,p);
                if(k>=0&&original[k]==label){found=true;break;}
            }
            if(!found)return false;
        }
        return true;
    }
    bool local(int j)const{
        int y=j/w,x=j%w;
        int mask=0;
        for(int k=0;k<8;k++){
            int i=locate(y,x,touch[k]);
            if(i>=0&&paint[i])mask|=1<<k;
        }
        if(!mask)return false;
        int known=mask&-mask;
        for(int todo=known;todo;){
            int v=__builtin_ctz(unsigned(todo));
            todo&=todo-1;
            for(int rest=mask&~known;rest;rest&=rest-1){
                int u=__builtin_ctz(unsigned(rest));
                if(abs(touch[v].x-touch[u].x)<=1 && abs(touch[v].y-touch[u].y)<=1){
                    known|=1<<u;todo|=1<<u;
                }
            }
        }
        return known==mask;
    }
    bool surviving(int j)const{
        int label=original[j],y=j/w,x=j%w;
        for(const auto& e:ball){
            int i=locate(y,x,e);
            if(i<0)continue;
            bool support=false;int r=i/w,c=i%w;
            bool first=true;
            for(const auto& p:ball){
                int k=locate(r,c,p);
                if(k<0||!paint[k])continue;
                if(first&&paint[k]!=home[i])return false;
                first=false;
                if(paint[k]==label&&(!e.small||p.small)){support=true;break;}
            }
            if(!support)return false;
        }
        return true;
    }
    void edit(const unsigned char* proposal,unsigned char* out,bool reverse){
        paint=original;
        vector<unsigned char> queued(pixels);
        vector<int> fifo;
        fifo.reserve(eligible.size());
        auto push=[&](int j){
            if(!queued[j]&&safe[j]&&proposal[j]){
                fifo.push_back(j);queued[j]=1;
            }
        };
        auto index=[&](int k,int size){return reverse?size-k-1:k;};
        for(int k=0;k<int(eligible.size());++k){
            int j=eligible[index(k,eligible.size())];
            if(!proposal[j])continue;
            int y=j/w,x=j%w;
            for(const auto& e:touch){
               int i=locate(y,x,e);
               if(i>=0&&original[i]==home[j]){push(j);break;}
            }
        }
        for(size_t k=0;k<fifo.size();++k){
            int j=fifo[k],y=j/w,x=j%w;
            bool ok=true;
            for(const auto& e:touch){
                int i=locate(y,x,e);
                if(i>=0&&paint[i]&&paint[i]!=home[j]){ok=false;break;}
            }
            if(!ok)continue;
            paint[j]=home[j];
            for(int d=0;d<8;++d){
                int i=locate(y,x,touch[index(d,8)]);
                if(i>=0&&home[i]==home[j])push(i);
            }
        }
        for(int k=0;k<int(permanent.size());++k){
            int j=permanent[index(k,permanent.size())];
            if(proposal[j]||!local(j))continue;
            paint[j]=0;
            if(!surviving(j))paint[j]=original[j];
        }
        for(int j=0;j<pixels;++j){
            if(proposal[j]>1)throw invalid_argument("non-binary proposal");
            out[j]=paint[j]>0;
        }
    }
};
Grid protect(Grid base,Grid proposed,vector<int> reverse){
    if(base.ndim()!=2||proposed.ndim()!=3||base.shape(0)!=proposed.shape(1)||base.shape(1)!=proposed.shape(2)||
      proposed.shape(0)!=py::ssize_t(reverse.size()))throw invalid_argument("shape mismatch");
    int h=base.shape(0),w=base.shape(1),k=proposed.shape(0);
    if(h<=0||w<=0||h>16384||w>16384||k<=0||k>64)throw invalid_argument("invalid batch");
    Grid out({k,h,w});
    auto b=base.data(),v=proposed.data();auto z=out.mutable_data();
    {
        py::gil_scoped_release release;
        Problem p(h,w,b);
        for(int i=0;i<k;++i)p.edit(v+size_t(i)*h*w,z+size_t(i)*h*w,reverse[i]);
    }
    return out;
}
PYBIND11_MODULE(_certified,m){
    cv::setNumThreads(1);
    m.def("protect",&protect,"Base HxW, KxHxW proposed masks, K traversal flags. Returns KxHxW.");
}
