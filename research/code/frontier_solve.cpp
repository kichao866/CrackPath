// Included only in the separate _frontier extension, after subset_paths.cpp.
// Exact IoU order by integer cross multiplication. Each channel records the
// first winner under the full lexicographic preference and the eligible count.
py::array_t<int> solve_frontier(py::array_t<double,py::array::c_style|py::array::forcecast> table,int area){
 check(table.ndim()==2 && table.shape(1)==10 && area>=0 && area<=512*512,"invalid outcome table");
 const auto *r=table.data();
 int length=table.shape(0);
 check(1<=length && length<=16384 && (length&(length-1))==0,"invalid subset count");
 auto out=py::array_t<int>({9,2});
 auto *z=out.mutable_data();
 fill(z,z+18,0);
 py::gil_scoped_release release;
 struct Quality{
    long long num,den;
    array<int,6> ties;
 };
 auto count=[](int a){return __builtin_popcount(unsigned(a));};
 auto better=[](const Quality &a,const Quality &b,bool repair){
    if(repair && a.ties[0]!=b.ties[0])return a.ties[0]>b.ties[0];
    long long cmp=a.num*b.den-b.num*a.den;
    if(cmp!=0)return cmp>0;
    return a.ties>b.ties;
 };
 int pre=int(r[8]),bad=int(r[9]),fp0=int(r[6]),fn0=int(r[7]);
 vector<unsigned char> reach(length),hereditary(length);
 Quality best[9]{};
 int exclude=0;
 for(int i=0;i<length;++i){
    const auto *v=r+i*10;
    int fp=int(v[6]),fn=int(v[7]),pos=int(v[8]),neg=int(v[9]);
    check(fp>=0&&fn>=0&&fn<=area&&fp<=512*512-area&&pos>=0&&pos<(1<<24)&&neg>=0&&neg<(1<<12),"outcome outside domain");
    int repairs=count(pos&~pre),broken=count(pre&~pos),removed=count(bad&~neg),added=count(neg&~bad);
    bool net=repairs>=broken && removed>=added;
    bool route=!broken&&!added;
    bool pixel=fp<=fp0&&fn<=fn0;
    bool joint=route&&pixel;
    if(count(i)==1&&!joint)exclude|=i;
    bool singles=joint&&!(i&exclude),all=joint,seq=!i;
    if(joint){
       for(int x=i;x;x&=x-1){
          int parent=i^(x&-x);
          all&=bool(hereditary[parent]);
          seq|=bool(reach[parent]);
       }
    }
    reach[i]=seq;hereditary[i]=all;
    bool available[]={true,net,route,pixel,joint,singles,seq,all,joint};
    int den=area+fp;
    Quality now{den?area-fn:1,den?den:1,{{repairs,removed,-broken,-added,-count(i),-i}}};
    for(int k=0;k<9;k++)if(available[k]){
        if(!z[k*2+1]||better(now,best[k],k==8)){z[k*2]=i;best[k]=now;}
        z[k*2+1]++;
    }
 }
 return out;
}
