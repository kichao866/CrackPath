// This file is inserted after the checked fixed-component contraction in
// subset_paths.cpp. Each active root represents one predicted component.
 struct RouteEvidence{
   vector<int> left,right;
   vector<pair<vector<int>,int>> hist;
   int need=0;
   bool negative=false;
   int bit=0;
 };
 auto disc=[&](int p){
    check(p>=0&&p<size,"anchor out of bounds");
    int x=p%w,y0=p/w;set<int> cells;
    for(int iy=max(0,y0-4);iy<=min(h-1,y0+4);++iy){
      for(int ix=max(0,x-4);ix<=min(w-1,x+4);++ix){
        if((iy-y0)*(iy-y0)+(ix-x)*(ix-x)<=16 && ids[iy*w+ix])cells.insert(ids[iy*w+ix]);
      }
    }
    return vector<int>(cells.begin(),cells.end());
 };
 vector<RouteEvidence> probes;
 auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
 int np=0,nn=0;
 for(size_t i=0;i<routes.size();++i){
    const auto &p=routes[i];
    check(p.size()==4,"bad route");
    RouteEvidence probe;
    probe.negative=bool(p[3]);
    probe.left=disc(int(p[0]));probe.right=disc(int(p[1]));
    int bit=probe.negative?nn++:np++;
    check(np<=24&&nn<=12,"route limit");
    probe.bit=1<<bit;
    if(probe.left.empty()||probe.right.empty())continue;
    if(!probe.negative){
      check(i<coords.size()&&!coords[i].empty(),"missing coordinates");
      probe.need=(7*int(coords[i].size())+9)/10;
      map<vector<int>,int> hist;
      int touch=0;
      for(int k:coords[i]){
        check(k>=0&&k<size,"path out of bounds");
        int x=k%w,y0=k/w;
        vector<int> near;
        for(int iy=max(0,y0-2);iy<=min(y0+2,h-1);++iy){
          for(int ix=max(0,x-2);ix<=min(x+2,w-1);++ix){
             int id=ids[iy*w+ix];
             if(id && kernel.at<u8>(iy-y0+2,ix-x+2) && find(near.begin(),near.end(),id)==near.end())near.push_back(id);
          }
        }
        if(near.empty())continue;
        sort(near.begin(),near.end());
        ++touch;
        ++hist[near];
      }
      if(touch<probe.need)continue;
      probe.hist.assign(hist.begin(),hist.end());
      sort(probe.hist.begin(),probe.hist.end(),[](const auto& a,const auto& b){return a.second>b.second;});
    }
    probes.emplace_back(move(probe));
 }
 UnionSet uf(n+classes);
 vector<int> now(n+classes);
 for(int toggle=0;toggle<plans;++toggle){
    const int active=before^toggle;
    auto on=[&](int i){return i>n||((active>>(i-1))&1);};
    uf.reset();
    for(auto [i,j]:adj)if(on(i)&&on(j))uf.join(i,j);
    for(int i=1;i<n+classes;++i)now[i]=on(i)?uf.root(i):0;
    int flags[2]={0,0};
    for(auto &p:probes){
       for(int a:p.left){
          int key=now[a];if(!key)continue;
          bool ends=false;
          for(int b:p.right)if(now[b]==key){ends=true;break;}
          if(!ends)continue;
          int need=p.need;
          for(auto &v:p.hist){
             for(int k:v.first)if(now[k]==key){need-=v.second;break;}
             if(need<=0)break;
          }
          if(need<=0){flags[int(p.negative)]|=p.bit;break;}
       }
    }
    val[toggle*2]=flags[0];val[toggle*2+1]=flags[1];
    // Verify the theorem on every edge of this particular lattice.
    for(int rest=toggle;rest;rest&=rest-1){
       const int step=rest&-rest,prefix=toggle^step;
       for(int c=0;c<2;++c){
         int old=val[prefix*2+c],updated=flags[c];
         check((before&step)?!(updated&~old):!(old&~updated),"component monotonicity failed");
       }
    }
 }
 return out;
}
PYBIND11_MODULE(_coherent,m){
  cv::setNumThreads(1);
  m.def("links",&links_for_all,"Positive and negative path bits under component-specific support.");
}
