/* Compact two-level kernel model. Inputs on the 0.15 mm grid; outputs are
   magnitudes, with the phase set to zero.
   Compile: gcc -std=gnu11 -O3 -o surrogate/predict surrogate/predict.c -ljson-c -lm
   Run: surrogate/predict spec.json layout.json out.json surrogate/weights.bin */
#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

typedef json_object J;
#define get json_object_object_get
#define at json_object_array_get_idx
#define val json_object_get_double
#define field(j,key) val(get(j,key))
#define D 80
#define M 101
#define F 801
static void check(int ok){if(!ok){fputs("invalid RF data or model\n",stderr);exit(2);}}
static double sq(double x){return x*x;}
static int cell(double x){return (int)lround(x/.15);}
static double ee(double u,double er){return (1+er+(er-1)/sqrt(1+12/fmax(u,.01)))*.5;}
static void features(J *s,J *layout,double *z){
    J *b=get(s,"board"), *sub=get(s,"substrate"), *sim=get(s,"sim"), *ports=get(s,"ports");
    int nx=cell(field(b,"L_mm")),ny=cell(field(b,"W_mm"));
    double h=field(sub,"h_mm"), er=field(sub,"er"), f=field(sub,"f_tand_hz")*1e-9;
    check(nx>0 && nx<=8192 && ny>0 && ny<=8192 && er>0 && h>0 && f>0);
    unsigned char *m=calloc((size_t)nx,ny); check(m!=NULL);
    J *rs=get(layout,"rects"); check(rs && json_object_array_length(rs));
    for(size_t k=0;k<json_object_array_length(rs);k++){
        J *r=at(rs,k); int a=cell(val(at(r,0))),v=cell(val(at(r,1))),c=cell(val(at(r,2))),w=cell(val(at(r,3)));
        check(0<=a && a<c && c<=nx && 0<=v && v<w && w<=ny);
        for(int i=a;i<c;i++) memset(m+i*ny+v,1,w-v);
    }
    memset(z,0,D*sizeof(*z));
    int n=0, pairs=0, area=0, prev=0, joins=0, runs=0;
    double step=.15/h, phase=.15*f*2*M_PI/299.792458;
    for(int x=0;x<nx;){
        const unsigned char *col=m+x*ny;
        int end=x+1;
        while(end<nx && memcmp(col,m+end*ny,ny)==0) end++;
        int count=0, metal=0, lo=ny, hi=0, gap=ny, width=0;
        for(int y=0;y<ny;){
            if(!col[y]){y++;continue;}
            if(count){if(gap>y-hi) gap=y-hi;}
            else lo=y;
            int start=y;
            while(y<ny && col[y])y++;
            if(!count) width=y-start;
            hi=y; metal+=y-start; count++;
        }
        if(x) for(int y=1;y<ny;y++){
            int q=col[y-1]+col[y-ny];
            if((q==0 && col[y] && col[y-1-ny]) || (q==2 && !col[y] && !col[y-1-ny]))joins++;
        }
        if(count>1) pairs+=end-x;
        runs+=abs(count-prev);prev=count; area+=metal*(end-x);
        if(n<12){
            double u=width*step, theta=phase*(end-x)*sqrt(ee(u,er));
            double *q=z+20+n*5;
            q[0]=theta*2.7;
            q[1]=1.15*log(.1+u);
            q[2]=count>=2 ? 1.3*log(.15+gap*step) : 0;
            q[3]=count-1;
            q[4]=count ? .35*((lo+hi)*.5/ny) : 0;
        }
        x=end; n++;
    }
    free(m);
    z[0]=1.4*log(er); z[1]=2*log(h); z[2]=field(sub,"tand")*120;
    z[3]=log(f); z[4]=.025*nx*phase; z[5]=.005*ny;
    z[6]=3.*pairs/nx; z[7]=.25*n; z[8]=.13*runs; z[9]=.8*joins;
    z[10]=field(sim,"f_min_hz")*1e-9/f; z[11]=field(sim,"f_max_hz")*1e-9/f;
    z[12]=1.3*area/nx/ny;
    for(int k=0;k<2;k++){
        J *p=get(ports,k?"p2":"p1");
        z[13+k*2]=field(p,"y_lo_mm")/(ny*.15);
        z[14+k*2]=(field(p,"y_hi_mm")-field(p,"y_lo_mm"))/h;
    }
    z[17]=.1*field(sim,"meas_before_board_mm");
    z[18]=.15*field(sim,"side_mm"); z[19]=.1*field(sim,"air_mm");
}
static double interp(double *v,int len,double u){
    double x=u*(len-1); int i=(int)x;
    return (i>=len-1) ? v[len-1] : v[i]+(x-i)*(v[i+1]-v[i]);
}
/* File: 3 uint32s, then (bias, center-response pairs) at each level. */
static void readv(FILE *p,float *v,int n){check(fread(v,sizeof(float),n,p)==(size_t)n);}
static void level(FILE *p,unsigned n,int l,double *z,double *y,int fine){
    float tmp[2*F], center[D];
    readv(p,tmp,2*l);
    for(int k=0;k<2*l;k++)y[k]=tmp[k];
    for(unsigned r=0;r<n;r++){
        readv(p,center,D);readv(p,tmp,2*l);
        double d=0;
        for(int j=0;j<D;j++)d+=sq(z[j]-center[j]);
        double a=fine ? .62*exp(-.80*d)+.38*exp(-.045*d) : exp(-.48*d);
        for(int k=0;k<2*l;k++)y[k]+=a*tmp[k];
    }
}
static void infer(const char *model,J *s,double *z,FILE *o){
    FILE *p=fopen(model,"rb");check(p!=NULL);
    uint32_t h[3]; check(fread(h,4,3,p)==3 && h[0]==0x52465331 && h[1]<100000 && h[2]<10000);
    double coarse[M*2],fine[F*2];
    level(p,h[1],M,z,coarse,0);level(p,h[2],F,z,fine,1);fclose(p);
    J *b=get(s,"sim");int n=(int)field(b,"n_freq");check(n>=2 && n<=100000);
    double lo=field(b,"f_min_hz"),hi=field(b,"f_max_hz");
    double *v=malloc(2*n*sizeof(double));check(v!=NULL);
    fputs("{\"f_hz\":[",o);
    for(int i=0;i<n;i++){
        double u=(double)i/(n-1);
        fprintf(o,"%s%.16g",i?",":"",lo+(hi-lo)*u);
        for(int k=0;k<2;k++){
            double db=interp(coarse+k*M,M,u)+interp(fine+k*F,F,u);
            v[k*n+i]=pow(10,.05*fmin(1,fmax(-80,db)));
        }
    }
    for(int k=0;k<2;k++){
        fprintf(o,"],\"s%d1_re\":[",k+1);
        for(int i=0;i<n;i++)fprintf(o,"%s%.9g",i?",":"",v[k*n+i]);
        fprintf(o,"],\"s%d1_im\":[",k+1);
        for(int i=0;i<n;i++)fputs(i?",0":"0",o);
    }
    fputs("]}\n",o);free(v);
}
int main(int argc,char **argv){
    if(argc==2 && !strcmp(argv[1],"--features")){
        char *line=NULL;size_t cap=0;
        while(getline(&line,&cap,stdin)>0){
            J *pair=json_tokener_parse(line); check(pair!=NULL);double z[D];
            features(at(pair,0),at(pair,1),z);json_object_put(pair);
            fwrite(z,sizeof(double),D,stdout);
        }
        free(line); return 0;
    }
    check(argc==5);
    J *s=json_object_from_file(argv[1]), *layout=json_object_from_file(argv[2]);
    check(s && layout); double z[D];features(s,layout,z);
    FILE *o=fopen(argv[3],"w");check(o!=NULL);infer(argv[4],s,z,o);
    check(!fclose(o));json_object_put(s);json_object_put(layout);return 0;
}
