// Validation-fitted, post-hoc working memory on unmodified V7 trajectory files.
#include "v7io.h"
#include "router.h"
static void gates_path(char path[512],int w,const char *ext){
    snprintf(path,512,"runs/v8/working/gates.%d.%s",w,ext);
}
static void fit7(const Study7 *s,const Program *p){
    int idx[MAX_FILES7],ext=0,n=s->n*T7;
    for(int i=0;i<s->n;i++)idx[i]=s->a[i].external?ext++:-1;
    int ne=ext*T7;
    Site7 *points[ROUTES];Example *examples=calloc(n,sizeof *examples);assert(examples);
    for(int k=0;k<ROUTES;k++){
        points[k]=calloc(k>=EXTERNAL12?ne:n,sizeof(Site7));assert(points[k]);
    }
    #pragma omp parallel
    {
        OldCopy *legacy=malloc(sizeof *legacy);
        float *lg=malloc(T7*256*4);assert(legacy&&lg);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<s->n;i++){
            const uint8_t *x=s->a[i].x;
            read7(s,i,lg);
            Working local={0},bank={0};memset(legacy,-1,sizeof *legacy);
            if(idx[i]>=0)compile_lexical(&bank,x-T7,T7);
            uint64_t h=0;
            for(int t=0;t<T7;t++){
                int y=x[t+1],j=i*T7+t;const float *z=lg+t*256;
                working_observe(&local,x[t]);h=push8(h,x[t]);
                Correction c;pread8(p,h,&c);
                double pr[256];distribution(z,y,pr);
                make_example(examples+j,&c,pr,y,0);
                Match old=previous_copy(legacy,x,t);
                Match now=working_query(&local,x+t,t+1,0);
                make_site(points[LEGACY12]+j,&old,NULL,z,pr,y,1);
                make_site(points[INDEX12]+j,&now,NULL,z,pr,y,1);
                make_site(points[LIVE12]+j,&now,NULL,z,pr,y,0);
                if(idx[i]>=0){
                    int offset=idx[i]*T7+t;
                    Match ext=working_query(&bank,x+t,t+1,t+1);
                    make_site(points[EXTERNAL12]+offset,&ext,NULL,z,pr,y,0);
                    make_site(points[JOINT24]+offset,&now,&ext,z,pr,y,0);
                }
            }
        }
        free(lg);free(legacy);
    }
    Gates7 gates={.key="GATE7v1",.w=s->w,.version=1};
    Fit f=calibrate(examples,n);gates.g=f.gain;
    printf("  fixed program gain %.9g grad %.5g curvature %.5g\n",f.gain,f.grad,f.hess);free(examples);
    char path[512];gates_path(path,s->w,"csv");FILE *csv=fopen(path,"wx");assert(csv);
    fprintf(csv,"route,labels,penalty,avg_change_regularized_nats");
    for(int j=0;j<24;j++)fprintf(csv,",w%d",j);
    fprintf(csv,"\nfixed,%d,0,,%.16g",n,gates.g);for(int i=0;i<23;i++)fprintf(csv,",");fputs("\n",csv);
    for(int k=0;k<ROUTES;k++){
        int labels=k>=EXTERNAL12?ne:n,dim=k==JOINT24?24:12;
        RouteData r={dim,labels,0,k<=INDEX12?1e-4/labels:1e-5,points[k]};
        verify_route(&r);
        double v=convex_fit(route_objective,&r,dim,gates.coef[k],route_name[k]);
        fprintf(csv,"%s,%d,%.9g,%.12g",route_name[k],labels,r.penalty,v);
        for(int i=0;i<24;i++)fprintf(csv,",%.16g",gates.coef[k][i]);
        fputs("\n",csv);free(points[k]);
    }
    assert(!fclose(csv));
    gates_path(path,s->w,"bin");
    FILE *o=fopen(path,"wbx");assert(o&&fwrite(&gates,sizeof gates,1,o)==1&&!fclose(o));
}
enum { ORIGINAL,STATIC7,OLD7,INDEX7,ONLINE,GUARD,EXT,EXTMIX,WRONG,WRONGMIX,PAIR,PAIRMIX,
       BADPAIR,BADMIX,OVERLIVE,BADOVERLIVE,NAMES7 };
static const char *arm[NAMES7]={"original","fixed64","legacy","index","live","live_mix","external",
                   "external_mix","wrong","wrong_mix","pair","pair_mix","bad_pair","bad_pair_mix","over_live","bad_over_live"};
typedef struct {
    double loss[3][NAMES7];
    int cover[3][4],agree[3];
    double max_diff;
} Results;
static double predict7(const Match *a,const Match *b,int mode,int y,const float *z,const double *pr,
                       const Gates7 *g,int check,double nll,double *diff){
    Site7 s;make_site(&s,a,b,z,pr,y,mode<=INDEX12);
    double delta=route_loss(&s,g->coef[mode],NULL);
    if(check){
        // Independent normalization of corrected dense logits, including
        // events where both experts vote for the same byte.
        double t[256],mx=-INFINITY;for(int k=0;k<256;k++)t[k]=z[k];
        if(a->y>=0){
            if(mode<=INDEX12)t[a->y]+=g->coef[mode][match_bucket(a)]*log1pf(a->span);
            else t[a->y]+=vote12(a,prior_odds(z,pr,a->y),g->coef[mode]);
        }
        if(b&&b->y>=0)t[b->y]+=vote12(b,prior_odds(z,pr,b->y),g->coef[mode]+12);
        for(int k=0;k<256;k++)mx=fmax(mx,t[k]);
        double d=0;for(int k=0;k<256;k++)d+=exp(t[k]-mx);
        double r=mx-t[y]+log(d)-nll;
        *diff=fmax(*diff,fabs(r-delta));
        assert(fabs(r-delta)<1e-7);
    }
    return nll+delta;
}
static double guarded7(double base,double score,double *odds){return base-update_mix(odds,base-score);}
static void evaluate7(const Study7 *s,const Program *p,const char *part){
    char path[512];Gates7 gates;gates_path(path,s->w,"bin");
    FILE *f=fopen(path,"rb");assert(f&&fread(&gates,sizeof gates,1,f)==1&&fgetc(f)==EOF&&!fclose(f));
    assert(!memcmp(gates.key,"GATE7v1",8)&&gates.w==s->w&&gates.version==1);
    Results *res=calloc(s->n,sizeof *res);assert(res);
    #pragma omp parallel
    {
        OldCopy *legacy=malloc(sizeof *legacy);float *lg=malloc(T7*256*4);assert(legacy&&lg);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<s->n;i++){
            const Sample7 *trial=s->a+i;const uint8_t *x=trial->x;
            read7(s,i,lg);Results *r=res+i;
            Working local={0},bank={0},bad={0};memset(legacy,-1,sizeof *legacy);
            if(trial->external){
                compile_lexical(&bank,x-T7,T7);
                compile_lexical(&bad,s->a[trial->other].x-T7,T7);
            }
            double odds[7]={0};uint64_t h=0;int num=trial->external?NAMES7:EXT;
            for(int t=0;t<T7;t++){
                const float *z=lg+t*256;
                int y=x[t+1],seg=t<1024?0:t<2048?1:2;
                double pr[256],loss[NAMES7]={0};double base=distribution(z,y,pr);
                h=push8(h,x[t]);working_observe(&local,x[t]);
                Match old=previous_copy(legacy,x,t),cur=working_query(&local,x+t,t+1,0);
                Correction c;pread8(p,h,&c);Example ex;make_example(&ex,&c,pr,y,0);
                loss[ORIGINAL]=base;loss[STATIC7]=base-advantage(&ex,gates.g);
                int check=i<3||!(t%71);
                #define SC7(a,b,k) predict7(a,b,k,y,z,pr,&gates,check,base,&r->max_diff)
                loss[OLD7]=SC7(&old,NULL,LEGACY12);
                loss[INDEX7]=SC7(&cur,NULL,INDEX12);
                loss[ONLINE]=SC7(&cur,NULL,LIVE12);
                loss[GUARD]=guarded7(base,loss[ONLINE],odds);
                r->cover[seg][0]+=cur.y>=0;r->cover[seg][1]+=cur.y==y;
                if(trial->external){
                    Match other=working_query(&bank,x+t,t+1,t+1),foreign=working_query(&bad,x+t,t+1,t+1);
                    r->cover[seg][2]+=other.y>=0;r->cover[seg][3]+=other.y==y;
                    r->agree[seg]+=cur.y>=0&&cur.y==other.y;
                    loss[EXT]=SC7(&other,NULL,EXTERNAL12);
                    loss[EXTMIX]=guarded7(base,loss[EXT],odds+1);
                    loss[WRONG]=SC7(&foreign,NULL,EXTERNAL12);
                    loss[WRONGMIX]=guarded7(base,loss[WRONG],odds+2);
                    loss[PAIR]=SC7(&cur,&other,JOINT24);
                    loss[PAIRMIX]=guarded7(base,loss[PAIR],odds+3);
                    loss[BADPAIR]=SC7(&cur,&foreign,JOINT24);
                    loss[BADMIX]=guarded7(base,loss[BADPAIR],odds+4);
                    loss[OVERLIVE]=guarded7(loss[ONLINE],loss[PAIR],odds+5);
                    loss[BADOVERLIVE]=guarded7(loss[ONLINE],loss[BADPAIR],odds+6);
                }
                #undef SC7
                for(int k=0;k<num;k++){
                    assert(isfinite(loss[k])&&loss[k]>=-1e-9);
                    r->loss[seg][k]+=loss[k]/M_LN2;
                }
            }
            for(int j=0;j<(trial->external?7:1);j++){
                static const int alt[]={ONLINE,EXT,WRONG,PAIR,BADPAIR,PAIR,BADPAIR};
                static const int both[]={GUARD,EXTMIX,WRONGMIX,PAIRMIX,BADMIX,OVERLIVE,BADOVERLIVE};
                double l=0,m=0,a=0;
                for(int h=0;h<3;h++){l+=r->loss[h][j>=5?ONLINE:ORIGINAL];m+=r->loss[h][both[j]];a+=r->loss[h][alt[j]];}
                assert(m<=fmin(l,a)+1.0000001&&fabs(l-m-(softp8(odds[j])-M_LN2)/M_LN2)<1e-7);
            }
        }
        free(lg);free(legacy);
    }
    snprintf(path,sizeof path,"runs/v8/working/%s.%d.csv",part,s->w);
    f=fopen(path,"wx");assert(f);fputs("file,other,segment,n,live_sites,live_hits,ext_sites,ext_hits,agreement",f);
    for(int j=0;j<NAMES7;j++)fprintf(f,",%s",arm[j]);
    fputs("\n",f);
    double totals[2][NAMES7]={{0}},worst=0;int count[2]={0};
    for(int i=0;i<s->n;i++){
        Results *r=res+i;const Sample7 *d=s->a+i;worst=fmax(worst,r->max_diff);
        count[0]++;count[1]+=d->external;
        for(int h=0;h<3;h++){
            int length=h==2?2048:1024;
            fprintf(f,"%d,%d,%d,%d",d->id,d->external?s->a[d->other].id:-1,h,length);
            for(int j=0;j<4;j++)fprintf(f,",%d",r->cover[h][j]);
            fprintf(f,",%d",r->agree[h]);
            for(int j=0;j<NAMES7;j++){
                fputc(',',f);
                if(j>=EXT&&!d->external)continue;
                fprintf(f,"%.12f",r->loss[h][j]/length);
                totals[0][j]+=r->loss[h][j];if(d->external)totals[1][j]+=r->loss[h][j];
            }
            fputs("\n",f);
        }
    }
    assert(!fclose(f));free(res);
    for(int g=0;g<2;g++){
        printf("result %s W%d %s n=%d",part,s->w,g?"ext":"all",count[g]);
        for(int j=0;j<(g?NAMES7:EXT);j++)printf(" %s=%.7f",arm[j],totals[g][j]/(count[g]*T7));
        printf(" dense_err=%.3g\n",worst);
    }
}
int main(int argc,char **argv){
    if(argc!=3)return 1;
    setvbuf(stdout,NULL,_IOLBF,0);
    double t0=omp_get_wtime();
    Study7 *s=open7(argv[1],atoi(argv[2]));Program *p=pload("runs/v8/memory/f2.64.pm");
    if(!strcmp(argv[1],"fit"))fit7(s,p);
    else evaluate7(s,p,argv[1]);
    free7(s);free(p);printf("elapsed %.2f s\n",omp_get_wtime()-t0);
    return 0;
}
