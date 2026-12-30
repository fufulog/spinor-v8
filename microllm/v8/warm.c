// Apply the frozen cold calibration after ordinary prefix prefill.
#define main original_working
#include "working.c"
#undef main
int main(int argc,char **argv){
    if(argc!=3)return 1;
    assert(!strcmp(argv[1],"val")||!strcmp(argv[1],"test"));
    int w=atoi(argv[2]);
    Study7 *s=open7(argv[1],w);int n=0;
    for(int i=0;i<s->n;i++)if(s->a[i].external)s->a[n++]=s->a[i];
    assert(n>1);s->n=n;
    for(int j=0;j<n;j++)s->a[j].other=(j+1)%n;
    char path[512];snprintf(s->split,sizeof s->split,"warm%s",argv[1]);
    snprintf(path,sizeof path,"runs/v8/v7/%s.%d.csv",s->split,w);
    FILE *f=fopen(path,"r");assert(f);
    char header[128];assert(fgets(header,sizeof header,f));
    for(int i=0;i<n;i++){
        int id,T;size_t off;assert(fscanf(f,"%d,%zu,%d\n",&id,&off,&T)==3);
        assert(id==s->a[i].id&&s->a[i].x==s->pack+off&&T==T7);
    }
    assert(fgetc(f)==EOF&&!fclose(f));
    Program *p=pload("runs/v8/memory/f2.64.pm");evaluate7(s,p,s->split);
    free7(s);free(p);return 0;
}
