// Layer zero has precisely 256 inputs. Its normalized QKV projection can be
// evaluated once without knowing any previous byte. Rotations stay dynamic.
#pragma once
typedef struct {
    float qr[VD],qi[VD],kr[VD],ki[VD],vr[VD],vi[VD],ctrl[VH];
} Projected10;
static void project_inputs10(const VCore *a,Projected10 table[256]){
    const VLayout *m=&a->model.m;
    const typeof(m->L[0]) *u=&m->L[0];
    const float *p=a->p;
    for(int t=0;t<256;t++){
        Projected10 *e=table+t;
        float xr[VD],xi[VD],r[VD],i[VD];
        for(int d=0;d<VD;d++){
            xr[d]=p[m->emb_r+d*VVOC+t];xi[d]=p[m->emb_i+d*VVOC+t];
        }
        stream_norm(xr,xi,p+u->n1,r,i,VD);
        stream_linear(p+u->wqr,p+u->wqi,r,i,e->qr,e->qi,VD,VD);
        stream_linear(p+u->wkr,p+u->wki,r,i,e->kr,e->ki,VD,VD);
        stream_linear(p+u->wvr,p+u->wvi,r,i,e->vr,e->vi,VD,VD);
        for(int h=0;h<VH;h++){
            float ctrl=p[u->ctrl_b+h];
            for(int j=0;j<VD;j++)ctrl+=p[u->ctrl_wr+h*VD+j]*r[j]+p[u->ctrl_wi+h*VD+j]*i[j];
            e->ctrl[h]=ctrl;
        }
    }
}
