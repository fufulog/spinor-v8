#include "program.h"
#include <assert.h>
#include <math.h>
#include <string.h>

// Q and K map binary symbols to +/-1 phases. Grouping coordinates in
// complex pairs gives the same real Hermitian product. Every mismatch
// costs exactly two, so thresholding at d-1 is unambiguous.
static float similarity(const LWeights *w,uint32_t q,uint32_t k) {
    float dot=0;
    for(unsigned i=0;i<L_BITS;i++) {
        float a=w->query[i][L_BITS],b=w->key[i][L_BITS];
        for(unsigned j=0;j<L_BITS;j++) {
            a+=w->query[i][j]*((q>>j)&1u);
            b+=w->key[i][j]*((k>>j)&1u);
        }
        dot+=a*b;
    }
    return fmaxf(dot-L_BITS+1,0.f)-fmaxf(dot-L_BITS,0.f);
}
static void step(const LWeights *w,const float x[L_IN],float out[L_RAILS]) {
    float h[2*L_RAILS];
    for(int i=0;i<2*L_RAILS;i++) {
        float z=w->up[i][L_IN];
        for(int j=0;j<L_IN;j++) z+=w->up[i][j]*x[j];
        h[i]=fmaxf(0,z);
    }
    for(int i=0;i<L_RAILS;i++) {
        out[i]=0;
        for(int j=0;j<2*L_RAILS;j++) out[i]+=w->down[i][j]*h[j];
    }
}
void loop_dense(const LProgram *p,float out[L_RAILS],const float state[L_RAILS],
                LKey q,LKey k,unsigned points,unsigned valid) {
    float x[L_IN]={state[0],state[1],state[2],state[3],
        similarity(&p->w,q.literal,k.literal),similarity(&p->w,q.role,k.role),
        (float)points,(float)valid};
    step(&p->w,x,out);
}
void loop_compile(LProgram *p) {
    memset(p,0,sizeof(*p));
    LWeights *w=&p->w;
    for(int i=0;i<L_BITS;i++) {
        w->query[i][i]=w->key[i][i]=2;
        w->query[i][L_BITS]=w->key[i][L_BITS]=-1;
    }
    // Inputs (e, u, s, b, equal, same_role, source_points_here, legal_target).
    // b has a self-loop with enough margin to remain set after the first hit.
    static const int affine[L_RAILS][L_IN+1]={
        {1,0,0,0,1,0,0,0,-2},
        {2,1,0,0,1,0,0,0,-2},
        {0,0,1,0,0,1,0,0,-2},
        {0,0,1,4,0,1,1,1,-4}
    };
    for(int i=0;i<L_RAILS;i++) {
        // clip(4*(weighted sum - threshold)+2,0,1) via two ReLUs.
        for(int j=0;j<=L_IN;j++) w->up[2*i][j]=w->up[2*i+1][j]=4*affine[i][j];
        w->up[2*i][L_IN]+=2; w->up[2*i+1][L_IN]++;
        w->down[i][2*i]=1; w->down[i][2*i+1]=-1;
    }
    // Lossless specialization on the finite input alphabet. Only this table
    // and the equality test remain in the fast shared step.
    for(int a=0;a<256;a++) {
        float x[L_IN],out[L_RAILS];
        for(int i=0;i<L_IN;i++) x[i]=(a>>i)&1;
        step(w,x,out);
        for(int i=0;i<L_RAILS;i++) {
            assert(out[i]==0 || out[i]==1);
            p->cell[a].state[i]=(uint8_t)out[i];
        }
    }
}

static inline unsigned cat(uint8_t c) {
    if(c>='a' && c<='z') return 1;
    if(c>='A' && c<='Z') return 2;
    if(c>='0' && c<='9') return 3;
    if(c=='_') return 4;
    if(c>=128) return 5;
    return 0;
}
static inline uint32_t mix(uint32_t x) {
    x^=x>>16; x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
static inline uint32_t add(uint32_t a,uint32_t b) {return (a^b)*16777619u;}
#define IDX(i) ((i)&(L_RING-1))
#define BUCK(k) (mix(k)&(L_BUCKETS-1))
static const LToken *token(const LMemory *m,uint32_t t) {return &m->tok[IDX(t)];}
static uint8_t byte_at(const LMemory *m,uint32_t t) {return m->bytes[IDX(t)];}
static uint8_t role_at(const LMemory *m,uint32_t t) {return m->classes[IDX(t)];}
static uint32_t word_at(const LMemory *m,uint32_t w) {
    if(!w || m->nwords-w>=L_RING) return 0;
    uint32_t id=m->words[IDX(w)];
    return m->ntok-id<L_RING?id:0;
}
static uint32_t word_key(const LMemory *m,uint32_t w) {
    uint32_t id=word_at(m,w);
    return id?token(m,id)->k.literal:0;
}

static unsigned role(const LMemory *m,uint32_t first,uint32_t n,uint32_t lit) {
    unsigned type=cat(byte_at(m,first));
    if(type==3) return 259;
    if(n<=8) {
        // Keep syntactic words literal. All remaining names are typed by case.
        char str[9]={0};
        for(unsigned i=0;i<n;i++) str[i]=(char)byte_at(m,first+i);
        static const char *const syntax[]={"as","break","case","catch","const","else","enum",
            "false","fn","for","if","impl","in","is","let","loop","match","move","mut",
            "needs","priv","pub","return","self","struct","test","true","try","type",
            "use","view","while","bool","u8","u32","u64","i32","i64","f32","f64","str"};
        for(unsigned j=0;j<sizeof syntax/sizeof *syntax;j++) if(!strcmp(str,syntax[j])) return lit;
    }
    return type==2?258:257;
}

static void push(LMemory *m,LKey k,uint32_t pos,uint32_t n,uint8_t term,int trusted) {
    uint32_t id=++m->ntok;
    LToken *t=m->tok+IDX(id);
    *t=(LToken){k,pos,n,0,term};
    if(!n) return;
    m->words[IDX(++m->nwords)]=id;
    // An identifier is eligible as a historical value only once it has
    // ended. No next token or partial name is inserted speculatively.
    if(trusted && n<=L_WORD && (k.role==257 || k.role==258)) {
        uint32_t b=BUCK(token(m,id-1)->k.role);
        t->link=m->heads[L_WAYS-1][b];
        m->heads[L_WAYS-1][b]=id;
    }
}
static void addresses(const LMemory *m,uint32_t keys[L_WAYS-1]) {
    uint32_t p=m->pos,word=m->len?m->prefix:0;
    uint32_t x=byte_at(m,p-1),y=byte_at(m,p-2);
    keys[0]=x|(y<<8);
    keys[1]=role_at(m,p-1)|(role_at(m,p-2)<<8)|(role_at(m,p-3)<<16)|(role_at(m,p-4)<<24);
    keys[2]=m->len?word:token(m,m->ntok)->k.literal;
    keys[3]=add(word,token(m,m->ntok)->k.role);
    keys[4]=add(word?word:x,word_key(m,m->nwords));
}
void loop_reset(LMemory *m) {memset(m,0,sizeof *m);}
void loop_feed(LMemory *m,uint8_t y,int trusted) {
    uint32_t p=m->pos;
    if(trusted) {
        uint32_t keys[L_WAYS-1]; addresses(m,keys);
        LRow *r=m->history+IDX(p);
        r->token=m->ntok;r->word=m->nwords;r->nchars=m->len;r->prefix=m->prefix;
        r->value=y;
        r->raw=keys[0];r->shape=keys[1];
        for(unsigned j=0;j<L_WAYS-1;j++) {
            uint32_t b=BUCK(keys[j]);
            r->chain[j]=m->heads[j][b]; m->heads[j][b]=p+1;
        }
    }
    unsigned type=cat(y);
    if(!type) {
        if(m->len) {
            uint32_t lit=mix(m->prefix)|0x80000000u;
            push(m,(LKey){lit,role(m,m->begin,m->len,lit)},m->begin,m->len,y,trusted);
            m->len=m->prefix=0;
        }
        if(y>' ' || y=='\n') push(m,(LKey){y,y},p,0,0,trusted);
        if(y=='\n') {m->lastline=p+1;m->indent=0;}
        else if(y==' ' && p-m->lastline==m->indent) m->indent++;
    } else {
        if(!m->len) m->begin=p;
        m->prefix=add(m->prefix,y);m->len++;
    }
    m->bytes[IDX(p)]=y;m->classes[IDX(p)]=type?type:y;
    m->pos=p+1;
}
void loop_prime(LMemory *m,const uint8_t *text,size_t n) {
    for(size_t j=0;j<n;j++) loop_feed(m,text[j],1);
}

static inline unsigned packed(LState s) {
    return s.state[0]|(s.state[1]<<1)|(s.state[2]<<2)|(s.state[3]<<3);
}
static inline unsigned fewer(unsigned a,unsigned b){return a<b?a:b;}
static inline int same(const LMemory *m,uint32_t a,uint32_t b,unsigned n) {
    if(m->pos-a>L_RING || m->pos-b>L_RING) return 0;
    for(unsigned i=0;i<n;i++) if(byte_at(m,a+i)!=byte_at(m,b+i)) return 0;
    return 1;
}
// The hash narrows the search. An equality transition also checks the
// bytes, so collisions and expired words cannot impersonate a match.
static inline int equal_token(const LMemory *m,const LToken *a,const LToken *b) {
    return a->k.literal==b->k.literal && a->len==b->len &&
           (!a->len || same(m,a->start,b->start,a->len));
}
static inline int equal_role(const LToken *a,const LToken *b,int eq) {
    return a->k.role==b->k.role && (a->k.role<0x80000000u || eq);
}
static inline void vote(LHead *v,uint8_t symbol,unsigned depth) {
    if(v->n>=L_ROWS || !depth) return;
    unsigned j=v->n++;
    v->y[j]=symbol;v->depth[j]=(uint8_t)depth;
}
static inline int is_name(LKey k){return k.role==257 || k.role==258;}

// One selected historical row carries a pointer to the start of its answer.
// Bind a previous occurrence of that answer to the analogous query slot.
// Requiring prefix agreement lets this operate one byte at a time.
static void transport(const LProgram *p,const LMemory *m,unsigned steps,LQuery *out) {
    if(!m->ntok || m->len>L_WORD) return;
    LKey recent=token(m,m->ntok)->k;
    unsigned addr=m->heads[L_WAYS-1][BUCK(recent.role)];
    for(unsigned j=0;j<L_ROWS && addr && m->ntok-addr<L_RING-L_BOUND;j++) {
        const LToken *value=token(m,addr);
        if(m->pos-value->start>L_RING) break;
        if(addr>1 && token(m,addr-1)->k.role==recent.role) {
            unsigned rail=7,depth=0;
            const LToken *bound=NULL;
            for(unsigned i=0;i<steps && i+1<addr;i++) {
                const LToken *q=token(m,m->ntok-i),*s=token(m,addr-1-i);
                if(m->pos-s->start>L_RING || m->pos-q->start>L_RING) break;
                unsigned eq=equal_token(m,q,s), r=equal_role(q,s,eq);
                unsigned hit=equal_token(m,s,value);
                unsigned ok=is_name(q->k) && q->len<=L_WORD && q->len>=m->len &&
                    (!m->len || same(m,q->start,m->pos-m->len,m->len));
                unsigned next=packed(p->cell[rail|(eq<<4)|(r<<5)|(hit<<6)|(ok<<7)]);
                if((next&8) && !(rail&8)) bound=q;
                rail=next;
                if(!(rail&4)) break;
                depth++;
            }
            if(bound) {
                uint8_t y=m->len<bound->len?byte_at(m,bound->start+m->len):value->terminator;
                vote(&out->h[10],y,depth);
            }
            if(value->len>=m->len && (!m->len || same(m,value->start,m->pos-m->len,m->len)))
                vote(&out->h[11],m->len<value->len?byte_at(m,value->start+m->len):value->terminator,depth);
        }
        addr=value->link;
    }
}
void loop_query(const LProgram *p,const LMemory *m,unsigned steps,LQuery *q) {
    assert(steps<=L_BOUND);
    memset(q,0,sizeof *q);
    q->last=byte_at(m,m->pos-1);q->second=byte_at(m,m->pos-2);q->third=byte_at(m,m->pos-3);
    q->shape=role_at(m,m->pos-1);q->mode=(uint8_t)fewer(m->len,15);
    q->part=(uint8_t)fewer(m->pos-m->lastline,255);
    q->layout=(uint8_t)(m->pos-m->lastline==m->indent);
    q->kind=(uint8_t)token(m,m->ntok)->k.role;
    uint32_t keys[L_WAYS-1];addresses(m,keys);
    for(unsigned h=0;h<L_WAYS-1;h++) {
        unsigned a=m->heads[h][BUCK(keys[h])];
        for(unsigned j=0;j<L_ROWS && a && m->pos-(a-1)<=L_RING-L_BOUND-4;j++) {
            unsigned pos=a-1;
            const LRow *row=m->history+IDX(pos);
            a=row->chain[h];
            unsigned depth=0,one=0,shape=0,rail=7;
            if(h<2) {
                unsigned anchor=h?4:2;
                if(pos<anchor || keys[h]!=(h?row->shape:row->raw)) continue;
                depth=one=shape=anchor;
                for(unsigned r=anchor;r<anchor+steps && r<pos;r++) {
                    unsigned eq=byte_at(m,m->pos-r-1)==byte_at(m,pos-r-1);
                    unsigned role_eq=role_at(m,m->pos-r-1)==role_at(m,pos-r-1);
                    rail=packed(p->cell[rail|(eq<<4)|(role_eq<<5)]);
                    depth+=rail&1;one+=(rail>>1)&1;shape+=(rail>>2)&1;
                    if(!(rail&7)) break;
                }
            } else {
                if(row->nchars!=m->len || row->prefix!=m->prefix ||
                     (m->len && !same(m,pos-m->len,m->pos-m->len,m->len))) continue;
                if(h==2 && !m->len && !equal_token(m,token(m,row->token),token(m,m->ntok))) continue;
                if(h==3 && token(m,row->token)->k.role!=token(m,m->ntok)->k.role) continue;
                if(h==4) {
                    unsigned a=word_at(m,row->word),b=word_at(m,m->nwords);
                    if((a==0)!=(b==0) || (a && !equal_token(m,token(m,a),token(m,b))) ||
                       (!m->len && (!pos||byte_at(m,pos-1)!=q->last))) continue;
                }
                unsigned n=h==4?row->word:row->token;
                depth=one=shape=1;
                for(unsigned r=0;r<steps && r<n;r++) {
                    uint32_t ai=h==4?word_at(m,m->nwords-r):m->ntok-r;
                    uint32_t bi=h==4?word_at(m,row->word-r):row->token-r;
                    if(!bi || !ai || m->ntok-bi>=L_RING || m->ntok-ai>=L_RING) break;
                    const LToken *ka=token(m,ai),*kb=token(m,bi);
                    if(m->pos-ka->start>L_RING || m->pos-kb->start>L_RING) break;
                    unsigned eq=equal_token(m,ka,kb),role_eq=equal_role(ka,kb,eq);
                    rail=packed(p->cell[rail|(eq<<4)|(role_eq<<5)]);
                    depth+=rail&1;one+=(rail>>1)&1;shape+=(rail>>2)&1;
                    if(!(rail&7)) break;
                }
            }
            vote(q->h+2*h,row->value,h==1?shape:depth);
            vote(q->h+2*h+1,row->value,h==3?shape:one);
        }
    }
    transport(p,m,steps,q);
}
